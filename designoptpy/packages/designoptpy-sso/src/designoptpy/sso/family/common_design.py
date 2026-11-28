# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Find one design shared by several component regions, and answer such queries for subsets.

A product family can use one component design for several variants only if that design lies in
every variant's region. Such a design is a witness of the shared feasibility.
:func:`find_common_design` searches for a witness in five steps:

1. The search intersects the declared design bounds and the membership boxes of the regions.
   An empty box certifies that the regions share no admissible design.
2. It verifies known designs and retained inside samples. It keeps the best-ranked verified
   row as the retained witness. A verified row also passes the optional linear rows.
3. Unless disabled, it runs one local solve inside the box, by default SciPy Sequential Least
   Squares Programming (SLSQP). The solver minimizes the membership-signed cumulative score
   subject to the user constraints, the same score as a membership inequality, and the
   optional linear rows. The search then verifies the start and the proposal independently.
4. It keeps the retained witness unless the verified refinement has a strictly lower score.
5. Without a witness, when every region is a planar or a bounding-box region, one linear
   program decides the polyhedral intersection (:mod:`.polyhedral`) with the linear rows and
   the physical rows: its point (the Chebyshev center of an interior test or the minimax point
   of an undecided test) is verified like any witness, and a checked Farkas certificate proves
   emptiness.

A product's solution space lies inside its declared design space, so a shared design must lie in
every member's declared ``bounds``. A membership box is a box outside which a region's
``classify`` accepts no design. A witness therefore lies in both boxes of every member, and an
empty intersection of these boxes certifies that the family problem has no shared design.

A design is accepted only after it lies in the exact bounds, its linear rows
(``linear_inequalities`` and ``linear_equalities`` of :class:`CommonDesignOptions`) hold, every
region accepts it, and the user constraints hold within ``feasibility_tolerance``. The score
guides the search; region membership decides. A finite search that finds no witness is a search
miss: it proves nothing about the intersection.

Grouping and optimization workflows query many variant subsets. ``_SubsetSearch`` answers those
queries with :func:`find_common_design` or a caller-supplied finder, verifies every claimed
witness, and stores conclusive answers in a per-call memo. Nothing is reused across calls.

Every family workflow accepts regions that implement
:class:`~designoptpy.sso.regions.base.RegionQuery`: ``bounds``, ``membership_box``, and
``classify``. Built-in regions implement it, and a small adapter can too.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.evaluation import DeficitScoringPolicy, deficit_to_label_score
from designoptpy.core.geometry import Box
from designoptpy.sso._sample_contracts import _binary_labels
from designoptpy.sso.family.polyhedral import (
    DEFAULT_FEASIBILITY_TOLERANCE,
    PolyhedralIntersection,
    _validate_feasibility_tolerance,
    polyhedral_intersection,
)
from designoptpy.sso.family.search_adapters import (
    BoundedOptimizer,
    LinearRows,
    _inequality_values,
    _linear_check,
    _linear_rows,
    _remembered,
    _solve_bounded_subproblem,
    scipy_bounded_optimizer,
)
from designoptpy.sso.family.search_state import (
    CommonDesignResult,
    PatternKey,
    SearchOutcome,
    SubproblemResult,
    _pattern_key,
    _SearchMemo,
)
from designoptpy.sso.regions import RegionClassification, RegionQuery

type ScoreFunction = Callable[[FloatArray], FloatArray]
type MembershipResidualFunction = Callable[..., object]
type ExistingSampleRanking = Literal["worst-case", "cumulative"]


# ---------- regions


def _validate_regions(regions: Sequence[RegionQuery]) -> int:
    """Require the :class:`RegionQuery` members and one shared dimension; return the dimension.

    Each region needs a :class:`~designoptpy.core.geometry.Box` ``bounds``, a ``membership_box``
    that is ``None`` or a box of the same dimension, and a ``classify`` method.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        Candidate regions of the product variants.

    Returns
    -------
    int
        Shared positive design dimension.

    Raises
    ------
    TypeError
        A region lacks a member, or a box member has the wrong type.
    ValueError
        No regions are supplied, or the dimensions differ.
    """
    if not regions:
        raise ValueError("at least one candidate region is required")
    dimension: int | None = None
    for region in regions:
        if not isinstance(region, RegionQuery):
            raise TypeError(
                "family regions must implement RegionQuery: bounds, membership_box, and classify"
            )
        if not isinstance(region.bounds, Box):
            raise TypeError("region bounds must be a Box")
        box = region.membership_box
        if box is not None and not isinstance(box, Box):
            raise TypeError("region membership_box must be a Box or None")
        if box is not None and box.dimension != region.bounds.dimension:
            raise ValueError("region membership_box and bounds dimensions differ")
        if dimension is None:
            dimension = region.bounds.dimension
        elif region.bounds.dimension != dimension:
            raise ValueError("all candidate regions must have the same dimension")
    assert dimension is not None
    return dimension


def common_bounds(regions: Sequence[RegionQuery]) -> tuple[FloatArray, FloatArray] | None:
    """Return the box that contains every admissible shared design, or ``None`` when it is empty.

    The function intersects the declared design bounds of every region and every available
    membership box. It takes the largest lower and the smallest upper bound of each
    coordinate. A region whose
    ``membership_box`` is ``None`` still contributes its declared bounds, so the result is always
    finite. An empty intersection certifies that the regions share no admissible design. For
    nonconvex regions, a nonempty intersection does not prove that one exists.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        Regions with one shared coordinate dimension.

    Returns
    -------
    tuple[FloatArray, FloatArray] | None
        Finite lower and upper bounds of the intersection box, or ``None`` when it is empty.

    Raises
    ------
    TypeError
        A region lacks a :class:`RegionQuery` member.
    ValueError
        No regions are supplied, or the dimensions differ.

    Notes
    -----
    The declared domain is a family requirement. In solution space design, a product's solution
    space lies inside its declared design space, so a shared component design must lie in every
    member's design space. An analytical region with ``consider_sampling_box=False`` can accept a
    design outside its declared bounds, but that design is not admissible for this product. The
    membership box adds the region's own limit: ``classify`` accepts no design outside it. A
    witness lies in both boxes of every member, so an empty intersection certifies infeasibility
    of the family problem.
    """
    _validate_regions(regions)
    return _bound_intersection(regions)


def _bound_intersection(
    regions: Sequence[RegionQuery],
) -> tuple[FloatArray, FloatArray] | None:
    """Intersect the declared bounds and membership boxes of validated regions.

    See :func:`common_bounds` for the rule and its theory.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        Nonempty validated regions with one shared dimension.

    Returns
    -------
    tuple[FloatArray, FloatArray] | None
        Lower and upper bounds of the intersection, or ``None`` when it is empty.
    """
    boxes = [region.bounds for region in regions]
    boxes.extend(box for region in regions if (box := region.membership_box) is not None)
    lower = np.max(np.vstack([box.lower for box in boxes]), axis=0)
    upper = np.min(np.vstack([box.upper for box in boxes]), axis=0)
    if np.any(lower > upper):
        return None
    return lower, upper


def all_inclusive_bounds(regions: Sequence[RegionQuery]) -> tuple[FloatArray, FloatArray]:
    """Return the smallest axis-aligned box that contains the proposal box of every region.

    The proposal box of a region is its ``sampling_box`` when it has one, else its membership
    box, else its declared ``bounds``. The envelope supports sampling across all regions. It can
    contain points outside every region, and a region can accept points outside it, so it proves
    nothing about membership.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        Regions with one shared coordinate dimension.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Lower and upper bounds of the envelope.

    Raises
    ------
    TypeError
        A region lacks a :class:`RegionQuery` member, or its ``sampling_box`` is not a Box.
    ValueError
        No regions are supplied, or the dimensions differ.
    """
    dimension = _validate_regions(regions)
    boxes = [_proposal_box(region, dimension) for region in regions]
    return (
        np.min(np.vstack([box.lower for box in boxes]), axis=0),
        np.max(np.vstack([box.upper for box in boxes]), axis=0),
    )


def _proposal_box(region: RegionQuery, dimension: int) -> Box:
    """Return ``sampling_box`` if present, else the membership box, else the declared bounds.

    Parameters
    ----------
    region : RegionQuery
        Validated region.
    dimension : int
        Shared region dimension.

    Returns
    -------
    Box
        Proposal box of the region.

    Raises
    ------
    TypeError
        If ``sampling_box`` is not a ``Box`` of the region dimension.
    """
    sampling_box = getattr(region, "sampling_box", None)
    if sampling_box is not None:
        if not isinstance(sampling_box, Box) or sampling_box.dimension != dimension:
            raise TypeError("region sampling_box must be a Box of the region dimension")
        return sampling_box
    membership_box = region.membership_box
    return region.bounds if membership_box is None else membership_box


def _region_classification(
    region: RegionQuery,
    designs: FloatArray,
    declared_box: Box | None,
) -> tuple[NDArray[np.bool_], FloatArray]:
    """Return a membership mask and a ranking score for every design row.

    Membership is authoritative: a rejected row with a satisfying score receives positive
    infinity, so no score aggregation can hide the rejection. A row with a positive-infinity
    score is outside, even when ``classify`` labels it inside.

    Parameters
    ----------
    region : RegionQuery
        Region that classifies the rows.
    designs : FloatArray, shape (n_designs, n_variables)
        Finite design rows.
    declared_box : Box | None
        The ``membership_box`` of ``region``. The caller reads it, so a caller that classifies
        many batches reads it once: a cut region without ``sampling_bounds`` computes it from
        all of its definition rows at every read.

    Returns
    -------
    tuple[NDArray[np.bool_], FloatArray]
        Membership mask and score, each of shape ``(n_designs,)``. Scores are real values
        without NaN; nonpositive scores rank as satisfying.

    Raises
    ------
    TypeError
        ``classify`` does not return a :class:`RegionClassification`.
    ValueError
        The arrays are misaligned, a score is NaN, or the region accepts a row outside its
        declared ``membership_box``.

    Notes
    -----
    ``membership_box`` is a certificate: :func:`common_bounds` reports an empty intersection of
    such boxes as certified infeasibility. A region that breaks its certificate can therefore
    cause a false emptiness claim, so the contradiction fails at once.
    """
    result = region.classify(designs)
    if not isinstance(result, RegionClassification):
        raise TypeError("region classify() must return RegionClassification")
    inside = _binary_labels(result.is_inside, designs.shape[0])
    score = as_float_array(result.score, name="region score").reshape(-1)
    if score.shape != inside.shape:
        raise ValueError("candidate region returned invalid classification arrays")
    if np.any(np.isnan(score)):
        raise ValueError("region score must not contain NaN")
    if declared_box is not None and np.any(inside & ~declared_box.contains(designs)):
        raise ValueError("region membership contradicts its declared membership_box")
    score = np.where(~inside & (score <= 0.0), np.inf, score)
    return inside & ~np.isposinf(score), score


def _memberships_and_scores(
    regions: Sequence[RegionQuery],
    designs: FloatArray,
    declared_boxes: Sequence[Box | None] | None = None,
) -> tuple[NDArray[np.bool_], FloatArray]:
    """Classify every design row once per region.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        Regions that classify the rows.
    designs : FloatArray, shape (n_designs, n_variables)
        Finite design rows.
    declared_boxes : Sequence[Box | None] | None, default=None
        The ``membership_box`` of each region, read once by a caller that classifies many
        batches with the same regions. ``None`` reads them from the regions.

    Returns
    -------
    tuple[NDArray[np.bool_], FloatArray]
        Whether each row lies in every region, and the region-score matrix with one column per
        region. One classification gives both, so a search does not classify a row twice.
    """
    boxes = (
        [region.membership_box for region in regions] if declared_boxes is None else declared_boxes
    )
    classifications = [
        _region_classification(region, designs, box)
        for region, box in zip(regions, boxes, strict=True)
    ]
    inside = np.all(np.column_stack([entry[0] for entry in classifications]), axis=1)
    return inside, np.column_stack([entry[1] for entry in classifications])


def _aggregate_region_scores(
    scores: FloatArray,
    use_variant_score: bool,
    variant_score_policy: DeficitScoringPolicy | None = None,
) -> FloatArray:
    """Return one cumulative score per row from a region-score matrix.

    See :func:`component_cumulative_score` for the two aggregation rules.

    Parameters
    ----------
    scores : FloatArray, shape (n_designs, n_regions)
        Region scores without NaN; positive infinity marks a rejected row.
    use_variant_score : bool
        True treats the region scores as requirement deficits and scores them with the
        deficit scoring of :mod:`designoptpy.core`; False takes the largest region score.
    variant_score_policy : DeficitScoringPolicy | None, default=None
        Weights and rules of the deficit scoring, with one weight per column or one scalar.
        ``None`` uses unit weights, the geometric mean of the good rows, and the Euclidean norm
        of the bad rows. Only used with ``use_variant_score``.

    Returns
    -------
    FloatArray, shape (n_designs,)
        Cumulative score before the membership sign; a value at or below zero means every
        region score is satisfied. A custom scorer of the policy runs once for the batch.
    """
    if not use_variant_score:
        return np.max(scores, axis=1)
    if variant_score_policy is None:
        return deficit_to_label_score(scores)[1]
    return variant_score_policy.score(scores)[1]


def _validate_variant_score_policy(
    variant_score_policy: object, use_variant_score: bool
) -> DeficitScoringPolicy | None:
    """Return a variant-score policy after its type and score-rule checks, or ``None``.

    Parameters
    ----------
    variant_score_policy : object
        Candidate policy, or ``None``.
    use_variant_score : bool
        Whether the variant-score transform is on; a policy needs it.

    Returns
    -------
    DeficitScoringPolicy | None
        The policy.

    Raises
    ------
    TypeError
        If the policy is neither a ``DeficitScoringPolicy`` nor ``None``.
    ValueError
        If a policy is given with ``use_variant_score=False``: the largest region score uses no
        weight and no scorer, so the policy would be an unused input.
    """
    if variant_score_policy is None:
        return None
    if not isinstance(variant_score_policy, DeficitScoringPolicy):
        raise TypeError("variant_score_policy must be DeficitScoringPolicy or None")
    if not use_variant_score:
        raise ValueError("variant_score_policy requires use_variant_score=True")
    return variant_score_policy


def _check_variant_weight_width(
    variant_score_policy: DeficitScoringPolicy | None, n_regions: int
) -> None:
    """Require a scalar weight or one weight per region of the call.

    Parameters
    ----------
    variant_score_policy : DeficitScoringPolicy | None
        Checked policy, or ``None``.
    n_regions : int
        Regions of the call: the supplied regions of a common-design search, or the product
        variants of a grouping or family call.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If ``deficit_weight`` has neither one entry nor ``n_regions`` entries.
    """
    if variant_score_policy is None:
        return
    if np.asarray(variant_score_policy.deficit_weight).size not in (1, n_regions):
        raise ValueError(
            "variant_score_policy.deficit_weight must be a scalar or have one weight per region"
        )


def _member_policy(
    variant_score_policy: DeficitScoringPolicy | None, members: Sequence[int]
) -> DeficitScoringPolicy | None:
    """Return the policy of a variant subset: the weights of its members, in member order.

    A grouping or family call takes one weight per product variant. A subset search, a witness
    check, or a coverage column scores the regions of its members only, so it uses
    ``deficit_weight[list(members)]``. A scalar weight applies unchanged to every subset. The
    scorer functions stay the same objects.

    Parameters
    ----------
    variant_score_policy : DeficitScoringPolicy | None
        Policy with a scalar weight or one weight per product variant, or ``None``.
    members : Sequence[int]
        Zero-based product-variant indices in the order of the subset regions.

    Returns
    -------
    DeficitScoringPolicy | None
        The policy of the subset, ``variant_score_policy`` itself for a scalar weight, or
        ``None``.
    """
    if variant_score_policy is None:
        return None
    weights = np.asarray(variant_score_policy.deficit_weight, dtype=np.float64).reshape(-1)
    if weights.size == 1:
        return variant_score_policy
    return replace(variant_score_policy, deficit_weight=weights[list(members)])


def _candidate_matrix(value: object, dimension: int, name: str) -> FloatArray:
    """Return finite designs with one row each; one vector becomes one row.

    Parameters
    ----------
    value : object
        One design vector or a matrix with one design per row. An empty input is allowed.
    dimension : int
        Required number of columns.
    name : str
        Argument name used in error messages.

    Returns
    -------
    FloatArray, shape (n_designs, dimension)
        Finite designs; ``n_designs`` can be zero.

    Raises
    ------
    ValueError
        If the width differs from ``dimension`` or a value is not finite.
    """
    candidates = as_float_array(value, name=name)
    if candidates.ndim == 2 and candidates.shape[1] != dimension:
        raise ValueError(f"{name} width must match the region dimension")
    if candidates.size == 0:
        return np.empty((0, dimension), dtype=np.float64)
    if candidates.ndim == 1:
        candidates = candidates[None, :]
    if candidates.ndim != 2 or candidates.shape[1] != dimension or np.any(~np.isfinite(candidates)):
        raise ValueError(f"{name} must be a finite sample-major matrix")
    return candidates


def _region_existing_samples(region: RegionQuery, dimension: int) -> FloatArray:
    """Return the retained definition samples that the region labels inside, if any.

    Parameters
    ----------
    region : RegionQuery
        Region whose optional ``definition`` holds ``samples`` and ``is_inside``.
    dimension : int
        Region dimension.

    Returns
    -------
    FloatArray, shape (n_inside, dimension)
        Inside definition samples, or an empty matrix when the region keeps no definition.
    """
    definition = getattr(region, "definition", None)
    if (
        definition is not None
        and hasattr(definition, "samples")
        and hasattr(definition, "is_inside")
    ):
        samples = _candidate_matrix(definition.samples, dimension, "region definition samples")
        return samples[_binary_labels(definition.is_inside, samples.shape[0])]
    return np.empty((0, dimension), dtype=np.float64)


def _membership_signed(values: FloatArray, inside: NDArray[np.bool_]) -> FloatArray:
    """Fix the sign of ranking scores by region membership.

    A row inside every region receives ``-|s|``; any other row receives
    ``max(|s|, tiny)``, where ``tiny`` is the smallest positive normal float,
    ``numpy.finfo(numpy.float64).tiny``. A positive-infinity score rejects its row, also when
    every region accepts it.

    Parameters
    ----------
    values : FloatArray, shape (n_designs,)
        Ranking scores without NaN.
    inside : NDArray[np.bool_], shape (n_designs,)
        Whether every region accepts each row.

    Returns
    -------
    FloatArray, shape (n_designs,)
        Signed scores: at most zero exactly for accepted rows, positive otherwise.
    """
    accepted = inside & ~np.isposinf(values)
    magnitude = np.abs(values)
    return np.where(accepted, -magnitude, np.maximum(magnitude, np.finfo(np.float64).tiny))


def _outside_signed(values: FloatArray, inside: NDArray[np.bool_]) -> FloatArray:
    """Make the custom score of every row outside a region positive; keep it inside.

    A caller-supplied score function can encode requirements beyond membership, so inside every
    region its own sign stays: a positive value still rejects the row. Outside a region, the
    score becomes ``max(|s|, tiny)``, so a custom score cannot certify a rejected row.

    Parameters
    ----------
    values : FloatArray, shape (n_designs,)
        Custom scores without NaN.
    inside : NDArray[np.bool_], shape (n_designs,)
        Whether every region accepts each row.

    Returns
    -------
    FloatArray, shape (n_designs,)
        Scores that are positive for every row outside a region.
    """
    return np.where(inside, values, np.maximum(np.abs(values), np.finfo(np.float64).tiny))


def component_cumulative_score(
    designs: ArrayLike,
    regions: Sequence[RegionQuery],
    *,
    use_variant_score: bool = True,
    variant_score_policy: DeficitScoringPolicy | None = None,
) -> FloatArray:
    """Aggregate the region scores of each design row into one membership-signed score.

    With ``use_variant_score=False``, the function ranks by the worst (largest) region score.
    With ``use_variant_score=True``, it treats the region scores ``d_i`` of a row as
    requirement deficits and scores them with ``variant_score_policy``, the deficit scoring of
    :class:`~designoptpy.core.evaluation.DeficitScoringPolicy`, with weights ``w_i``. Negative
    infinity is an inactive deficit; positive infinity rejects the row. The default rules are:

    - a satisfying row (every active ``d_i <= 0``), ``"geometric-mean"``:
      ``-prod(|d_i| ** (w_i / sum(w_i)))`` over the active deficits. Any zero margin gives
      ``0``, and a row without an active deficit gives ``-1``. A common factor of all weights
      leaves the score unchanged.
    - a violating row, ``"euclidean-norm"``: ``norm(w_i * max(d_i, 0))``. The weights keep
      their absolute scale here.

    The rule ``"worst-case"`` of either group takes the largest weighted active deficit: a
    positive deficit is multiplied by its weight, a nonpositive margin divided by it. A custom
    scorer receives the rows of its group with the expanded weight row and its options, and it
    runs once per scored batch.

    Region membership then fixes the sign: a row inside every region receives ``-|s|``, any
    other row ``max(|s|, tiny)`` with the smallest positive normal float ``tiny``. The score is
    therefore at most zero exactly when every region accepts the row, whatever the policy.

    Parameters
    ----------
    designs : object
        Design values with one candidate design per row.
    regions : Sequence[RegionQuery]
        Regions with one shared coordinate dimension.
    use_variant_score : bool
        Whether to apply the variant-score transform; default True.
    variant_score_policy : DeficitScoringPolicy | None, default=None
        Weights and rules of the variant score: ``deficit_weight`` is a scalar or one positive
        weight per supplied region. ``None`` uses unit weights and the default rules. It
        requires ``use_variant_score=True``.

    Returns
    -------
    FloatArray
        One membership-signed cumulative score per design row.

    Raises
    ------
    TypeError
        A region lacks a :class:`RegionQuery` member, or the policy has the wrong type.
    ValueError
        Designs or region data are invalid, no regions are supplied, a policy is given with
        ``use_variant_score=False``, its weight width differs from one and from the region
        count, or a custom scorer returns an invalid value. The policy checks run before any
        region classification.

    Notes
    -----
    The ranking formula orders designs; membership decides feasibility. Fixing the sign by
    membership keeps both roles in one value. A ranking function cannot certify a rejected
    design. The magnitude still changes continuously near a smooth region boundary, so a
    gradient-based solver receives information that leads toward the shared region. A step
    function such as ``-1`` inside and ``+1`` outside has zero gradient almost everywhere.

    Example values with unit weights: region scores ``[-1, -4]`` inside both regions give
    ``-2``; ``[3, -4]`` outside the first region give ``3``, and ``6`` with the weights
    ``[2, 2]``.
    """
    matrix = np.asarray(designs, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or np.any(~np.isfinite(matrix)):
        raise ValueError("designs must be a finite sample-major matrix")
    _validate_regions(regions)
    policy = _validate_variant_score_policy(variant_score_policy, use_variant_score)
    _check_variant_weight_width(policy, len(regions))
    inside, scores = _memberships_and_scores(regions, matrix)
    return _membership_signed(_aggregate_region_scores(scores, use_variant_score, policy), inside)


# ---------- common-design search


class CommonDesignFinder(Protocol):
    """Caller-supplied replacement for :func:`find_common_design` in family workflows.

    The finder receives the regions of one variant subset and returns a
    :class:`CommonDesignResult`. The workflow verifies every claimed witness again.
    Objects qualify by supplying this call signature (structural typing).
    """

    def __call__(self, regions: Sequence[RegionQuery]) -> CommonDesignResult:
        """Return a verified witness, a certified infeasibility, or a search miss.

        A witness is one design inside every requested region.

        Parameters
        ----------
        regions : Sequence[RegionQuery]
            Regions of the variant subset, in member order.

        Returns
        -------
        CommonDesignResult
            Search result. The workflow checks a claimed witness again (the common bounds,
            region membership, and the membership-signed default cumulative score) and raises
            ``ValueError`` when it fails. The workflow does not check a ``CERTIFIED_INFEASIBLE``
            outcome: it trusts it and prunes every group that contains these members. A
            ``SEARCH_MISS`` prunes nothing.
        """


@dataclass(frozen=True, slots=True, eq=False)
class CommonDesignOptions(ImmutableArrayRecord):
    """Settings of :func:`find_common_design`.

    Family grouping and optimization workflows take the same record through their
    ``common_design`` argument.

    Attributes
    ----------
    known_designs : FloatArray | None
        Designs checked before optimization, one per row.
    score_function : ScoreFunction | None
        Function returning one score per design row; a row needs a score at most zero. Positive
        infinity rejects a row; negative infinity is an inactive score; NaN is an error. A row
        outside a region receives the positive score ``max(|s|, tiny)``, so the function cannot
        certify a rejected row. Inside every region the function keeps its sign and can add
        requirements. ``None`` uses the membership-signed :func:`component_cumulative_score`.
    check_existing_samples : bool, default=True
        Whether retained inside samples of the regions join the known designs.
    stop_when_existing_feasible : bool, default=False
        Whether a verified known design or retained sample ends the search.
    check_score_optimization : bool, default=True
        Whether the continuous score search runs after the known designs.
    score_optimizer : BoundedOptimizer | Callable[..., SubproblemResult]
        Bounded optimizer of the score search, called with the :class:`BoundedOptimizer`
        signature. Default :func:`~designoptpy.sso.family.search_adapters.scipy_bounded_optimizer`
        (local SLSQP). A global optimizer with the same signature searches nonconvex or
        disconnected intersections more thoroughly at a much higher cost.
    score_optimizer_options : Mapping[str, object] | None
        Keyword arguments of the score optimizer, passed unchanged.
    use_variant_score : bool, default=True
        Whether the default score applies the variant-score transform; see
        :func:`component_cumulative_score`.
    variant_score_policy : DeficitScoringPolicy | None, default=None
        Weights and rules of the variant score of the default score (see
        :func:`component_cumulative_score`). The policy reaches the solver objective, the
        membership inequality, the ``"cumulative"`` ranking of the pooled rows, and the
        comparison of the refinement with the retained witness. ``deficit_weight`` is a scalar
        or one weight per region of the call: the supplied regions of
        :func:`find_common_design`, or the product variants of a grouping or family call, whose
        subset searches use the weights of their members in member order. Membership alone
        decides feasibility, so the policy changes rankings, starts, and witnesses, never the
        sign of a score. ``None`` uses unit weights and the default rules. It requires
        ``use_variant_score=True`` and ``score_function=None``.
    constraint_function : Callable[..., object] | None
        Physical inequality residuals of one design: an array that is feasible at or below
        ``feasibility_tolerance``. Negative infinity is inactive; positive infinity rejects the
        design; NaN is an error. A tuple raises ``TypeError``: equalities belong to the
        ``family_constraint_function`` of the cost workflows. For pooled rows, the function
        runs in ranking order up to the first passing row (step 2 of
        :func:`find_common_design`), so a NaN or tuple on a later row does not raise.
    constraint_options : Mapping[str, object] | None
        Keyword arguments of ``constraint_function``.
    membership_residual_function : Callable[..., object] | None
        Optional extra membership guidance for the solver, called as
        ``membership_residual_function(designs, regions, **membership_residual_options)`` with
        one design row. It returns finite real residual columns; values at or below zero describe
        acceptance. The solver receives them after the signed score column. They never replace
        the membership check. Default ``None``.
    membership_residual_options : Mapping[str, object] | None
        Keyword arguments of ``membership_residual_function``. Default ``None``.
    existing_sample_ranking : {"worst-case", "cumulative"}, default="worst-case"
        Ranking of verified known designs and retained samples. ``"worst-case"`` prefers the
        smallest largest region score, that is, the deepest margin in the tightest region.
        ``"cumulative"`` prefers the smallest optimization score (the default
        membership-signed cumulative score, or the ``score_function`` value).
    initial_design : FloatArray | None
        Explicit start of the score search: a finite vector of the region dimension inside the
        common bounds. ``None`` starts from the selected pooled row, clipped to the bounds: the
        best verified row, or the first pooled row when no row passes. Without pooled rows, the
        search starts from the bound midpoint.
    feasibility_tolerance : float, default=1e-6
        Absolute allowance of the physical inequality residuals, the linear residuals of
        ``linear_inequalities`` and ``linear_equalities``, and the solver residuals at
        verification: an inequality residual ``r`` passes when ``r <= feasibility_tolerance``,
        an equality residual when ``|r| <= feasibility_tolerance``. Bounds and region
        membership have no allowance.
    cancellation : callable | None
        Predicate checked before each scoring step: the batch of known and retained rows, and
        every row that the solver or the verification scores. A stopped search keeps its
        verified retained witness or returns a search miss. Its reason is ``"cancelled"``.
        :func:`~designoptpy.sso.family.clique_compatible_groups` then ends with a cancelled
        result, because the stop is not evidence about the subset.
    check_with_linear_program : bool, default=True
        Whether a search without a witness runs the linear-program intersection test of
        :func:`~designoptpy.sso.family.polyhedral.polyhedral_intersection` when every region is
        a planar or a bounding-box region. False keeps the numerical search alone.
    physical_linear_inequalities : tuple[FloatArray, FloatArray] | None
        Optional rows ``(A, b)`` of an outer linear description of the physical constraint:
        every design whose physical residuals are at most ``feasibility_tolerance`` satisfies
        ``A @ x <= b`` within ``feasibility_tolerance``, that is,
        ``A @ x - b <= feasibility_tolerance``. Component hull facets are an example: their
        physical residual is the facet residual, so they meet the rows only within the
        tolerance. The linear program relaxes each row by this allowance; the witness check
        still calls ``constraint_function``. Default ``None``.
    linear_inequalities : tuple[FloatArray, FloatArray] | None
        Hard linear requirements ``A @ x <= b`` of every witness, within
        ``feasibility_tolerance``: a design passes when every residual ``A @ x - b`` is finite
        and at most ``feasibility_tolerance``. ``A`` needs one column per design variable and
        one ``b`` per row. The rows qualify the known designs and retained samples, constrain
        the score search, decide the verification of every point (reasons
        ``"nonfinite-linear-residual"`` and ``"linear-inequality"``), and enter the
        linear-program test before the physical rows. ``physical_linear_inequalities`` stays a
        description of the physical constraint for the linear program only. The
        product-family cost searches reject options that set this field, because they take
        their linear rows per sharing assignment; the grouping searches keep the rows. Default
        ``None``.
    linear_equalities : tuple[FloatArray, FloatArray] | None
        Hard linear requirements ``E @ x = e`` of every witness: a design passes when every
        residual ``E @ x - e`` is finite and at most ``feasibility_tolerance`` in magnitude
        (reason ``"linear-equality"``). The linear-program test receives them as equality rows.
        Otherwise as ``linear_inequalities``, also the rule of the family cost searches.
        Default ``None``.
    reuse_observations : bool, default=True
        Whether one search scores each distinct design row once (exact observation reuse). The
        solver requests the objective and the inequalities at the same points, and the result
        steps score the returned design again; these requests then reuse the stored scores.
        Within the score solve, ``constraint_function`` and ``membership_residual_function``
        also run once per distinct design. ``evaluations`` counts the rows that were actually
        scored. The membership check of the verification still classifies again, and
        ``cancellation`` is still checked before every request. The reuse assumes deterministic
        regions and callbacks. Set False for a model that can change between calls.
    linear_program_before_score_search : bool, default=False
        Whether the linear-program test of step 5 runs before the score search, when step 2
        retains no witness. A checked emptiness certificate then returns
        ``CERTIFIED_INFEASIBLE`` at once, and the score search does not run. Other decisions
        continue with the score search, and step 5 reuses the test. The test needs
        ``check_with_linear_program``, and it does not run early with a ``cancellation``
        predicate or a ``score_optimizer`` other than the default. Outcomes of the subsets
        that the certificate proves empty stay the same, but their ``evaluations`` fall,
        ``evidence`` is ``None``, and errors of the skipped score search do not occur. If
        ``physical_linear_inequalities`` wrongly exclude a physically feasible design, the
        early certificate wins where the score search could find a witness. A subset that
        the score search decides pays one linear program more.
    accept_linear_program_witness : bool, default=False
        Whether the early test also returns its verified point, with reason
        ``"linear-program"``, instead of running the score search: the Chebyshev center of an
        interior test or the minimax point of an undecided test. A point that fails the check
        continues with the score search. It requires ``linear_program_before_score_search``.
        This reduces search thoroughness: the returned design is the center of the largest
        inscribed ball (or the point of smallest largest residual), not the design with the
        best score, so witness designs, scores, and the starts of later cost solves change.
    store_certificate_core : bool, default=False
        Whether a family subset search also proves the infeasible core of a linear-program
        certificate. The certificate of a subset often rests on a few of its regions. After such
        a certificate, the search tests that smaller core again with its own common bounds. A
        checked certificate of the core is stored, so every later superset of the core is
        pruned as certified infeasible without a search; otherwise nothing is stored. Each
        stored core is a checked proof, but result signals change: a superset whose own search
        would end as a search miss is reported certified infeasible
        (``"certified-infeasible-subset"``), ``subset_results`` gains cores that no traversal
        requested, ``failed_superset_prunes`` rises, and the search counters fall. A failed
        core test costs one linear program. :func:`find_common_design` alone ignores it.

    Raises
    ------
    TypeError
        A callable field has the wrong type, ``variant_score_policy`` is neither a
        ``DeficitScoringPolicy`` nor ``None``, or ``feasibility_tolerance`` is not a real
        number.
    ValueError
        ``existing_sample_ranking`` is unknown, ``initial_design`` is not a finite vector,
        ``feasibility_tolerance`` is negative or not finite, or ``variant_score_policy`` comes
        with ``use_variant_score=False`` or with a ``score_function``. The policy would be an
        unused input in both cases. Also if ``physical_linear_inequalities``,
        ``linear_inequalities``, or ``linear_equalities`` is not a finite pair ``(A, b)`` with
        one ``b`` per row. The column count is checked by the search, which knows the region
        dimension.

    Notes
    -----
    Worst-case ranking is maximin ranking: it maximizes the smallest margin over the regions.
    Cumulative ranking balances the margins through their geometric mean. Both rankings choose
    among verified rows only; neither changes feasibility.
    """

    known_designs: FloatArray | None = None
    score_function: ScoreFunction | None = None
    check_existing_samples: bool = True
    stop_when_existing_feasible: bool = False
    check_score_optimization: bool = True
    score_optimizer: BoundedOptimizer | Callable[..., SubproblemResult] = scipy_bounded_optimizer
    score_optimizer_options: Mapping[str, object] | None = None
    use_variant_score: bool = True
    variant_score_policy: DeficitScoringPolicy | None = None
    constraint_function: Callable[..., object] | None = None
    constraint_options: Mapping[str, object] | None = None
    membership_residual_function: MembershipResidualFunction | None = None
    membership_residual_options: Mapping[str, object] | None = None
    existing_sample_ranking: ExistingSampleRanking = "worst-case"
    initial_design: FloatArray | None = None
    feasibility_tolerance: float = DEFAULT_FEASIBILITY_TOLERANCE
    cancellation: Callable[[], bool] | None = None
    check_with_linear_program: bool = True
    physical_linear_inequalities: tuple[FloatArray, FloatArray] | None = None
    linear_inequalities: tuple[FloatArray, FloatArray] | None = None
    linear_equalities: tuple[FloatArray, FloatArray] | None = None
    reuse_observations: bool = True
    linear_program_before_score_search: bool = False
    accept_linear_program_witness: bool = False
    store_certificate_core: bool = False

    def __post_init__(self) -> None:
        """Validate the search controls and store read-only copies of option data.

        No call-time inputs.

        The method reads ``score_optimizer``, optional ``membership_residual_function`` and
        ``cancellation``, the optional ``variant_score_policy`` with ``use_variant_score`` and
        ``score_function``, ``existing_sample_ranking``, optional ``initial_design``, the three
        optional pairs of linear rows, and ``feasibility_tolerance``. Collaborators must be
        callable when supplied. A policy needs
        the default variant score. Ranking is worst-case or cumulative; an initial design is a
        finite vector. The method normalizes the finite nonnegative feasibility tolerance and
        stores independent read-only option data. Valid settings alone do not prove a common
        design exists. The weight width of a policy is checked by the search, which knows the
        regions of the call.

        Returns
        -------
        None
            No return value.
        """
        if not callable(self.score_optimizer):
            raise TypeError("score_optimizer must be callable")
        for name in ("membership_residual_function", "cancellation"):
            value = getattr(self, name)
            if value is not None and not callable(value):
                raise TypeError(f"{name} must be callable or None")
        if (
            _validate_variant_score_policy(self.variant_score_policy, self.use_variant_score)
            is not None
            and self.score_function is not None
        ):
            raise ValueError("variant_score_policy requires score_function=None")
        object.__setattr__(
            self,
            "existing_sample_ranking",
            parse_choice(
                self.existing_sample_ranking,
                ("worst-case", "cumulative"),
                name="existing_sample_ranking",
            ),
        )
        if self.initial_design is not None:
            start = as_float_array(self.initial_design, name="initial_design")
            if start.ndim != 1 or not np.all(np.isfinite(start)):
                raise ValueError("initial_design must be a finite vector or None")
        if not isinstance(self.check_with_linear_program, bool):
            raise TypeError("check_with_linear_program must be a boolean")
        for name in (
            "reuse_observations",
            "linear_program_before_score_search",
            "accept_linear_program_witness",
            "store_certificate_core",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean")
        if self.accept_linear_program_witness and not self.linear_program_before_score_search:
            raise ValueError(
                "accept_linear_program_witness requires linear_program_before_score_search"
            )
        for name in ("physical_linear_inequalities", "linear_inequalities", "linear_equalities"):
            object.__setattr__(self, name, _linear_rows(getattr(self, name), name))
        object.__setattr__(
            self,
            "feasibility_tolerance",
            _validate_feasibility_tolerance(self.feasibility_tolerance),
        )
        ImmutableArrayRecord.__post_init__(self)


class _CommonDesignStopError(RuntimeError):
    """Signal a cancellation request inside the common-design search."""


def find_common_design(
    regions: Sequence[RegionQuery],
    options: CommonDesignOptions | None = None,
) -> CommonDesignResult:
    """Find a design that lies in every region, or report why none was established.

    The function works in five steps:

    1. It intersects the declared bounds and the membership boxes of the regions (see
       :func:`common_bounds`). An empty intersection returns ``CERTIFIED_INFEASIBLE`` with
       reason ``"disjoint-bounds"``.
    2. It pools ``known_designs`` and, optionally, the retained inside samples. It keeps the
       first best-ranked verified row as the retained witness. A verified row lies in the exact
       common bounds, every region accepts it, its linear rows pass, and its physical
       inequalities are at most ``feasibility_tolerance``. The ranking is
       ``existing_sample_ranking``. The physical
       check visits the membership-valid rows in ranking order and stops at the first pass,
       because no later row can be selected. When no row passes, it keeps the first pooled row
       as an unverified diagnostic row. With ``stop_when_existing_feasible``, a retained
       witness ends the search. ``pooled_rows`` of the result counts the scored pooled rows,
       and ``pooled_member_rows`` the rows inside the bounds with a signed score at most zero
       and passing linear rows, before the physical check.
    3. Unless disabled, it runs the score search through the shared solve-and-verify step of
       :mod:`.search_adapters`. The start is ``initial_design``, else the retained witness or
       the diagnostic row clipped to the bounds, else the bound midpoint. The solver objective
       is the membership-signed optimization score. The solver inequalities are the physical
       residuals, the same signed score, the optional membership guidance columns, and the
       linear inequality columns ``A @ x - b``, in this order; the linear equality columns
       ``E @ x - e`` are the solver equalities. The function verifies the start and the solver
       proposal: exact bounds, the linear rows, membership in every region, and inequality
       residuals at most ``feasibility_tolerance``. The verification is independent of the
       solver unless ``reuse_observations`` is on (the default): then it reads the scores and
       residuals that the solver observed at the same design, and membership classifies
       again.
    4. It keeps the retained witness unless the verified refinement has a strictly lower
       optimization score.
    5. Without a witness, and with ``check_with_linear_program``, it runs the linear-program
       intersection test when every region is a planar or a bounding-box region (see
       :func:`~designoptpy.sso.family.polyhedral.polyhedral_intersection`). The caller rows of
       the test are ``linear_inequalities`` followed by ``physical_linear_inequalities``, and
       ``linear_equalities``. It verifies the point of the test like any other witness (reason
       ``"linear-program"``): the Chebyshev center of an interior test or the minimax point of
       an undecided test. The check is the one of step 2: a membership-signed score at most
       zero, the exact common bounds, the linear rows, and the physical residuals at most
       ``feasibility_tolerance``. A checked Farkas certificate
       returns ``CERTIFIED_INFEASIBLE`` with reason ``"linear-program-certificate"``. Otherwise
       the search miss stands. The test also runs after a disabled score search.
       ``linear_program`` of the result keeps the evidence.
       With ``linear_program_before_score_search``, the test runs before step 3 instead when
       step 2 retains no witness; see :class:`CommonDesignOptions`.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        Regions with one shared coordinate dimension.
    options : CommonDesignOptions | None
        Search settings; ``None`` uses the defaults.

    Returns
    -------
    CommonDesignResult
        Witness or diagnostic proposal, membership-signed score, bounds, outcome, reason, and
        the evidence of the score search. ``evaluations`` counts scored design rows; with
        ``reuse_observations``, a row whose stored scores are reused counts once.
        Reasons: ``"no-regions"``, ``"disjoint-bounds"``, ``"existing-design"`` (a known
        design or retained sample), ``"score-search-disabled"``, ``"score-search-proposal"``
        (the verified solver proposal), ``"score-search-start"`` (the verified start),
        ``"score-search-miss"``, ``"linear-program"`` (the verified point of the
        linear-program test: the Chebyshev center of an interior test or the minimax point of
        an undecided test; ``linear_program.decision`` tells which),
        ``"linear-program-certificate"`` (certified emptiness), and ``"cancelled"``.

    Raises
    ------
    TypeError
        A region lacks a :class:`RegionQuery` member, options has the wrong type, or the
        constraint function returns a tuple.
    ValueError
        Region data, known designs, scores, constraints, guidance residuals, solver proposals,
        or ``initial_design`` are invalid. ``initial_design`` must be a finite vector inside the
        common bounds. The function checks it after step 2, so an early stop at a retained
        witness does not check it. Also if ``linear_inequalities`` or ``linear_equalities``
        have another column count than the region dimension; this check runs before step 1, so
        it also runs for disjoint bounds.

    Notes
    -----
    The membership-signed score is at most zero exactly when every region accepts the design,
    and near a smooth region boundary its magnitude changes continuously. As the objective and
    as a solver inequality, it therefore gives a gradient-based solver information that leads
    toward the shared region. Infinite signals reach the solver as ``-1`` (inactive) or ``+1``
    (rejected). A solver can stop within its own tolerance outside a boundary, so the
    membership check without tolerance decides every witness.

    The default solver runs one local SLSQP solve from the start. It is cheap, but it can miss a
    witness of a nonconvex or disconnected intersection. A global optimizer supplied as
    ``score_optimizer`` searches such intersections more thoroughly at a much higher cost. A
    failed search is a search miss, never an infeasibility proof.

    The solver objective is a pure score function. A feasible point that the solver evaluates
    but does not propose is not returned: the verification covers the retained rows, the start,
    and the proposal only. Which iterate a solver proposes, for example a best feasible iterate,
    belongs to the solver.

    Thin overlaps hold no retained sample, and the score search, which is nonsmooth at region
    boundaries, can stall on them. Disjoint regions with overlapping boxes are not proved
    empty by the bounds. The linear-program step decides both cases for planar and box regions.
    An intersection of zero volume, such as two regions that touch along a plane, is undecided;
    its minimax point lies on the shared plane, so the check makes it the witness when every
    region accepts it. The check trusts no LP output, so a verified point cannot be false.

    The linear rows are requirements of every witness, unlike the physical rows, which only
    describe the physical constraint for the linear program. Every step checks them with the
    one allowance ``feasibility_tolerance``, so every returned witness satisfies them within
    it. The certificate covers the same rows with the same allowance, so a certified empty
    intersection excludes every design that the search could accept. A residual that
    overflows rejects its design, because the computed value proves nothing about the exact
    one: the rule is conservative.
    """
    return _find_common_design(regions, options)


def _find_common_design(
    regions: Sequence[RegionQuery],
    options: CommonDesignOptions | None,
    *,
    linear_program: PolyhedralIntersection | None = None,
) -> CommonDesignResult:
    """Run :func:`find_common_design`, optionally with a stored linear-program test.

    The steps, inputs, results, and errors are those of :func:`find_common_design`.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        Regions with one shared coordinate dimension.
    options : CommonDesignOptions | None
        Search settings; ``None`` uses the defaults.
    linear_program : PolyhedralIntersection | None, keyword-only
        Test of step 5 that an earlier search of the same regions returned in this call, or
        ``None``. The test depends only on the regions, their common bounds, the caller rows
        (``linear_inequalities`` followed by ``physical_linear_inequalities``, and
        ``linear_equalities``), and ``feasibility_tolerance``, so step 5 uses it instead of a
        new linear program. Step 5 still checks the point of the stored test
        again, the center of an interior test and the minimax point of an undecided test,
        because ``score_function`` and ``constraint_function`` can keep state.

    Returns
    -------
    CommonDesignResult
        Result of the search, as in :func:`find_common_design`, with the pooled-row counts of
        step 2 (``pooled_rows`` and ``pooled_member_rows``) on every outcome.
    """
    pooled = _PooledRows()
    result = _search_common_design(regions, options, linear_program, pooled)
    if pooled.rows == 0:
        return result
    return replace(result, pooled_rows=pooled.rows, pooled_member_rows=pooled.member_rows)


@dataclass(slots=True)
class _PooledRows:
    """Pooled-row counts that step 2 of one common-design search records.

    Attributes
    ----------
    rows : int
        Scored pooled rows: known designs plus retained inside samples.
    member_rows : int
        Pooled rows inside the exact common bounds with a signed score at most zero whose
        linear rows pass, counted before the physical check.
    """

    rows: int = 0
    member_rows: int = 0


def _search_common_design(
    regions: Sequence[RegionQuery],
    options: CommonDesignOptions | None,
    linear_program: PolyhedralIntersection | None,
    pooled: _PooledRows,
) -> CommonDesignResult:
    """Run the steps of :func:`find_common_design` and record the pooled-row counts of step 2.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        Regions with one shared coordinate dimension.
    options : CommonDesignOptions | None
        Search settings; ``None`` uses the defaults.
    linear_program : PolyhedralIntersection | None
        Stored test of step 5, as in :func:`_find_common_design`, or ``None``.
    pooled : _PooledRows
        Counts that step 2 sets after it scores the pool; they stay zero when step 2 scores
        nothing. :func:`_find_common_design` attaches them to the returned result.

    Returns
    -------
    CommonDesignResult
        Result of the search without the pooled-row counts.
    """
    settings = CommonDesignOptions() if options is None else options
    if not isinstance(settings, CommonDesignOptions):
        raise TypeError("options must be CommonDesignOptions or None")
    if not regions:
        return CommonDesignResult(
            False,
            None,
            np.inf,
            0,
            outcome=SearchOutcome.SEARCH_MISS,
            reason="no-regions",
        )
    # Validate the regions once; the scored rows below use them without further checks.
    dimension = _validate_regions(regions)
    _check_variant_weight_width(settings.variant_score_policy, len(regions))
    _check_linear_row_width(settings, dimension)
    selected = tuple(regions)
    bounds = _bound_intersection(selected)
    if bounds is None:
        return CommonDesignResult(
            False,
            None,
            np.inf,
            0,
            outcome=SearchOutcome.CERTIFIED_INFEASIBLE,
            reason="disjoint-bounds",
            certificate="empty-bound-intersection",
        )
    lower, upper = bounds
    tolerance = settings.feasibility_tolerance
    # Caller rows of the linear-program test: the linear rows first, then the physical rows.
    caller_inequalities, caller_equalities = _linear_program_rows(settings)
    has_linear_rows = (
        settings.linear_inequalities is not None or settings.linear_equalities is not None
    )
    cancellation = settings.cancellation
    constraint_function = settings.constraint_function
    constraint_kwargs = dict(settings.constraint_options or {})
    guidance_function = settings.membership_residual_function
    guidance_kwargs = dict(settings.membership_residual_options or {})
    evaluations = 0
    # The membership boxes are read once per search: a cut region without sampling bounds
    # computes its box from all of its definition rows at every read.
    declared_boxes = tuple(region.membership_box for region in selected)
    # Scores of single rows by the bits of the row, kept for this search (reuse_observations).
    row_scores: dict[bytes, tuple[FloatArray, FloatArray]] = {}

    def scored_rows(
        matrix: FloatArray, *, check_cancellation: bool = True
    ) -> tuple[FloatArray, FloatArray]:
        """Classify design rows once and return their signed and region scores.

        With ``reuse_observations``, a single row that this search scored before returns its
        stored scores. It then counts no evaluation, and the cancellation check still runs
        first, so the cancellation timing does not change.

        Parameters
        ----------
        matrix : FloatArray, shape (n_rows, n_variables)
            Finite design rows.
        check_cancellation : bool, default=True
            Whether to check the cancellation predicate first.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Membership-signed optimization score of shape ``(n_rows,)``, and the region-score
            matrix of shape ``(n_rows, n_regions)``.

        Raises
        ------
        _CommonDesignStopError
            If cancellation is requested before the rows are scored.
        ValueError
            If the score function does not return one score per row, or returns NaN.
        """
        nonlocal evaluations
        if check_cancellation and cancellation is not None and cancellation():
            raise _CommonDesignStopError("cancelled")
        key = None
        if settings.reuse_observations and matrix.shape[0] == 1:
            key = np.ascontiguousarray(matrix, dtype=np.float64).tobytes()
            if key in row_scores:
                return row_scores[key]
        evaluations += matrix.shape[0]
        inside, region_scores = _memberships_and_scores(selected, matrix, declared_boxes)
        if settings.score_function is None:
            values = _aggregate_region_scores(
                region_scores, settings.use_variant_score, settings.variant_score_policy
            )
            signed = _membership_signed(values, inside)
        else:
            values = as_float_array(settings.score_function(matrix), name="score_function")
            values = values.reshape(-1)
            if values.size != matrix.shape[0] or np.any(np.isnan(values)):
                raise ValueError("score_function must return one score per design without NaN")
            signed = _outside_signed(values, inside)
        if key is not None:
            row_scores[key] = (signed, region_scores)
        return signed, region_scores

    def physical(design: FloatArray) -> FloatArray:
        """Return the raw physical inequality residuals of one design (empty without them).

        Parameters
        ----------
        design : ndarray of shape (n_dimensions,)
            One common-design candidate in the physical callback's coordinate units.

        Returns
        -------
        ndarray
            Flat physical inequality residuals; nonpositive values satisfy constraints.
            The result is an empty float64 vector when no constraint callback is configured.
        """
        if constraint_function is None:
            return np.empty(0, dtype=np.float64)
        return _inequality_values(
            constraint_function(design, **constraint_kwargs), "constraint_function"
        )

    def guidance(design: FloatArray) -> FloatArray:
        """Return the membership guidance columns of one design for the solver.

        Parameters
        ----------
        design : ndarray of shape (n_dimensions,)
            One common-design candidate.

        Returns
        -------
        ndarray
            Flat finite residuals of ``membership_residual_function`` for the one design row.

        Raises
        ------
        ValueError
            If a guidance residual is not finite.
        """
        assert guidance_function is not None
        values = as_float_array(
            guidance_function(design[None, :], selected, **guidance_kwargs),
            name="membership_residual_function",
        ).reshape(-1)
        if not np.all(np.isfinite(values)):
            raise ValueError("membership_residual_function must return finite residuals")
        return values

    # With reuse_observations, the score solve of step 3 computes the physical residuals and the
    # guidance columns once per distinct design. Its scores come from scored_rows, whose memo
    # follows the cancellation check. The solve step itself therefore keeps no memo, so every
    # solver request and every check of the verification checks cancellation first.
    solve_physical = _remembered(physical) if settings.reuse_observations else physical
    solve_guidance = _remembered(guidance) if settings.reuse_observations else guidance

    def solver_score(design: FloatArray) -> float:
        """Return the signed score of one design with ``+inf`` as ``1`` and ``-inf`` as ``-1``.

        Parameters
        ----------
        design : ndarray of shape (n_dimensions,)
            One common-design candidate.

        Returns
        -------
        float
            Signed maximum region score, with positive and negative infinity mapped to
            +1 and -1 for the numerical solver. This finite transform keeps the sign;
            it does not replace the exact membership check used for acceptance.
        """
        score = float(scored_rows(np.asarray(design, dtype=np.float64)[None, :])[0][0])
        return _finite_score(score)

    def solver_inequality(design: FloatArray) -> FloatArray:
        """Return the raw physical residuals, the signed score, and the guidance columns.

        Parameters
        ----------
        design : ndarray of shape (n_dimensions,)
            One common-design candidate.

        Returns
        -------
        ndarray
            Concatenated physical residuals, region score, and optional finite guidance
            residuals. Nonpositive entries are feasible. Guidance adds search direction;
            final acceptance still checks exact region membership.
        """
        values = np.asarray(design, dtype=np.float64)
        parts = [solve_physical(values), scored_rows(values[None, :])[0]]
        if guidance_function is not None:
            parts.append(solve_guidance(values))
        return np.concatenate(parts)

    def membership(design: FloatArray) -> bool:
        """Return whether every region accepts one design; this check has no tolerance.

        Parameters
        ----------
        design : ndarray of shape (n_dimensions,)
            One candidate in the shared region coordinates.

        Returns
        -------
        bool
            True only when every selected region accepts the candidate through its
            membership contract. The check applies no additional optimization tolerance. It
            classifies at every call and reuses no stored score, so the verification of a
            point stays independent of the solver requests.
        """
        return bool(_memberships_and_scores(selected, design[None, :], declared_boxes)[0][0])

    def linear_rows_pass(design: FloatArray) -> bool:
        """Return whether one design passes the linear rows of the options.

        Parameters
        ----------
        design : ndarray of shape (n_dimensions,)
            One finite candidate.

        Returns
        -------
        bool
            True when every linear residual is finite and every inequality and absolute
            equality residual is at most ``feasibility_tolerance``; always true without rows.
            The rule is the linear check of the score-search verification.
        """
        return (
            _linear_check(
                design, settings.linear_inequalities, settings.linear_equalities, tolerance
            )[0]
            is None
        )

    def linear_program_step(miss: CommonDesignResult) -> CommonDesignResult:
        """Decide a search miss with the linear-program intersection test (step 5).

        Parameters
        ----------
        miss : CommonDesignResult
            Search miss of the earlier steps.

        Returns
        -------
        CommonDesignResult
            A verified witness of the test (the Chebyshev center of an interior test or the
            minimax point of an undecided test, see :func:`_linear_program_candidate`), a
            certified-infeasible result, or the miss with the test evidence in
            ``linear_program``. A cancellation during the verification returns the cancelled
            miss.
        """
        if not settings.check_with_linear_program:
            return miss
        test = (
            polyhedral_intersection(
                selected,
                lower,
                upper,
                physical_inequalities=caller_inequalities,
                physical_equalities=caller_equalities,
                feasibility_tolerance=tolerance,
            )
            if linear_program is None
            else linear_program
        )
        # The check trusts no LP output: the score, the exact bounds, the linear rows, and the
        # physical residuals decide, as for every other witness candidate.
        design = _linear_program_candidate(test)
        if design is not None:
            try:
                signed = float(scored_rows(design[None, :])[0][0])
            except _CommonDesignStopError as stop:
                return replace(stopped(str(stop)), linear_program=test)
            in_bounds = bool(np.all((design >= lower) & (design <= upper)))
            if (
                signed <= 0.0
                and in_bounds
                and linear_rows_pass(design)
                and bool(np.all(physical(design) <= tolerance))
            ):
                return CommonDesignResult(
                    True,
                    design,
                    signed,
                    evaluations,
                    lower,
                    upper,
                    reason="linear-program",
                    evidence=miss.evidence,
                    linear_program=test,
                )
        if test.decision == "empty":
            return CommonDesignResult(
                False,
                None,
                np.inf,
                evaluations,
                lower,
                upper,
                outcome=SearchOutcome.CERTIFIED_INFEASIBLE,
                reason="linear-program-certificate",
                certificate=test,
                evidence=miss.evidence,
                linear_program=test,
            )
        return replace(miss, evaluations=evaluations, linear_program=test)

    # Step 2: verify known designs and retained inside samples, then rank the verified rows.
    retained: FloatArray | None = None
    retained_score = np.inf
    diagnostic: FloatArray | None = None
    diagnostic_score = np.inf
    parts: list[FloatArray] = []
    if settings.known_designs is not None:
        known = _candidate_matrix(settings.known_designs, dimension, "known_designs")
        # An empty known-design matrix adds no row, so an empty pool skips the ranking.
        if known.shape[0]:
            parts.append(known)
    if settings.check_existing_samples:
        parts.extend(
            samples
            for region in selected
            if (samples := _region_existing_samples(region, dimension)).shape[0]
        )

    def stopped(reason: str) -> CommonDesignResult:
        """Return the retained witness after a stop, or else an unresolved search miss.

        Parameters
        ----------
        reason : str
            Stop-reason token, such as a work limit or cancellation.

        Returns
        -------
        CommonDesignResult
            A feasible result containing the retained witness, when one exists. Otherwise
            the result is SEARCH_MISS with the retained diagnostic candidate and work counts.
            Stopping the search does not certify infeasibility.
        """
        if retained is not None:
            return CommonDesignResult(
                True, retained, retained_score, evaluations, lower, upper, reason=reason
            )
        return CommonDesignResult(
            False,
            diagnostic,
            diagnostic_score,
            evaluations,
            lower,
            upper,
            outcome=SearchOutcome.SEARCH_MISS,
            reason=reason,
        )

    if parts:
        pool = np.vstack(parts)
        try:
            signed, region_scores = scored_rows(pool)
        except _CommonDesignStopError as stop:
            return stopped(str(stop))
        # A signed score at or below zero means that every region accepts the row.
        valid = (signed <= 0.0) & np.all((pool >= lower) & (pool <= upper), axis=1)
        if has_linear_rows:
            # Each row uses the check of the verification, so a retained row passes it again.
            for row in np.flatnonzero(valid):
                valid[row] = linear_rows_pass(pool[row])
        # The counts describe the candidates before the physical check clears failing rows.
        pooled.rows = pool.shape[0]
        pooled.member_rows = int(np.count_nonzero(valid))
        if settings.existing_sample_ranking == "worst-case":
            ranking = np.max(region_scores, axis=1)
        else:
            ranking = signed
        ranking = np.where(valid, -np.abs(ranking), np.inf)
        # Without a physical constraint, every valid row passes the physical check.
        # With one, the check visits the membership-valid rows in stable ranking order: the
        # lowest ranking first, and the first pooled row among equal rankings. A failing row
        # loses its ranking. The check stops at the first passing row, because the selection
        # below then picks that row and no row after it (a rank-ordered early stop).
        if constraint_function is not None:
            members = np.flatnonzero(valid)
            for row in members[np.argsort(ranking[members], kind="stable")]:
                if np.all(physical(pool[row]) <= tolerance):
                    break
                valid[row] = False
                ranking[row] = np.inf
        # The first lowest ranking selects the row. Without a verified row, every ranking is
        # infinite, so the first pooled row becomes the diagnostic row.
        best = int(np.argmin(ranking))
        if valid[best]:
            retained, retained_score = pool[best].copy(), float(signed[best])
        else:
            diagnostic, diagnostic_score = pool[best].copy(), float(signed[best])
        if retained is not None and settings.stop_when_existing_feasible:
            return CommonDesignResult(
                True,
                retained,
                retained_score,
                evaluations,
                lower,
                upper,
                reason="existing-design",
            )

    # A supplied start is validated after an early retained-witness stop.
    supplied_start = _validated_initial_design(settings.initial_design, lower, upper)
    if not settings.check_score_optimization:
        if retained is not None:
            return CommonDesignResult(
                True,
                retained,
                retained_score,
                evaluations,
                lower,
                upper,
                reason="existing-design",
            )
        return linear_program_step(
            CommonDesignResult(
                False,
                diagnostic,
                diagnostic_score,
                evaluations,
                lower,
                upper,
                outcome=SearchOutcome.SEARCH_MISS,
                reason="score-search-disabled",
            )
        )

    # Optional early step 5: a certificate makes the score search unnecessary, because no row
    # can pass the witness check in an empty intersection. With accept_linear_program_witness,
    # a verified LP point (of an interior or an undecided test) ends the search too. Other
    # outcomes continue with the score search, and step 5 below reuses the test.
    if (
        settings.linear_program_before_score_search
        and retained is None
        and settings.check_with_linear_program
        and cancellation is None
        and settings.score_optimizer is scipy_bounded_optimizer
    ):
        if linear_program is None:
            linear_program = polyhedral_intersection(
                selected,
                lower,
                upper,
                physical_inequalities=caller_inequalities,
                physical_equalities=caller_equalities,
                feasibility_tolerance=tolerance,
            )
        if linear_program.decision == "empty" or (
            settings.accept_linear_program_witness
            and _linear_program_candidate(linear_program) is not None
        ):
            early = linear_program_step(
                CommonDesignResult(
                    False,
                    diagnostic,
                    diagnostic_score,
                    evaluations,
                    lower,
                    upper,
                    outcome=SearchOutcome.SEARCH_MISS,
                    reason="score-search-miss",
                )
            )
            if not early.search_miss:
                return early

    # Step 3: one solve of the score search, then independent verification of start and proposal.
    if supplied_start is not None:
        start = supplied_start
    else:
        reference = retained if retained is not None else diagnostic
        start = (lower + upper) / 2.0 if reference is None else np.clip(reference, lower, upper)
    try:
        refinement = _solve_bounded_subproblem(
            settings.score_optimizer,
            settings.score_optimizer_options,
            solver_score,
            start,
            lower,
            upper,
            solver_inequality,
            None,
            membership=membership,
            feasibility_tolerance=tolerance,
            # The memos of this search sit behind the cancellation check (see solve_physical).
            reuse_observations=False,
            linear_inequalities=settings.linear_inequalities,
            linear_equalities=settings.linear_equalities,
        )
    except _CommonDesignStopError as stop:
        return stopped(str(stop))
    evidence = refinement.evidence

    # Step 4: keep the retained witness unless the verified refinement has a strictly lower score.
    if refinement.design is not None and (
        retained is None or refinement.cost < _finite_score(retained_score)
    ):
        score = float(scored_rows(refinement.design[None, :], check_cancellation=False)[0][0])
        source = "proposal" if evidence is not None and evidence.source == "candidate" else "start"
        return CommonDesignResult(
            True,
            refinement.design,
            score,
            evaluations,
            lower,
            upper,
            reason=f"score-search-{source}",
            evidence=evidence,
        )
    if retained is not None:
        return CommonDesignResult(
            True,
            retained,
            retained_score,
            evaluations,
            lower,
            upper,
            reason="existing-design",
            evidence=evidence,
        )
    # No witness: keep the unverified proposal for diagnosis, then try the linear program.
    proposal = None if evidence is None or evidence.candidate is None else evidence.candidate.design
    proposal_score = (
        np.inf
        if proposal is None
        else float(scored_rows(proposal[None, :], check_cancellation=False)[0][0])
    )
    return linear_program_step(
        CommonDesignResult(
            False,
            proposal,
            proposal_score,
            evaluations,
            lower,
            upper,
            outcome=SearchOutcome.SEARCH_MISS,
            reason="score-search-miss",
            evidence=evidence,
        )
    )


def _check_linear_row_width(settings: CommonDesignOptions, dimension: int) -> None:
    """Require one column per design variable in the linear rows of the options.

    Parameters
    ----------
    settings : CommonDesignOptions
        Search settings with validated ``linear_inequalities`` and ``linear_equalities``.
    dimension : int
        Shared design dimension of the regions.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If a matrix has another column count than ``dimension``.
    """
    for name in ("linear_inequalities", "linear_equalities"):
        rows = getattr(settings, name)
        if rows is not None and rows[0].shape[1] != dimension:
            raise ValueError(f"{name} must have one column per design variable")


def _linear_program_rows(
    settings: CommonDesignOptions,
) -> tuple[LinearRows | None, LinearRows | None]:
    """Return the caller rows of the linear-program test of one search.

    The inequality rows are ``linear_inequalities`` followed by
    ``physical_linear_inequalities``; either part can be absent. The equality rows are
    ``linear_equalities``. The test relaxes every caller row by ``feasibility_tolerance``, the
    allowance that the witness checks apply, so a certificate covers every design that the
    search could accept.

    Parameters
    ----------
    settings : CommonDesignOptions
        Search settings.

    Returns
    -------
    tuple[LinearRows | None, LinearRows | None]
        Stacked inequality rows ``(A, b)`` and equality rows ``(E, e)``, each ``None`` when
        absent.

    Raises
    ------
    ValueError
        If the physical rows and the linear inequality rows have different column counts.
    """
    linear = settings.linear_inequalities
    physical = settings.physical_linear_inequalities
    if linear is None or physical is None:
        return (physical if linear is None else linear), settings.linear_equalities
    if physical[0].shape[1] != linear[0].shape[1]:
        raise ValueError("physical inequality rows must have shape (n_rows, n_variables)")
    stacked = (np.vstack((linear[0], physical[0])), np.concatenate((linear[1], physical[1])))
    return stacked, settings.linear_equalities


def _linear_program_candidate(test: PolyhedralIntersection) -> FloatArray | None:
    """Return the witness candidate of a linear-program test, or ``None``.

    An ``"interior"`` test gives its Chebyshev center. An ``"undecided"`` test gives its
    minimax-residual point, the design whose largest normalized residual ``s >= 0`` is
    smallest. That point can still lie in every region: regions that touch along a plane accept
    the points of that plane (``s = 0``), and a design can violate a caller row by up to
    ``feasibility_tolerance``. An ``"empty"`` test proves that no candidate passes, and a
    ``"not-applicable"`` test has no point.

    Parameters
    ----------
    test : PolyhedralIntersection
        Decision and evidence of the test.

    Returns
    -------
    FloatArray | None
        The point that the common-design search checks like any witness, or ``None``.
    """
    if test.decision == "interior":
        return test.point
    if test.decision == "undecided":
        return test.minimax_point
    return None


def _finite_score(score: float) -> float:
    """Return a signed score with ``+inf`` as ``1`` and ``-inf`` as ``-1`` for the solver.

    Parameters
    ----------
    score : float
        Membership-signed score without NaN.

    Returns
    -------
    float
        The score when it is finite; ``1.0`` for a rejected and ``-1.0`` for an inactive row.
    """
    if np.isposinf(score):
        return 1.0
    if np.isneginf(score):
        return -1.0
    return score


def _validated_initial_design(
    value: FloatArray | None, lower: FloatArray, upper: FloatArray
) -> FloatArray | None:
    """Return the supplied score-search start after its bound check, or ``None``.

    Parameters
    ----------
    value : FloatArray | None
        Supplied start, or ``None``.
    lower, upper : FloatArray
        Common bounds of the search.

    Returns
    -------
    FloatArray | None
        A copy of the finite start inside the bounds, or ``None``.

    Raises
    ------
    ValueError
        If the start has the wrong width, is not finite, or lies outside the common bounds.
    """
    if value is None:
        return None
    start = as_float_array(value, name="initial_design")
    if (
        start.shape != lower.shape
        or not np.all(np.isfinite(start))
        or np.any(start < lower)
        or np.any(start > upper)
    ):
        raise ValueError("initial_design must be a finite vector inside the common bounds")
    return start.copy()


# ---------- subset queries


class GroupingLimitReachedError(RuntimeError):
    """Cooperative cancellation or the common-design evaluation budget stopped a family search."""


@dataclass(slots=True)
class _SubsetSearch:
    """Answer common-design queries for subsets of one fixed region collection within one call.

    A query names variant indices. The search returns a conclusive answer stored earlier in the
    call, rejects a subset that contains a certified-infeasible subset, or runs the configured
    search. It verifies a claimed witness independently before storing it. The memo starts empty
    with every call, so nothing is reused across calls. An optional evaluation budget counts
    actual searches only; stored answers are free. Cancellation is checked before each query.

    A search miss is not a conclusive answer, so the memo does not store it. The search keeps
    two records of misses outside the memo, so that they never prune a group or appear in
    ``subset_results``:

    - ``linear_programs`` keeps the linear-program test of each missed subset of the built-in
      search. A later search of the same subset reuses it: the test depends only on the regions,
      their common bounds, and the caller rows, so it gives the same decision. This reuse is
      exact and always on.
    - ``stored_misses`` keeps the missed result itself when ``reuse_search_misses`` is set. A
      later query of the same subset then returns it without a new search.

    Attributes
    ----------
    regions : tuple[RegionQuery, ...]
        One region per product variant.
    memo : _SearchMemo
        Conclusive answers and operation diagnostics of this call.
    options : CommonDesignOptions | None
        Settings of :func:`find_common_design` and of witness verification, or ``None`` for a
        caller-supplied finder.
    finder : CommonDesignFinder | None
        Caller-supplied finder, or ``None`` for :func:`find_common_design`.
    evaluation_budget : int | None
        Maximum number of actual common-design searches in this call, or ``None``.
    cancellation : callable | None
        Optional predicate checked before every query and search.
    stop_on_inner_cancellation : bool
        Whether a search that reports ``"cancelled"`` stops the whole workflow. The result of
        such a search is not evidence about the subset. Grouping sets this flag.
    pattern_checks, common_design_evaluations : int
        Subset queries (including stored answers) and actual searches in this call.
    reuse_search_misses : bool
        Whether a repeated query of a missed subset returns the stored miss without a new
        search. A cancelled search is never reused.
    stored_misses : dict[PatternKey, CommonDesignResult]
        Missed results of this call, kept only with ``reuse_search_misses``.
    linear_programs : dict[PatternKey, PolyhedralIntersection]
        Linear-program tests of the missed subsets of this call.
    bounds_by_members : dict[PatternKey, tuple[FloatArray, FloatArray] | None]
        Common bounds of the member sets that :meth:`group_bounds` returned in this call.
    """

    regions: tuple[RegionQuery, ...]
    memo: _SearchMemo
    options: CommonDesignOptions | None
    finder: CommonDesignFinder | None
    evaluation_budget: int | None = None
    cancellation: Callable[[], bool] | None = None
    stop_on_inner_cancellation: bool = False
    pattern_checks: int = 0
    common_design_evaluations: int = 0
    reuse_search_misses: bool = False
    stored_misses: dict[PatternKey, CommonDesignResult] = field(default_factory=dict)
    linear_programs: dict[PatternKey, PolyhedralIntersection] = field(default_factory=dict)
    bounds_by_members: dict[PatternKey, tuple[FloatArray, FloatArray] | None] = field(
        default_factory=dict
    )

    @classmethod
    def start(
        cls,
        regions: Sequence[RegionQuery],
        common_design: CommonDesignOptions | CommonDesignFinder | None,
        *,
        reuse_search_misses: bool = False,
    ) -> _SubsetSearch:
        """Resolve the single common-design argument of a family workflow.

        ``None`` selects :func:`find_common_design` with default options. A
        :class:`CommonDesignOptions` selects :func:`find_common_design` with those options. A
        function is a caller-supplied finder. An empty region collection is accepted; the
        workflows then return an empty answer.

        Parameters
        ----------
        regions : Sequence[RegionQuery]
            Candidate regions, one per product variant.
        common_design : CommonDesignOptions | CommonDesignFinder | None
            Search settings, a caller finder, or ``None`` for the defaults.
        reuse_search_misses : bool, default=False, keyword-only
            Whether a repeated query of a missed subset reuses the stored miss.

        Returns
        -------
        _SubsetSearch
            Search state with an empty memo and zero counters.

        Raises
        ------
        TypeError
            If ``common_design`` has none of the three forms, a region is invalid, or
            ``reuse_search_misses`` is not a Boolean.
        ValueError
            If the region dimensions differ, or the ``variant_score_policy`` of the options has
            neither a scalar weight nor one weight per product variant.
        """
        if common_design is None:
            options: CommonDesignOptions | None = CommonDesignOptions()
            finder = None
        elif isinstance(common_design, CommonDesignOptions):
            options, finder = common_design, None
        elif callable(common_design):
            options, finder = None, common_design
        else:
            raise TypeError("common_design must be CommonDesignOptions, a finder, or None")
        if not isinstance(reuse_search_misses, bool):
            raise TypeError("reuse_search_misses must be a boolean")
        if regions:
            _validate_regions(regions)
        if options is not None:
            # A grouping or family call takes one weight per product variant.
            _check_variant_weight_width(options.variant_score_policy, len(regions))
        return cls(
            tuple(regions), _SearchMemo(), options, finder, reuse_search_misses=reuse_search_misses
        )

    def group_bounds(self, members: tuple[int, ...]) -> tuple[FloatArray, FloatArray] | None:
        """Return the common bounds of a member set, computed once per call.

        The bounds are the intersection of the declared bounds and membership boxes of the
        members (see :func:`common_bounds`). They depend on the regions only, so one member set
        has one answer within the call; :meth:`start` validated the regions.

        Parameters
        ----------
        members : tuple[int, ...]
            Zero-based variant indices.

        Returns
        -------
        tuple[FloatArray, FloatArray] | None
            Lower and upper bounds, or ``None`` when the intersection is empty.
        """
        key = _pattern_key(members)
        if key not in self.bounds_by_members:
            self.bounds_by_members[key] = _bound_intersection(
                [self.regions[index] for index in key]
            )
        return self.bounds_by_members[key]

    def _check_stop(self, *, before_search: bool) -> None:
        """Raise GroupingLimitReachedError on cancellation or an exhausted evaluation budget.

        Parameters
        ----------
        before_search : bool
            Whether a new common-design search follows. Only a search uses the budget.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        GroupingLimitReachedError
            With reason ``"cancelled"`` or ``"evaluation-budget"``.
        """
        if self.cancellation is not None and self.cancellation():
            raise GroupingLimitReachedError("cancelled")
        if (
            before_search
            and self.evaluation_budget is not None
            and self.common_design_evaluations >= self.evaluation_budget
        ):
            raise GroupingLimitReachedError("evaluation-budget")

    def evaluate(self, members: tuple[int, ...]) -> CommonDesignResult:
        """Return a verified common-design result for one variant subset.

        A feasible result always carries the common bounds of its members. A stored conclusive
        answer is returned without a new search. A subset that contains a certified-infeasible
        subset is also certified infeasible, because a design shared by every member would also
        be shared by the smaller subset. A search miss is not stored in the memo, so a later
        query searches again, with the stored linear-program test of the miss. With
        ``reuse_search_misses``, a later query returns the stored miss instead and counts as a
        cache hit. Each actual search that ends as a miss adds one to
        ``SearchDiagnostics.search_misses``, also when an inner cancellation then stops the
        workflow.

        Parameters
        ----------
        members : tuple[int, ...]
            Zero-based variant indices of the subset.

        Returns
        -------
        CommonDesignResult
            Verified feasible witness, certified infeasibility, or search miss.

        Raises
        ------
        GroupingLimitReachedError
            The evaluation budget or cancellation stops the query before work starts, or the
            search itself reports ``"cancelled"`` under ``stop_on_inner_cancellation``.
        ValueError
            A claimed witness fails the bound, membership, constraint, or score check.
        """
        self._check_stop(before_search=False)
        self.pattern_checks += 1
        memo = self.memo
        stored = memo.get_common_design(members)
        if stored is not None:
            return stored
        if memo.is_failed_superset(members):
            result = CommonDesignResult(
                False,
                None,
                np.inf,
                0,
                outcome=SearchOutcome.CERTIFIED_INFEASIBLE,
                reason="certified-infeasible-subset",
                certificate="contains-certified-infeasible-subset",
            )
            memo.store_common_design(members, result)
            return result
        key = _pattern_key(members)
        if key in self.stored_misses:
            memo.diagnostics.cache_hits += 1
            return self.stored_misses[key]
        self._check_stop(before_search=True)
        self.common_design_evaluations += 1
        selected = [self.regions[index] for index in members]
        if self.finder is None:
            result = _find_common_design(
                selected,
                self._member_options(members),
                linear_program=self.linear_programs.get(key),
            )
        else:
            result = self.finder(selected)
        memo.diagnostics.common_design_evaluations += 1
        memo.diagnostics.design_point_evaluations += result.evaluations
        memo.diagnostics.pooled_rows += result.pooled_rows
        memo.diagnostics.pooled_member_rows += result.pooled_member_rows
        # The finder's own outcome decides: a claimed witness is verified below, and a
        # witness that fails the check raises instead of becoming a miss.
        if result.search_miss:
            memo.diagnostics.search_misses += 1
        if self.stop_on_inner_cancellation and result.reason == "cancelled":
            raise GroupingLimitReachedError("cancelled")
        if result.feasible:
            result = self._verified_witness(selected, members, result)
        if result.search_miss and result.reason != "cancelled":
            if self.finder is None and result.linear_program is not None:
                self.linear_programs[key] = result.linear_program
            if self.reuse_search_misses:
                self.stored_misses[key] = result
        memo.store_common_design(members, result)
        if (
            self.options is not None
            and self.options.store_certificate_core
            and result.reason == "linear-program-certificate"
        ):
            self._store_certificate_core(members, result)
        return result

    def _store_certificate_core(self, members: tuple[int, ...], result: CommonDesignResult) -> None:
        """Prove the infeasible core of a linear-program certificate again and store it.

        The core holds the regions that carry the certificate (see
        :class:`~designoptpy.sso.family.polyhedral.PolyhedralIntersection`). The first
        certificate does not transfer, because the common box of the core is larger. A new test
        with the core's own common bounds and the same caller rows decides. Only a checked
        certificate is stored; it then prunes every superset of the core.

        Parameters
        ----------
        members : tuple[int, ...]
            Members of the certified subset, in the order of its search.
        result : CommonDesignResult
            Certified-infeasible result whose ``linear_program`` holds the candidate core.

        Returns
        -------
        None
            No return value; the memo gains the core when its test certifies it.
        """
        test = result.linear_program
        if test is None or not test.core or len(test.core) >= len(members):
            return
        # The test ran on the regions in member order, so its positions index ``members``.
        core = tuple(sorted(members[position] for position in test.core))
        if core in self.memo.common_designs:
            return
        regions = [self.regions[index] for index in core]
        bounds = _bound_intersection(regions)
        if bounds is None:
            return
        assert self.options is not None
        inequalities, equalities = _linear_program_rows(self.options)
        check = polyhedral_intersection(
            regions,
            bounds[0],
            bounds[1],
            physical_inequalities=inequalities,
            physical_equalities=equalities,
            feasibility_tolerance=self.options.feasibility_tolerance,
        )
        if check.decision != "empty":
            return
        self.memo.store_common_design(
            core,
            CommonDesignResult(
                False,
                None,
                np.inf,
                0,
                bounds[0],
                bounds[1],
                outcome=SearchOutcome.CERTIFIED_INFEASIBLE,
                reason="linear-program-certificate",
                certificate=check,
                linear_program=check,
            ),
        )

    def _member_options(self, members: tuple[int, ...]) -> CommonDesignOptions | None:
        """Return the search options of one subset: its members' variant-score weights.

        Parameters
        ----------
        members : tuple[int, ...]
            Zero-based variant indices of the subset, in the order of its regions.

        Returns
        -------
        CommonDesignOptions | None
            The options of this search, with ``variant_score_policy`` reduced to the weights of
            ``members`` (see :func:`_member_policy`). Options without a policy or with a scalar
            weight are returned unchanged; ``None`` for a caller-supplied finder.
        """
        options = self.options
        if options is None:
            return None
        policy = _member_policy(options.variant_score_policy, members)
        if policy is options.variant_score_policy:
            return options
        return replace(options, variant_score_policy=policy)

    def _verified_witness(
        self, selected: list[RegionQuery], members: tuple[int, ...], result: CommonDesignResult
    ) -> CommonDesignResult:
        """Check a claimed witness and attach its recomputed score and common bounds.

        The witness must meet five conditions. It is finite. It lies in the exact common bounds
        and in every region. It passes the linear rows of the options, with the rule of the
        score-search verification. It has a membership-signed score of at most zero. It
        satisfies the configured physical inequalities within the feasibility tolerance. The
        checks run in the order of the search: bounds, membership, linear rows, physical
        inequalities, then the score. A caller-supplied
        finder is checked with the default cumulative score and no constraints. The built-in
        search is checked with its own score: the ``variant_score_policy`` of the options with
        the weights of the members, or the ``score_function``.

        One classification of the witness gives both the membership test and the region scores
        of the default cumulative score. The built-in search computed the common bounds of the
        result itself, so they are reused. The bounds of a caller-supplied finder are not
        evidence, so they are computed again.

        Parameters
        ----------
        selected : list[RegionQuery]
            Regions of the subset members.
        members : tuple[int, ...]
            Zero-based variant indices of the subset, in the order of ``selected``.
        result : CommonDesignResult
            Claimed feasible result.

        Returns
        -------
        CommonDesignResult
            ``result`` with the recomputed score and the common bounds.

        Raises
        ------
        ValueError
            If the witness fails a check.
        """
        bounds = (
            (result.lower_bounds, result.upper_bounds)
            if self.finder is None
            and result.lower_bounds is not None
            and result.upper_bounds is not None
            else common_bounds(selected)
        )
        settings = self.options
        design = result.design
        if (
            bounds is None
            or design is None
            or design.shape != bounds[0].shape
            or not np.all(np.isfinite(design))
            or np.any(design < bounds[0])
            or np.any(design > bounds[1])
        ):
            raise ValueError("common_design finder returned an invalid feasible witness")
        inside, region_scores = _memberships_and_scores(selected, design[None, :])
        if not inside[0]:
            raise ValueError("common_design finder returned an invalid feasible witness")
        if (
            settings is not None
            and _linear_check(
                design,
                settings.linear_inequalities,
                settings.linear_equalities,
                settings.feasibility_tolerance,
            )[0]
            is not None
        ):
            raise ValueError("common_design finder witness violates the linear rows")
        if settings is not None and settings.constraint_function is not None:
            residual = _inequality_values(
                settings.constraint_function(design, **dict(settings.constraint_options or {})),
                "constraint_function",
            )
            if np.any(residual > settings.feasibility_tolerance):
                raise ValueError("common_design finder witness violates constraint_function")
        score = settings.score_function if settings is not None else None
        if score is None:
            use_variant_score = True if settings is None else settings.use_variant_score
            policy = (
                None if settings is None else _member_policy(settings.variant_score_policy, members)
            )
            actual_score = float(
                _membership_signed(
                    _aggregate_region_scores(region_scores, use_variant_score, policy), inside
                )[0]
            )
        else:
            values = as_float_array(score(design[None, :]), name="score_function").reshape(-1)
            if values.size != 1 or np.isnan(values[0]):
                raise ValueError("score_function must return one score per design without NaN")
            # Membership is verified above, so the custom score keeps its own sign.
            actual_score = float(values[0])
        if actual_score > 0:
            raise ValueError("common_design finder returned an invalid feasible score")
        return replace(result, score=actual_score, lower_bounds=bounds[0], upper_bounds=bounds[1])


def _witness_bounds(result: CommonDesignResult) -> tuple[FloatArray, FloatArray]:
    """Return the common bounds that every verified feasible query result carries.

    Parameters
    ----------
    result : CommonDesignResult
        Verified feasible result.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Lower and upper bounds of the intersection of the declared bounds and membership boxes.

    Raises
    ------
    ValueError
        If the result carries no bounds.
    """
    if result.lower_bounds is None or result.upper_bounds is None:
        raise ValueError("feasible common design has no common bounding box")
    return result.lower_bounds, result.upper_bounds
