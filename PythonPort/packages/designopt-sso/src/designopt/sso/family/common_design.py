"""Find one design shared by several component regions, and reuse such answers across subsets.

A product family can use one component design for several variants only if that design lies in
every variant's region. Such a design is a witness of the shared feasibility.
:func:`find_common_design` searches for a witness in three steps:

1. Intersect the region membership boxes. An empty box proves that no witness exists.
2. Score known designs and retained inside samples. Keep the best one as the incumbent.
3. Optionally minimize a cumulative region score inside the box, by default with SciPy
   differential evolution, and keep the better verified design.

A membership box is a box outside which a region's ``classify`` accepts no design. Every witness
lies in every membership box, so their intersection is the only box that can prove infeasibility.
The declared domain ``bounds`` and the proposal box ``sampling_box`` cannot give that proof: a
region can accept designs outside them.

A design is accepted only after its score is at most zero, every region accepts it, and the
user constraints hold. The score guides the search; region membership decides. A finite search
that finds no witness is a search miss: it proves nothing about the intersection.

Grouping and optimization workflows query many variant subsets. ``_SubsetSearch`` answers those
queries with :func:`find_common_design` or a caller-supplied finder, verifies every claimed
witness, and reuses conclusive answers through a :class:`SearchCache`.

Every family workflow accepts regions that implement
:class:`~designopt.sso.regions.base.RegionQuery`: ``bounds``, ``membership_box``, and
``classify``. Built-in regions implement it, and a small adapter can too.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import differential_evolution

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designopt.core.evaluation import deficit_to_label_score, finite_solver_residuals
from designopt.core.geometry import Box
from designopt.sso._sample_contracts import _binary_labels
from designopt.sso.family.search_adapters import (
    _constraint_values,
    _finite_solver_constraint,
    _finite_solver_objective,
)
from designopt.sso.family.search_state import (
    CommonDesignResult,
    SearchCache,
    SearchOutcome,
    SubproblemResult,
    _configuration_key,
)
from designopt.sso.regions import RegionClassification, RegionQuery

type ScoreFunction = Callable[[FloatArray], FloatArray]


# ---------- regions


def _validate_regions(regions: Sequence[RegionQuery]) -> int:
    """Require the :class:`RegionQuery` members and one shared dimension; return the dimension.

    Each region needs a :class:`~designopt.core.geometry.Box` ``bounds``, a ``membership_box``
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
    """Return the intersection of the region membership boxes, or ``None`` when it is empty.

    Take the largest lower and the smallest upper bound of each coordinate over the membership
    boxes. A region whose ``membership_box`` is ``None`` constrains no coordinate. Every common
    design lies in every membership box, so an empty intersection proves that the regions share
    no design. For nonconvex regions, a nonempty intersection does not prove that one exists.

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
        No regions are supplied, the dimensions differ, or no region has a membership box. The
        intersection is then unbounded, so it gives no finite search box.

    Notes
    -----
    The declared domain ``bounds`` cannot replace the membership box. An analytical region with
    ``consider_sampling_box=False`` accepts every design with a nonpositive score, also outside
    its bounds. Two such regions with disjoint bounds can share a design, so a bounds intersection
    would give a false infeasibility proof.
    """
    _validate_regions(regions)
    return _membership_intersection(regions)


def _membership_intersection(
    regions: Sequence[RegionQuery],
) -> tuple[FloatArray, FloatArray] | None:
    """Intersect the membership boxes of validated regions; see :func:`common_bounds`.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        Validated regions with one shared dimension.

    Returns
    -------
    tuple[FloatArray, FloatArray] | None
        Lower and upper bounds of the intersection, or ``None`` when it is empty.

    Raises
    ------
    ValueError
        If no region has a membership box.
    """
    boxes = [box for region in regions if (box := region.membership_box) is not None]
    if not boxes:
        raise ValueError(
            "no region has a membership_box, so the shared region has no finite bounding box"
        )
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
        The arrays are misaligned or a score is NaN.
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
    score = np.where(~inside & (score <= 0.0), np.inf, score)
    return inside & ~np.isposinf(score), score


def _memberships_and_scores(
    regions: Sequence[RegionQuery], designs: FloatArray
) -> tuple[NDArray[np.bool_], FloatArray]:
    """Classify every design row once per region.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        Regions that classify the rows.
    designs : FloatArray, shape (n_designs, n_variables)
        Finite design rows.

    Returns
    -------
    tuple[NDArray[np.bool_], FloatArray]
        Whether each row lies in every region, and the region-score matrix with one column per
        region. One classification gives both, so a search does not classify a row twice.
    """
    classifications = [_region_classification(region, designs) for region in regions]
    inside = np.all(np.column_stack([entry[0] for entry in classifications]), axis=1)
    return inside, np.column_stack([entry[1] for entry in classifications])


def _aggregate_region_scores(scores: FloatArray, use_variant_score: bool) -> FloatArray:
    """Return one cumulative score per row from a region-score matrix.

    See :func:`component_cumulative_score` for the two aggregation rules.

    Parameters
    ----------
    scores : FloatArray, shape (n_designs, n_regions)
        Region scores without NaN; positive infinity marks a rejected row.
    use_variant_score : bool
        True aggregates with :func:`designopt.core.deficit_to_label_score`; False takes the
        largest region score.

    Returns
    -------
    FloatArray, shape (n_designs,)
        Cumulative score; a value at or below zero means every region accepts the row.
    """
    if use_variant_score:
        return deficit_to_label_score(scores)[1]
    return np.max(scores, axis=1)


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


def component_cumulative_score(
    designs: object,
    regions: Sequence[RegionQuery],
    *,
    use_variant_score: bool = True,
) -> FloatArray:
    """Aggregate the region scores of each design row into one ranking score.

    With ``use_variant_score=False``, return the worst (largest) region score. With
    ``use_variant_score=True``, treat region scores as deficits and apply the toolbox's good/bad
    score transform: positive deficits contribute their Euclidean norm; satisfied finite deficits
    give the negative geometric mean of their margins. Negative infinity is inactive, and an
    all-inactive row receives ``-1``. Positive infinity rejects the row. These scores rank designs;
    region membership is checked separately.

    Parameters
    ----------
    designs : object
        Design values with one candidate design per row.
    regions : Sequence[RegionQuery]
        Regions with one shared coordinate dimension.
    use_variant_score : bool
        Whether to apply the variant-score transform; default True.

    Returns
    -------
    FloatArray
        One cumulative score per design row.

    Raises
    ------
    TypeError
        A region lacks a :class:`RegionQuery` member.
    ValueError
        Designs or region data are invalid, or no regions are supplied.
    """
    matrix = np.asarray(designs, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or np.any(~np.isfinite(matrix)):
        raise ValueError("designs must be a finite sample-major matrix")
    _validate_regions(regions)
    _, scores = _memberships_and_scores(regions, matrix)
    return _aggregate_region_scores(scores, use_variant_score)


# ---------- common-design search


@dataclass(frozen=True, slots=True, eq=False)
class ConstraintPenaltyPolicy(ImmutableArrayRecord):
    """Quadratic exterior-penalty weight and positive constraint divisors.

    Divide each constraint residual by its divisor, square the positive parts, sum them, and
    multiply by ``weight``. Satisfied residuals contribute zero. The default differential-evolution
    search adds this penalty to its score, because that solver has no constraint argument.

    Parameters
    ----------
    weight : float, default=1e6
        Multiplier of squared positive normalized residuals.
    normalization : float or array-like, default=1
        Positive finite scalar or one divisor per constraint residual.

    Raises
    ------
    ValueError
        A weight or divisor is nonpositive, NaN, infinite, or complex.
    """

    weight: float = 1e6
    normalization: object = 1.0

    def __post_init__(self) -> None:
        """Validate the numerical controls and store a read-only copy of the divisors."""
        weight = as_float_array(self.weight, name="penalty weight")
        if isinstance(self.weight, bool) or weight.ndim or not np.isfinite(weight) or weight <= 0:
            raise ValueError("penalty weight must be finite and positive")
        scale = as_float_array(self.normalization, name="constraint normalization")
        if scale.ndim > 1 or not scale.size or np.any(~np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError("constraint normalization must contain finite positive divisors")
        object.__setattr__(self, "normalization", scale)
        object.__setattr__(self, "weight", float(weight))
        ImmutableArrayRecord.__post_init__(self)

    def penalty(self, residual: FloatArray) -> float:
        """Return the weighted sum of squared positive normalized residuals.

        Parameters
        ----------
        residual : FloatArray, shape (n_residuals,)
            Finite constraint residuals; a residual at or below zero is satisfied.

        Returns
        -------
        float
            Nonnegative penalty ``weight * sum(max(residual / normalization, 0) ** 2)``. It is
            zero when every residual is satisfied.

        Raises
        ------
        ValueError
            The divisor vector does not match the number of residuals.
        """
        scale = np.asarray(self.normalization)
        if scale.ndim and scale.size not in (1, residual.size):
            raise ValueError("constraint normalization width must match constraint channels")
        return self.weight * float(np.sum(np.maximum(residual / scale, 0.0) ** 2))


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
            Search result. The workflow checks a claimed witness again (bounds, region
            membership, and the default cumulative score) and raises ``ValueError`` when it
            fails. The workflow does not check a ``CERTIFIED_INFEASIBLE`` outcome: it trusts it
            and prunes every group that contains these members. A ``SEARCH_MISS`` prunes
            nothing.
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
        Function returning one score per design row. Positive infinity rejects a row; negative
        infinity is an inactive score; NaN is an error. ``None`` uses
        :func:`component_cumulative_score`.
    check_existing_samples : bool, default=True
        Whether retained inside samples of the regions join the known designs.
    stop_when_existing_feasible : bool, default=False
        Whether a feasible known design ends the search.
    check_score_optimization : bool, default=True
        Whether continuous score optimization runs after the known designs.
    score_optimizer : Callable[..., SubproblemResult] | None
        Bounded optimizer with the :class:`BoundedOptimizer` signature. ``None`` uses SciPy
        differential evolution with the exterior penalty ``constraint_penalty``.
    score_optimizer_options : Mapping[str, object] | None
        Keyword arguments of the score optimizer. For differential evolution, supplied ``maxiter``,
        ``polish``, ``seed``, and ``x0`` replace the defaults ``maximum_iterations``, ``True``, a
        seed drawn from ``rng``, and the start design (the incumbent or the box midpoint). A
        supplied optimizer receives the mapping unchanged.
    use_variant_score : bool, default=True
        Whether the default score applies the variant-score transform.
    constraint_function : Callable[..., object] | None
        Inequality array, or ``(inequality, equality)`` tuple, for one design. Inequalities must be
        at most zero; absolute equality residuals at most ``1e-8``.
    constraint_options : Mapping[str, object] | None
        Keyword arguments of ``constraint_function``.
    rng : numpy.random.Generator | int | None
        Generator that seeds differential evolution. ``None`` creates an unseeded generator.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    maximum_iterations : int, default=100
        Differential-evolution generation limit unless ``score_optimizer_options`` sets
        ``maxiter``. :attr:`CommonDesignResult.budget` reports the limit in effect.
    constraint_penalty : ConstraintPenaltyPolicy
        Exterior-penalty weight and divisors of the default optimizer.
    maximum_evaluations : int | None
        Total score-row cap across known designs, optimization, and the final check. Region
        classification and work inside configured functions are not counted. ``None`` removes it.
    cancellation : callable | None
        Predicate checked before every score row. A stopped search keeps its best verified witness
        or returns a search miss.

    Raises
    ------
    TypeError
        constraint_penalty or cancellation has the wrong type.
    ValueError
        maximum_iterations or maximum_evaluations violates its input rule.
    """

    known_designs: FloatArray | None = None
    score_function: ScoreFunction | None = None
    check_existing_samples: bool = True
    stop_when_existing_feasible: bool = False
    check_score_optimization: bool = True
    score_optimizer: Callable[..., SubproblemResult] | None = None
    score_optimizer_options: Mapping[str, object] | None = None
    use_variant_score: bool = True
    constraint_function: Callable[..., object] | None = None
    constraint_options: Mapping[str, object] | None = None
    rng: np.random.Generator | int | None = None
    maximum_iterations: int = 100
    constraint_penalty: ConstraintPenaltyPolicy = field(default_factory=ConstraintPenaltyPolicy)
    maximum_evaluations: int | None = None
    cancellation: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        """Validate the search controls and store read-only copies of option data."""
        if not isinstance(self.constraint_penalty, ConstraintPenaltyPolicy):
            raise TypeError("constraint_penalty must be ConstraintPenaltyPolicy")
        if (
            isinstance(self.maximum_iterations, bool)
            or not isinstance(self.maximum_iterations, int)
            or self.maximum_iterations <= 0
        ):
            raise ValueError("maximum_iterations must be a positive integer")
        if self.maximum_evaluations is not None and (
            isinstance(self.maximum_evaluations, bool)
            or not isinstance(self.maximum_evaluations, int)
            or self.maximum_evaluations < 0
        ):
            raise ValueError("maximum_evaluations must be a nonnegative integer or None")
        if self.cancellation is not None and not callable(self.cancellation):
            raise TypeError("cancellation must be callable or None")
        ImmutableArrayRecord.__post_init__(self)


class _CommonDesignLimitError(RuntimeError):
    """Signal an exhausted score-row cap or a cancellation request inside the search."""


def _generation_cap(settings: CommonDesignOptions) -> int | None:
    """Return the generation limit of the default differential-evolution search, if it runs.

    The limit is ``score_optimizer_options['maxiter']`` when supplied, else
    ``maximum_iterations``. ``None`` means that no such limit applies: score optimization is
    disabled, or a supplied optimizer owns its own budget.

    Parameters
    ----------
    settings : CommonDesignOptions
        Search settings.

    Returns
    -------
    int | None
        Nonnegative generation limit, or ``None``.

    Raises
    ------
    ValueError
        A supplied ``maxiter`` is not a nonnegative integer.
    """
    if not settings.check_score_optimization or settings.score_optimizer is not None:
        return None
    maxiter = (settings.score_optimizer_options or {}).get("maxiter", settings.maximum_iterations)
    if isinstance(maxiter, bool) or not isinstance(maxiter, (int, np.integer)) or maxiter < 0:
        raise ValueError("score_optimizer_options['maxiter'] must be a nonnegative integer")
    return int(maxiter)


def find_common_design(
    regions: Sequence[RegionQuery],
    options: CommonDesignOptions | None = None,
) -> CommonDesignResult:
    """Find a design that lies in every region, or report why none was established.

    Steps:

    1. Intersect the region membership boxes. An empty intersection returns
       ``CERTIFIED_INFEASIBLE`` with reason ``"disjoint-membership-boxes"``.
    2. Pool ``known_designs`` and, optionally, the retained inside samples. Score every row and keep
       the best verified feasible row, or else the lowest score, as the incumbent. A feasible
       incumbent can end the search (``"existing-design"``).
    3. Unless disabled, minimize the score inside the box, starting from the incumbent or the box
       midpoint. The default solver is SciPy differential evolution with a quadratic exterior
       constraint penalty. A supplied solver receives finite placeholders and the raw constraint.
    4. Score the solver's design once more. Keep the incumbent if the new design is not a better
       verified witness.

    A design is feasible when its score is at most zero, every region accepts it, and every
    constraint residual is at most zero. A score-row cap or cancellation returns the best verified
    witness so far, or a search miss.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        Regions with one shared coordinate dimension. At least one region needs a membership box.
    options : CommonDesignOptions | None
        Search settings; ``None`` uses the defaults.

    Returns
    -------
    CommonDesignResult
        Witness or diagnostic proposal, score, bounds, outcome, and stopping reason.
        ``evaluations`` counts score rows. ``budget`` reports the generation limit of the default
        differential-evolution search, or ``None`` when that search does not run.
        Reasons: ``"no-regions"``, ``"disjoint-membership-boxes"``, ``"existing-design"``,
        ``"score-search-disabled"``, ``"optimized-design"``, ``"search-budget-exhausted"``,
        ``"maximum-evaluations"``, and ``"cancelled"``.

    Raises
    ------
    TypeError
        A region lacks a :class:`RegionQuery` member, or options has the wrong type.
    ValueError
        Region data, known designs, scores, constraints, or solver proposals are invalid, or no
        region has a membership box.

    Notes
    -----
    Differential evolution evolves a population of designs; each trial adds a scaled difference of
    two members to a third. It needs no gradients but proves no global optimum. The start design
    ``x0`` replaces one member of the initial population, so the search starts from the
    incumbent. The incumbent rule keeps a verified witness when a later proposal fails, so an
    unsuccessful refinement cannot replace verified feasibility with an unverified claim.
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
    # Validate the regions once; the score rows below use them without further checks.
    dimension = _validate_regions(regions)
    generation_cap = _generation_cap(settings)
    bounds = _membership_intersection(regions)
    if bounds is None:
        return CommonDesignResult(
            False,
            None,
            np.inf,
            0,
            outcome=SearchOutcome.CERTIFIED_INFEASIBLE,
            reason="disjoint-membership-boxes",
            budget=generation_cap,
            certificate="empty-membership-box-intersection",
        )
    lower, upper = bounds
    score_function = settings.score_function
    constraint_function = settings.constraint_function
    cancellation = settings.cancellation
    maximum_evaluations = settings.maximum_evaluations
    evaluations = 0
    best_design: FloatArray | None = None
    best_score = np.inf
    # Verified feasibility of best_design: score, membership, and user constraints.
    # It is computed once when the row is scored, so the incumbent is not classified again.
    best_feasible = False
    constraint_kwargs = dict(settings.constraint_options or {})

    def constraint(design: FloatArray) -> FloatArray:
        """Return the strict constraint residuals of one design (empty without constraints)."""
        if constraint_function is None:
            return np.empty(0, dtype=np.float64)
        return _constraint_values(constraint_function(design, **constraint_kwargs))

    def score_row(design: FloatArray) -> tuple[float, bool]:
        """Score one row within the row budget, verify it, and update the incumbent.

        The default score classifies the row once per region; that one classification also
        gives the membership labels. A custom score classifies only rows that it does not
        reject. A row is feasible when its score is at most zero, it lies in the membership-box
        intersection and in every region, and the user constraints hold. A verified feasible
        design replaces an infeasible incumbent. Among equally feasible designs, the lower score
        wins.

        Parameters
        ----------
        design : FloatArray, shape (n_variables,)
            One candidate design.

        Returns
        -------
        tuple[float, bool]
            Raw score and verified feasibility of the row. The score can be ``+inf`` (a
            rejected row) or ``-inf`` (an inactive score); it is never NaN.

        Raises
        ------
        _CommonDesignLimitError
            If cancellation is requested or the row budget ``maximum_evaluations`` is used up
            before this row. The search catches it and returns its incumbent.
        ValueError
            If the score function does not return exactly one score, or returns NaN.
        """
        nonlocal evaluations, best_design, best_score, best_feasible
        if cancellation is not None and cancellation():
            raise _CommonDesignLimitError("cancelled")
        if maximum_evaluations is not None and evaluations >= maximum_evaluations:
            raise _CommonDesignLimitError("maximum-evaluations")
        evaluations += 1
        matrix = np.atleast_2d(np.asarray(design, dtype=np.float64))
        inside: NDArray[np.bool_] | None = None
        if score_function is None:
            inside, region_scores = _memberships_and_scores(regions, matrix)
            values = _aggregate_region_scores(region_scores, settings.use_variant_score)
        else:
            values = as_float_array(score_function(matrix), name="score_function")
        flattened = values.reshape(-1)
        if flattened.size != 1 or np.any(np.isnan(flattened)):
            raise ValueError("score_function must return one score per design without NaN")
        score = float(flattened[0])
        feasible = False
        if score <= 0 and np.all(matrix >= lower) and np.all(matrix <= upper):
            if inside is None:
                inside = _memberships_and_scores(regions, matrix)[0]
            feasible = bool(inside[0] and np.all(constraint(design) <= 0))
        if (
            best_design is None
            or (feasible and not best_feasible)
            or (feasible == best_feasible and score < best_score)
        ):
            best_design, best_score, best_feasible = np.asarray(design).copy(), score, feasible
        return score, feasible

    def objective(design: FloatArray) -> float:
        """Return the raw score of one solver design; :func:`score_row` keeps the incumbent."""
        return score_row(design)[0]

    def stopped_result(reason: str) -> CommonDesignResult:
        """Return the incumbent after a stop: FEASIBLE if it was verified, else SEARCH_MISS."""
        return CommonDesignResult(
            best_feasible,
            best_design,
            best_score,
            evaluations,
            lower,
            upper,
            outcome=SearchOutcome.FEASIBLE if best_feasible else SearchOutcome.SEARCH_MISS,
            reason=reason,
            budget=generation_cap,
        )

    # Step 2: known designs and retained inside samples. Scoring each row updates the incumbent:
    # the first lowest-score feasible row, or the first lowest-score row when none is feasible.
    candidate_parts: list[FloatArray] = []
    if settings.known_designs is not None:
        candidate_parts.append(
            _candidate_matrix(settings.known_designs, dimension, "known_designs")
        )
    if settings.check_existing_samples:
        candidate_parts.extend(
            samples
            for region in regions
            if (samples := _region_existing_samples(region, dimension)).shape[0]
        )
    if candidate_parts:
        try:
            for point in np.vstack(candidate_parts):
                score_row(point)
        except _CommonDesignLimitError as limit:
            return stopped_result(str(limit))
        if best_feasible and settings.stop_when_existing_feasible:
            return CommonDesignResult(
                True,
                best_design,
                best_score,
                evaluations,
                lower,
                upper,
                outcome=SearchOutcome.FEASIBLE,
                reason="existing-design",
                budget=generation_cap,
            )

    if not settings.check_score_optimization:
        return CommonDesignResult(
            best_feasible,
            best_design,
            best_score,
            evaluations,
            lower,
            upper,
            outcome=(SearchOutcome.FEASIBLE if best_feasible else SearchOutcome.SEARCH_MISS),
            reason="existing-design" if best_feasible else "score-search-disabled",
            budget=generation_cap,
        )

    # Step 3: continuous score minimization inside the intersection box.
    initial_design = (
        (lower + upper) / 2 if best_design is None else np.clip(best_design, lower, upper)
    )
    solver_objective = _finite_solver_objective(objective, allow_inactive_score=True)

    if settings.score_optimizer is None:
        generator = np.random.default_rng(settings.rng)
        optimizer_kwargs = dict(settings.score_optimizer_options or {})
        optimizer_kwargs.setdefault("maxiter", generation_cap)
        optimizer_kwargs.setdefault("polish", True)
        optimizer_kwargs.setdefault("seed", int(generator.integers(0, np.iinfo(np.uint32).max)))
        optimizer_kwargs.setdefault("x0", initial_design)

        def penalized_objective(design: FloatArray) -> float:
            """Return the finite score plus the exterior penalty of violated constraints.

            Differential evolution accepts no constraint argument, so constraint violations
            enter its objective as an exterior penalty: zero inside the feasible set and
            growing quadratically outside it.

            Parameters
            ----------
            design : FloatArray
                Candidate design supplied by differential evolution.

            Returns
            -------
            float
                Finite score placeholder plus ``constraint_penalty.penalty`` of the finite
                constraint residuals.
            """
            value = solver_objective(design)
            violations = constraint(design)
            if violations.size:
                finite = finite_solver_residuals(violations[None, :])[0]
                value += settings.constraint_penalty.penalty(finite)
            return value

        try:
            solution = differential_evolution(
                penalized_objective,
                list(zip(lower, upper, strict=True)),
                **optimizer_kwargs,
            )
        except _CommonDesignLimitError as limit:
            return stopped_result(str(limit))
        optimized_design = np.asarray(solution.x, dtype=np.float64)
    else:
        try:
            optimization = settings.score_optimizer(
                solver_objective,
                initial_design,
                lower,
                upper,
                _finite_solver_constraint(constraint) if constraint_function is not None else None,
                **dict(settings.score_optimizer_options or {}),
            )
        except _CommonDesignLimitError as limit:
            return stopped_result(str(limit))
        if optimization.design is None:
            optimized_design = initial_design.copy()
        else:
            optimized_design = optimization.design.copy()

    # Step 4: verify the solver's design and keep the better verified witness.
    # Keep the incumbent from before the final scoring, which can replace best_design.
    incumbent_design, incumbent_score, incumbent_feasible = best_design, best_score, best_feasible
    candidate_valid = bool(
        optimized_design.shape == lower.shape
        and np.all(np.isfinite(optimized_design))
        and np.all(optimized_design >= lower)
        and np.all(optimized_design <= upper)
    )
    if not candidate_valid:
        if incumbent_feasible and incumbent_design is not None:
            optimized_design = incumbent_design.copy()
        else:
            raise ValueError("score_optimizer must return a finite design within bounds")
    try:
        optimized_score, optimized_feasible = score_row(optimized_design)
    except _CommonDesignLimitError as limit:
        return stopped_result(str(limit))
    if (
        incumbent_feasible
        and incumbent_design is not None
        and (incumbent_score <= optimized_score or not optimized_feasible)
    ):
        optimized_design, optimized_score, optimized_feasible = (
            incumbent_design,
            incumbent_score,
            True,
        )
    return CommonDesignResult(
        optimized_feasible,
        optimized_design,
        optimized_score,
        evaluations,
        lower,
        upper,
        outcome=(SearchOutcome.FEASIBLE if optimized_feasible else SearchOutcome.SEARCH_MISS),
        reason="optimized-design" if optimized_feasible else "search-budget-exhausted",
        budget=generation_cap,
    )


# ---------- subset queries


class GroupingLimitReachedError(RuntimeError):
    """Cooperative cancellation or an exact subset-query cap stopped a family search."""


@dataclass(slots=True)
class _SubsetSearch:
    """Answer common-design queries for subsets of one fixed region collection.

    A query names variant indices. The search reuses a conclusive cached answer, rejects a subset
    that contains a cached infeasible subset, or runs the configured search. It then verifies a
    claimed witness independently before caching it. Optional caps count subset queries
    (including cache hits) and actual searches separately; cancellation is checked before each.

    Attributes
    ----------
    regions : tuple[RegionQuery, ...]
        One region per product variant.
    cache : SearchCache
        Store of conclusive answers and operation diagnostics.
    policy : CommonDesignOptions | CommonDesignFinder | None
        Configuration that identifies the search in cache keys; ``None`` for the default search.
    options : CommonDesignOptions | None
        Settings of :func:`find_common_design` and of witness verification, or ``None`` for a
        caller-supplied finder.
    finder : CommonDesignFinder | None
        Caller-supplied finder, or ``None`` for :func:`find_common_design`.
    maximum_pattern_checks, maximum_common_design_evaluations : int | None
        Optional caps on subset queries and on actual searches in this execution.
    cancellation : callable | None
        Optional predicate checked before every query and search.
    pattern_checks, common_design_evaluations : int
        Subset queries and actual searches in this execution.
    """

    regions: tuple[RegionQuery, ...]
    cache: SearchCache
    policy: CommonDesignOptions | CommonDesignFinder | None
    options: CommonDesignOptions | None
    finder: CommonDesignFinder | None
    maximum_pattern_checks: int | None = None
    maximum_common_design_evaluations: int | None = None
    cancellation: Callable[[], bool] | None = None
    pattern_checks: int = 0
    common_design_evaluations: int = 0

    @classmethod
    def start(
        cls,
        regions: Sequence[RegionQuery],
        common_design: CommonDesignOptions | CommonDesignFinder | None,
        cache: SearchCache | None,
        rng: np.random.Generator | int | None,
    ) -> _SubsetSearch:
        """Resolve the single common-design argument of a family workflow.

        ``None`` selects :func:`find_common_design` with default options seeded by ``rng``.
        A :class:`CommonDesignOptions` selects :func:`find_common_design` with those options and
        their own ``rng``. A function is a caller-supplied finder. Without ``cache``, use a new one.
        An empty region collection is accepted; the workflows then return an empty answer.

        Parameters
        ----------
        regions : Sequence[RegionQuery]
            Candidate regions, one per product variant.
        common_design : CommonDesignOptions | CommonDesignFinder | None
            Search settings, a caller finder, or ``None`` for the defaults.
        cache : SearchCache | None
            Cache to reuse, or ``None`` for a new cache.
        rng : numpy.random.Generator | int | None
            Seed source of the default options; ignored for the other two forms.

        Returns
        -------
        _SubsetSearch
            Search state with zero counters.

        Raises
        ------
        TypeError
            If ``common_design`` has none of the three forms, or a region is invalid.
        ValueError
            If the region dimensions differ.
        """
        if common_design is None:
            generator = np.random.default_rng(rng)
            options: CommonDesignOptions | None = CommonDesignOptions(rng=generator)
            finder = None
        elif isinstance(common_design, CommonDesignOptions):
            options, finder = common_design, None
        elif callable(common_design):
            options, finder = None, common_design
        else:
            raise TypeError("common_design must be CommonDesignOptions, a finder, or None")
        if regions:
            _validate_regions(regions)
        working_cache = cache if cache is not None else SearchCache()
        return cls(tuple(regions), working_cache, common_design, options, finder)

    def problem_key(self, *problem: object) -> tuple[object, ...]:
        """Return a value snapshot of the geometry, the search policy, and extra problem parts.

        Region identity, revision, bounds and membership box, retained definition, cuts, and
        score function enter the snapshot. Options enter by value; a finder or a configured
        function by identity. If state inside a configured function changes, reset the cache
        explicitly.

        Parameters
        ----------
        *problem : object
            Extra problem parts of the calling workflow, such as limits or a cost function.

        Returns
        -------
        tuple[object, ...]
            Hashable key; equal keys mean that cached answers still apply.
        """
        policy = self.policy
        return (
            tuple(
                (
                    id(region),
                    getattr(region, "revision", None),
                    _configuration_key((region.bounds, region.membership_box)),
                    _configuration_key(getattr(region, "definition", None)),
                    _configuration_key(getattr(region, "cuts", None)),
                    _configuration_key(getattr(region, "score_function", None)),
                )
                for region in self.regions
            ),
            _configuration_key(policy) if isinstance(policy, CommonDesignOptions) else id(policy),
            *problem,
        )

    def bind_cache(self, key: tuple[object, ...], owners: tuple[object, ...] = ()) -> None:
        """Bind the cache to ``key``; a different key discards the old answers.

        Parameters
        ----------
        key : tuple[object, ...]
            Problem key from :meth:`problem_key`.
        owners : tuple[object, ...], optional
            Extra objects that the cache keeps alive with the regions and the policy.
        """
        self.cache.bind_problem(key, (self.regions, self.policy, *owners))

    def _check_limits(self, count: int, maximum: int | None, exhausted: str) -> None:
        """Raise GroupingLimitReachedError on cancellation or when ``count`` reached ``maximum``.

        Parameters
        ----------
        count : int
            Nonnegative number of operations already done.
        maximum : int | None
            Limit on operations, or ``None``.
        exhausted : str
            Stop reason used when the limit is reached.

        Raises
        ------
        GroupingLimitReachedError
            With reason ``"cancelled"`` or ``exhausted``.
        """
        if self.cancellation is not None and self.cancellation():
            raise GroupingLimitReachedError("cancelled")
        if maximum is not None and count >= maximum:
            raise GroupingLimitReachedError(exhausted)

    def evaluate(self, members: tuple[int, ...]) -> CommonDesignResult:
        """Return a verified common-design result for one variant subset.

        A feasible result always carries the membership-box intersection of its members.

        A cached certified-infeasible answer is returned without a new search. A subset that
        contains a certified-infeasible subset is also certified infeasible, because a design
        shared by every member would also be shared by the smaller subset.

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
            A cap or cancellation stops the query before work starts.
        ValueError
            A claimed witness fails bounds, membership, constraints, or the score check, or no
            member has a membership box.
        """
        self._check_limits(
            self.pattern_checks, self.maximum_pattern_checks, "pattern-budget-exhausted"
        )
        self.pattern_checks += 1
        cache = self.cache
        cached = cache.get_common_design(members)
        if cached is not None and not cached.feasible:
            return cached
        if cached is None and cache.is_failed_superset(members):
            result = CommonDesignResult(
                False,
                None,
                np.inf,
                0,
                outcome=SearchOutcome.CERTIFIED_INFEASIBLE,
                reason="certified-infeasible-subset",
                certificate="cached-failed-subset",
            )
            cache.store_common_design(members, result)
            return result
        selected = [self.regions[index] for index in members]
        if cached is not None:
            result = cached
        else:
            self._check_limits(
                self.common_design_evaluations,
                self.maximum_common_design_evaluations,
                "common-design-budget-exhausted",
            )
            self.common_design_evaluations += 1
            if self.finder is None:
                result = find_common_design(selected, self.options)
            else:
                result = self.finder(selected)
            cache.diagnostics.common_design_evaluations += 1
            cache.diagnostics.design_point_evaluations += result.evaluations
        if result.feasible:
            result = self._verified_witness(selected, result)
        cache.store_common_design(members, result)
        return result

    def _verified_witness(
        self, selected: list[RegionQuery], result: CommonDesignResult
    ) -> CommonDesignResult:
        """Check a claimed witness and attach its recomputed score and membership-box bounds.

        The witness must be finite, lie in the membership-box intersection and in every region,
        satisfy the configured constraints, and have a score of at most zero. A caller-supplied
        finder is checked with the default cumulative score and no constraints. Re-verification
        also applies to a cached witness, because a caller can supply cache entries.

        Parameters
        ----------
        selected : list[RegionQuery]
            Regions of the subset members.
        result : CommonDesignResult
            Claimed feasible result.

        Returns
        -------
        CommonDesignResult
            ``result`` with the recomputed score and the membership-box bounds.

        Raises
        ------
        ValueError
            If the witness fails a check.
        """
        bounds = common_bounds(selected)
        settings = self.options
        design = result.design
        if (
            bounds is None
            or design is None
            or design.shape != bounds[0].shape
            or not np.all(np.isfinite(design))
            or np.any(design < bounds[0])
            or np.any(design > bounds[1])
            or not all(_region_classification(region, design[None, :])[0][0] for region in selected)
        ):
            raise ValueError("common_design finder returned an invalid feasible witness")
        if settings is not None and settings.constraint_function is not None:
            constraints = _constraint_values(
                settings.constraint_function(design, **dict(settings.constraint_options or {}))
            )
            if np.any(constraints > 0):
                raise ValueError("common_design finder witness violates constraint_function")
        score = settings.score_function if settings is not None else None
        if score is None:
            actual_score = component_cumulative_score(
                design[None, :],
                selected,
                use_variant_score=True if settings is None else settings.use_variant_score,
            )[0]
        else:
            values = np.asarray(score(design[None, :]), dtype=np.float64).reshape(-1)
            if values.size != 1:
                raise ValueError("score_function must return one score per design")
            actual_score = values[0]
        if np.isnan(actual_score) or actual_score > 0:
            raise ValueError("common_design finder returned an invalid feasible score")
        return replace(
            result, score=float(actual_score), lower_bounds=bounds[0], upper_bounds=bounds[1]
        )


def _witness_bounds(result: CommonDesignResult) -> tuple[FloatArray, FloatArray]:
    """Return the membership-box intersection that every verified feasible query result carries.

    Parameters
    ----------
    result : CommonDesignResult
        Verified feasible result.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Lower and upper bounds of the intersection.

    Raises
    ------
    ValueError
        If the result carries no bounds.
    """
    if result.lower_bounds is None or result.upper_bounds is None:
        raise ValueError("feasible common design has no common bounding box")
    return result.lower_bounds, result.upper_bounds
