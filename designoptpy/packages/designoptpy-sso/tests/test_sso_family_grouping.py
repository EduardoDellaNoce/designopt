# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test common-design search and product-family grouping heuristics.

A common design is a witness that lies inside every region of a variant group. Grouping
heuristics cover all variants with verified groups. A search miss is retryable uncertainty; only
a certified result proves that a group is infeasible.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Never

import numpy as np
import pytest
from numpy.typing import NDArray

from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.core.evaluation import DeficitScoringPolicy
from designoptpy.core.geometry import Box
from designoptpy.sso import (
    AnalyticalRegion,
    CornerCut,
    CornerRemovalRegion,
    PlanarCut,
    PlanarRegion,
    RegionDefinition,
)
from designoptpy.sso.family import (
    AssignmentScheme,
    BoxCommonality,
    CliqueGroupingResult,
    CliqueSearchOptions,
    CliqueSelectionMethod,
    CommonalityValidationResult,
    CommonDesignOptions,
    CommonDesignResult,
    PolyhedralIntersection,
    RandomGroupingOptions,
    SearchOutcome,
    SubproblemResult,
    all_inclusive_bounds,
    box_commonality,
    clique_compatible_groups,
    common_bounds,
    component_cumulative_score,
    component_product_family_constraints,
    find_common_design,
    group_boxes,
    group_intervals,
    interval_commonality,
    optimize_component_product_family_exhaustive,
    optimize_component_product_family_metaheuristic,
    polyhedral_intersection,
    random_compatible_groups,
    validate_component_commonality,
)
from designoptpy.sso.regions import (
    BoundingBoxRegion,
    CandidateRegion,
    ConvexHullRegion,
    RegionClassification,
    RegionQuery,
)


@dataclass(frozen=True)
class BoxRegion:
    """Small family adapter: one exact box that implements the RegionQuery members."""

    lower_bounds: NDArray[np.float64]
    upper_bounds: NDArray[np.float64]

    @property
    def bounds(self) -> Box:
        """Return the box as the declared domain.

        No explicit arguments.

        Returns
        -------
        Box
            The box as the declared domain.

        Notes
        -----
        The returned exact box uses the stored lower and upper vectors without extending either
        endpoint.
        """
        return Box(self.lower_bounds, self.upper_bounds)

    @property
    def membership_box(self) -> Box:
        """Return the box; classify accepts no design outside it.

        No explicit arguments.

        Returns
        -------
        Box
            The box; classify accepts no design outside it.

        Notes
        -----
        Exact box geometry guarantees that no accepted point lies outside this enclosure.
        """
        return self.bounds

    def classify(self, designs: NDArray[np.float64]) -> RegionClassification:
        """Classify designs against the box, inclusively.

        Parameters
        ----------
        designs : ndarray
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        RegionClassification
            One Boolean membership label and one signed guidance score per input row.

        Notes
        -----
        Closed box bounds include boundary points. Signed box scores and Boolean membership
        describe the same exact geometry.
        """
        return RegionClassification(*self.bounds.classify(designs))


def interval_score(
    designs: NDArray[np.float64],
    feasible_lower: float,
    feasible_upper: float,
) -> NDArray[np.float64]:
    """Return exact continuous interval membership scores.

    Parameters
    ----------
    designs : ndarray
        Finite real design matrix with one row per sample and one column per coordinate.
    feasible_lower : float
        Finite lower endpoint of the accepted one-dimensional interval.
    feasible_upper : float
        Finite upper endpoint of the accepted one-dimensional interval.

    Returns
    -------
    ndarray
        Exact continuous interval membership scores.

    Notes
    -----
    The maximum of lower - x and x - upper is nonpositive exactly within the closed interval.
    """

    return np.maximum(feasible_lower - designs[:, 0], designs[:, 0] - feasible_upper)


def analytical_interval_region(
    lower_bounds: NDArray[np.float64],
    upper_bounds: NDArray[np.float64],
    feasible_lower: float,
    feasible_upper: float,
    definition_samples: NDArray[np.float64],
) -> AnalyticalRegion:
    """Build one analytical interval with optional retained inside evidence.

    Parameters
    ----------
    lower_bounds : ndarray
        Lower coordinate bounds in component order.
    upper_bounds : ndarray
        Upper coordinate bounds in component order.
    feasible_lower : float
        Finite lower endpoint of the accepted one-dimensional interval.
    feasible_upper : float
        Finite upper endpoint of the accepted one-dimensional interval.
    definition_samples : ndarray
        Retained inside sample matrix of width one; zero rows means no retained evidence.

    Returns
    -------
    AnalyticalRegion
        One analytical interval with optional retained inside evidence.

    Notes
    -----
    The score defines closed interval membership. Nonempty definition_samples are declared
    inside; an empty matrix attaches no evidence.
    """

    definition = (
        None
        if definition_samples.shape[0] == 0
        else RegionDefinition(
            definition_samples,
            np.ones(definition_samples.shape[0], dtype=bool),
        )
    )
    return AnalyticalRegion(
        Box(lower_bounds, upper_bounds),
        score_function=interval_score,
        score_parameters=(feasible_lower, feasible_upper),
        definition=definition,
    )


class ThresholdRegion:
    """Accept x through .5 within unit bounds and retain a small engineering score."""

    def __init__(self, scale: float) -> None:
        """Set the score scale independently of the physical membership boundary.

        Parameters
        ----------
        scale : float
            Positive multiplier for the membership guidance score.

        Returns
        -------
        None
            No return value.
        """
        self.bounds = Box([0.0], [1.0])
        self.membership_box = self.bounds
        self.scale = scale

    def classify(self, samples: FloatArray) -> RegionClassification:
        """Return physical membership and the signed distance times its scale.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        RegionClassification
            One Boolean membership label and one signed guidance score per input row.

        Notes
        -----
        Membership accepts x in [0, 0.5] regardless of score scale, so small guidance scores
        cannot override physical labels.
        """
        inside = (samples[:, 0] >= 0.0) & (samples[:, 0] <= 0.5)
        return RegionClassification(inside, (samples[:, 0] - 0.5) * self.scale)


@dataclass(frozen=True)
class PhysicalInterval:
    """Reject x above .8 independently of the satisfying performance ranking score."""

    @property
    def bounds(self) -> Box:
        """Return the one-dimensional design domain.

        No explicit arguments.

        Returns
        -------
        Box
            The one-dimensional design domain.

        Notes
        -----
        The declared domain is [0, 1]; authoritative physical membership narrows it further.
        """
        return Box([0.0], [1.0])

    @property
    def membership_box(self) -> Box:
        """Return the domain, which contains the accepted interval [0, 0.8].

        No explicit arguments.

        Returns
        -------
        Box
            The domain, which contains the accepted interval [0, 0.8].

        Notes
        -----
        The domain encloses all accepted points but does not itself establish physical
        feasibility.
        """
        return self.bounds

    def classify(self, designs: FloatArray) -> RegionClassification:
        """Return authoritative physical membership and a satisfying performance score.

        Parameters
        ----------
        designs : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        RegionClassification
            One Boolean membership label and one signed guidance score per input row.

        Notes
        -----
        Physical membership rejects x above 0.8 even though every returned ranking score equals
        -1.
        """
        return RegionClassification(designs[:, 0] <= 0.8, np.full(len(designs), -1.0))


def _propose_invalid(
    objective: Callable[[FloatArray], float],
    initial: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    constraint: Callable[[FloatArray], FloatArray] | None,
    equality_constraint: Callable[[FloatArray], FloatArray] | None,
    **options: object,
) -> SubproblemResult:
    """Return x=.9 after checking that the score search receives finite values.

    Parameters
    ----------
    objective : callable
        Scalar score function of a finite design-coordinate vector.
    initial : ndarray of float
        Finite initial design vector inside the supplied bounds.
    lower : ndarray of float
        Lower endpoints of the current sampling or optimization box. Ignored by this controlled
        callback.
    upper : ndarray of float
        Upper endpoints of the current sampling or optimization box. Ignored by this controlled
        callback.
    constraint : callable or None
        Inequality callback of one design vector; nonpositive values satisfy its constraints, or
        None if absent.
    equality_constraint : callable or None
        Equality callback of one design vector; zero values satisfy its constraints, or None if
        absent. Ignored by this controlled callback.
    **options : object
        Scoped keyword options forwarded by the calling workflow. Ignored by this controlled
        callback.

    Returns
    -------
    SubproblemResult
        X=.9 after checking that the score search receives finite values.

    Notes
    -----
    The deliberately fabricated solver cost cannot qualify the proposal. The family workflow
    must check the raw score, requirements, and region membership independently.

    The deliberately false solver cost cannot certify feasibility. The enclosing workflow must
    independently check raw engineering evidence.
    """
    proposal = np.full_like(initial, 0.9)
    assert np.isfinite(objective(proposal))
    if constraint is not None:
        assert np.all(np.isfinite(constraint(proposal)))
    return SubproblemResult(proposal, -100.0)


def _margin_regions() -> list[AnalyticalRegion]:
    """Return two unit-interval regions with region scores [-0.2, -0.2] at 0.2 and [-0.1, -0.9] at
    0.8.

    No inputs.

    Returns
    -------
    list[AnalyticalRegion]
        Two unit-interval regions with region scores [-0.2, -0.2] at 0.2 and [-0.1, -0.9] at
        0.8.

    Notes
    -----
    Worst-case ranking prefers 0.2, whose tightest margin 0.2 is the larger one. Cumulative
    ranking prefers 0.8, whose geometric-mean margin ``sqrt(0.1 * 0.9) = 0.3`` exceeds 0.2.
    Without the box test, the score functions alone decide membership.
    """
    return [
        AnalyticalRegion(
            Box([0.0], [1.0]),
            score_function=lambda points, far=far: np.where(points[:, 0] < 0.5, -0.2, far),
            consider_sampling_box=False,
        )
        for far in (-0.1, -0.9)
    ]


def _family_fixture() -> list[BoundingBoxRegion]:
    """Return one low interval and two overlapping high intervals in variant order.

    No inputs.

    Returns
    -------
    list[BoundingBoxRegion]
        One low interval and two overlapping high intervals in variant order.

    Notes
    -----
    The low interval [0, 0.2] is disjoint from [0.6, 1] and [0.7, 1], which share [0.7, 1].
    """
    domain = Box([0], [1])
    return [
        BoundingBoxRegion(domain, Box([0], [0.2])),
        BoundingBoxRegion(domain, Box([0.6], [1])),
        BoundingBoxRegion(domain, Box([0.7], [1])),
    ]


def _intersection_finder(regions: Sequence[CandidateRegion]) -> CommonDesignResult:
    """Certify interval witnesses using their literal effective box intersection.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate component regions in layout order.

    Returns
    -------
    CommonDesignResult
        A feasible midpoint witness when the exact intervals intersect; otherwise an unresolved
        result with no design and score positive infinity.

    Notes
    -----
    For exact one-dimensional box regions, max(lower) <= min(upper) is necessary and sufficient
    for a shared witness.
    """
    lower = max(region.sampling_box.lower[0] for region in regions)
    upper = min(region.sampling_box.upper[0] for region in regions)
    if lower > upper:
        return CommonDesignResult(False, None, np.inf, 0)
    return CommonDesignResult(True, np.array([(lower + upper) / 2]), -1, 1)


@pytest.fixture
def singleton_witness_problem() -> tuple[
    tuple[BoundingBoxRegion, ...], Callable[[Sequence[CandidateRegion]], CommonDesignResult]
]:
    """Supply feasible singleton witnesses while leaving every joint search unresolved.

    No inputs.

    Returns
    -------
    tuple
        Three unit-interval regions and a finder that supplies a midpoint witness only for
        singleton queries.

    Notes
    -----
    All domains contain one half. The controlled finder deliberately misses larger groups, which
    forces clique selection to use its singleton fallback rather than certify infeasibility.
    """
    regions = tuple(BoundingBoxRegion(Box([0.0], [1.0])) for _ in range(3))

    def finder(selected: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Return one half for a singleton and an unresolved search miss for larger groups.

        Parameters
        ----------
        selected : Sequence[CandidateRegion]
            Variant regions included in this common-design query.

        Returns
        -------
        CommonDesignResult
            One half for a singleton and an unresolved search miss for larger groups.
        """
        if len(selected) == 1:
            return CommonDesignResult(True, np.array([0.5]), -1.0, 1)
        return CommonDesignResult(False, None, np.inf, 1)

    return regions, finder


def test_common_design() -> None:
    """Find a design in the shared interval [0.5, 1.0].

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both region memberships hold only between the largest lower and smallest upper bounds. The
    search may return any point in that interval.

    Regression: Common-design search returning an unverified point outside the shared interval.
    """

    regions = [
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([0.5]), np.array([1.5])),
    ]
    result = find_common_design(regions)
    assert result.feasible
    assert result.design is not None
    assert 0.5 <= result.design[0] <= 1.0


def test_common_design_reports_pooled_and_member_row_counts() -> None:
    """The search reports its pooled rows and the rows that pass membership and the bounds.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The boxes ``[0, 2]`` and ``[1, 3]`` on the domain ``[0, 4]`` share ``[1, 2]``. Of the five
    known designs ``0.5, 1.5, 2.5, 1.2, 3.5``, only ``1.5`` and ``1.2`` lie in both boxes, so the
    pool has 5 rows and 2 member rows. A grouping of the two variants searches only the pair
    (the whole group is the stored pair answer), so its diagnostics hold the same totals. An
    empty known-design matrix gives an empty pool, so both counts are zero.

    Regression: The counts are missing, they count rows outside a region, or an empty pool
    raises.
    """
    domain = Box([0.0], [4.0])
    regions = [
        BoundingBoxRegion(domain, Box([0.0], [2.0])),
        BoundingBoxRegion(domain, Box([1.0], [3.0])),
    ]
    options = CommonDesignOptions(
        known_designs=np.array([[0.5], [1.5], [2.5], [1.2], [3.5]]),
        check_existing_samples=False,
        check_score_optimization=False,
        check_with_linear_program=False,
    )
    result = find_common_design(regions, options)
    assert result.feasible
    assert (result.pooled_rows, result.pooled_member_rows) == (5, 2)
    grouping = clique_compatible_groups(regions, common_design=options)
    assert grouping.complete
    diagnostics = grouping.diagnostics
    assert (diagnostics.pooled_rows, diagnostics.pooled_member_rows) == (5, 2)
    empty = find_common_design(regions, replace(options, known_designs=np.empty((0, 1))))
    assert (empty.pooled_rows, empty.pooled_member_rows) == (0, 0)


@dataclass(frozen=True)
class _FixedScoreRegion:
    """Region stub on ``[0, 1]`` that gives every row one fixed score and accepts it at ``<= 0``."""

    score: float

    @property
    def bounds(self) -> Box:
        """Return the declared domain ``[0, 1]``.

        No explicit arguments.

        Returns
        -------
        Box
            One-dimensional unit box.
        """
        return Box([0.0], [1.0])

    @property
    def membership_box(self) -> Box | None:
        """Return no membership box.

        No explicit arguments.

        Returns
        -------
        None
            The stub declares no box outside which it accepts nothing.
        """
        return None

    def classify(self, designs: FloatArray) -> RegionClassification:
        """Return the fixed score for every row, inside exactly when it is at most zero.

        Parameters
        ----------
        designs : FloatArray
            Design rows; only their count is used.

        Returns
        -------
        RegionClassification
            Fixed membership labels and scores, one per row.
        """
        count = designs.shape[0]
        return RegionClassification(
            np.full(count, self.score <= 0.0), np.full(count, self.score, dtype=np.float64)
        )


@dataclass(frozen=True)
class _ThresholdRegion:
    """Region stub on ``[0, 10]`` that accepts ``x <= limit`` with the score ``x - limit``."""

    limit: float

    @property
    def bounds(self) -> Box:
        """Return the declared domain ``[0, 10]``.

        No explicit arguments.

        Returns
        -------
        Box
            One-dimensional domain.
        """
        return Box([0.0], [10.0])

    @property
    def membership_box(self) -> Box | None:
        """Return no membership box.

        No explicit arguments.

        Returns
        -------
        None
            The stub declares no box outside which it accepts nothing.
        """
        return None

    def classify(self, designs: FloatArray) -> RegionClassification:
        """Return the threshold membership and the signed distance to the limit.

        Parameters
        ----------
        designs : FloatArray
            Design rows with one coordinate.

        Returns
        -------
        RegionClassification
            ``x <= limit`` and ``x - limit`` per row.
        """
        return RegionClassification(designs[:, 0] <= self.limit, designs[:, 0] - self.limit)


@dataclass(frozen=True)
class _UnclassifiedRegion:
    """Region stub on ``[0, 1]`` whose classification fails, to prove that none runs."""

    @property
    def bounds(self) -> Box:
        """Return the declared domain ``[0, 1]``.

        No explicit arguments.

        Returns
        -------
        Box
            One-dimensional unit box.
        """
        return Box([0.0], [1.0])

    @property
    def membership_box(self) -> Box | None:
        """Return no membership box.

        No explicit arguments.

        Returns
        -------
        None
            The stub declares no box.
        """
        return None

    def classify(self, designs: FloatArray) -> RegionClassification:
        """Fail, because the test expects an input error before any classification.

        Parameters
        ----------
        designs : FloatArray
            Design rows.

        Returns
        -------
        RegionClassification
            Never returns.

        Raises
        ------
        AssertionError
            Always.
        """
        raise AssertionError("a region was classified before the input check")


@pytest.mark.parametrize(
    ("scores", "policy", "use_variant_score", "expected"),
    [
        ((-1.0, -4.0), None, True, -2.0),
        ((3.0, -4.0), None, True, 3.0),
        ((-1.0, -4.0), DeficitScoringPolicy(deficit_weight=[2.0, 2.0]), True, -2.0),
        ((3.0, -4.0), DeficitScoringPolicy(deficit_weight=[2.0, 2.0]), True, 6.0),
        (
            (-0.5, -1.0),
            DeficitScoringPolicy(deficit_weight=[2.0, 1.0], score_good="worst-case"),
            True,
            -0.25,
        ),
        ((-2.0, -8.0, -np.inf), DeficitScoringPolicy(deficit_weight=[1.0, 1.0, 100.0]), True, -4.0),
        ((-np.inf, -np.inf), None, True, -1.0),
        (
            (3.0, 1.0),
            DeficitScoringPolicy(deficit_weight=[2.0, 1.0], score_bad="worst-case"),
            True,
            6.0,
        ),
        ((-1.0, -4.0), None, False, -1.0),
    ],
)
def test_variant_score_policy_ranks_rows_without_changing_membership(
    scores: tuple[float, ...],
    policy: DeficitScoringPolicy | None,
    use_variant_score: bool,
    expected: float,
) -> None:
    """The weights and rules of the policy set the score magnitude; membership sets its sign.

    Parameters
    ----------
    scores : tuple[float, ...]
        Region score of one row in each region; a region accepts the row at a score ``<= 0``.
    policy : DeficitScoringPolicy | None
        Variant-score policy, or ``None`` for unit weights and the default rules.
    use_variant_score : bool
        Whether the variant-score transform applies.
    expected : float
        Membership-signed cumulative score.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A satisfying row scores ``-prod(|d_i| ** (w_i / sum(w_i)))``: ``[-1, -4]`` gives ``-2`` with
    any equal weights, and ``[-2, -8, -inf]`` gives ``-4``, because the inactive ``-inf`` entry
    and its weight drop out. A violating row scores ``norm(w_i * max(d_i, 0))``: ``[3, -4]`` gives
    ``3``, and ``6`` with the weights ``[2, 2]``. ``"worst-case"`` takes the largest weighted
    deficit: ``max(-0.5 / 2, -1 / 1) = -0.25`` and ``max(3 * 2, 1 * 1) = 6``. A row without an
    active deficit scores ``-1``. Without the transform, the largest score ``-1`` remains. A row
    inside every region is negative, any other row positive.

    Regression: The weights or the rules are ignored, or a rule changes the sign of a score.
    """
    regions = [_FixedScoreRegion(score) for score in scores]
    value = component_cumulative_score(
        np.array([[0.5]]),
        regions,
        use_variant_score=use_variant_score,
        variant_score_policy=policy,
    )
    np.testing.assert_allclose(value, [expected], rtol=1e-12, atol=0.0)


def test_family_constraints_use_the_weights_of_each_group() -> None:
    """Each group column of the family constraints uses the weights of its own members.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The regions accept ``x <= c_i`` for ``c = [2, 5, 3]`` and score ``x - c_i``. The weights are
    ``[1, 2, 3]``, and the assignment ``(0, 1, 0)`` puts variants 0 and 2 in group 0. The block
    ``x = 4`` of group 0 violates both member regions by ``[2, 1]``; with the member weights
    ``[1, 3]``, the violation norm is ``sqrt(2**2 + 3**2) = sqrt(13)``. The block ``x = 1`` of
    group 1 satisfies region 1 with the margin 4, so it scores ``-4``. The first weights
    ``[1, 2]`` would give ``sqrt(8)``, and unit weights ``sqrt(5)``.

    Regression: A group uses the first weights of the policy instead of its members' weights.
    """
    regions = [_ThresholdRegion(2.0), _ThresholdRegion(5.0), _ThresholdRegion(3.0)]
    columns = component_product_family_constraints(
        np.array([[4.0, 1.0]]),
        regions,
        AssignmentScheme((0, 1, 0)),
        variant_score_policy=DeficitScoringPolicy(deficit_weight=[1.0, 2.0, 3.0]),
    )
    np.testing.assert_allclose(columns, [[np.sqrt(13.0), -4.0]], rtol=1e-12, atol=0.0)


def _unused_cost(design: FloatArray, assignment: AssignmentScheme) -> float:
    """Fail when called, because the tests expect an input error before any cost evaluation.

    Parameters
    ----------
    design : FloatArray
        Packed group design.
    assignment : AssignmentScheme
        Assignment of the design.

    Returns
    -------
    float
        Never returns.

    Raises
    ------
    AssertionError
        Always.
    """
    raise AssertionError("the cost ran before the input check")


@pytest.mark.parametrize(
    ("configure", "message"),
    [
        (
            lambda: CommonDesignOptions(
                use_variant_score=False, variant_score_policy=DeficitScoringPolicy()
            ),
            "variant_score_policy requires use_variant_score=True",
        ),
        (
            lambda: CommonDesignOptions(
                score_function=lambda designs: np.zeros(designs.shape[0]),
                variant_score_policy=DeficitScoringPolicy(),
            ),
            "variant_score_policy requires score_function=None",
        ),
        (
            lambda: find_common_design(
                [_UnclassifiedRegion(), _UnclassifiedRegion()],
                CommonDesignOptions(
                    variant_score_policy=DeficitScoringPolicy(deficit_weight=[1.0, 2.0, 3.0])
                ),
            ),
            "deficit_weight must be a scalar or have one weight per region",
        ),
        (
            lambda: optimize_component_product_family_exhaustive(
                _unused_cost,
                [_UnclassifiedRegion(), _UnclassifiedRegion()],
                common_design=CommonDesignOptions(variant_score_policy=DeficitScoringPolicy()),
            ),
            "use_variant_score, and variant_score_policy on the family optimization",
        ),
        (
            lambda: optimize_component_product_family_metaheuristic(
                _unused_cost,
                [_UnclassifiedRegion(), _UnclassifiedRegion()],
                use_variant_score=False,
                variant_score_policy=DeficitScoringPolicy(),
            ),
            "variant_score_policy requires use_variant_score=True",
        ),
    ],
)
def test_variant_score_policy_requires_the_default_variant_score(
    configure: Callable[[], object], message: str
) -> None:
    """A policy that no score would use is an input error before any model work.

    Parameters
    ----------
    configure : Callable[[], object]
        Builds options or starts a search with one invalid policy configuration.
    message : str
        Expected part of the error message.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The largest region score (``use_variant_score=False``) uses no weight and no scorer, and a
    custom ``score_function`` replaces the variant score, so a policy would change nothing. A
    weight vector must have one entry per region of the call. A family optimization defines the
    score of its common-design search, so nested options must not set their own policy. The
    regions fail when classified and the cost fails when called, so each error comes first.

    Regression: A score input is silently ignored, or the check runs after model work.
    """
    with pytest.raises(ValueError, match=message):
        configure()


def test_empty_and_disjoint_regions_have_no_common_design() -> None:
    """No witness is fabricated for empty or disjoint region inputs.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Disjoint domains cannot contain a common point; empty input supplies no witness to return.

    Regression: Prevent empty or disjoint inputs from receiving fabricated common witnesses.
    """

    empty = find_common_design(())
    assert not empty.feasible
    assert empty.design is None
    disjoint = find_common_design(
        (
            BoxRegion(np.array([0.0]), np.array([1.0])),
            BoxRegion(np.array([2.0]), np.array([3.0])),
        )
    )
    assert not disjoint.feasible
    assert disjoint.design is None


def test_component_bounds_and_common_design_edge_contracts() -> None:
    """Intersection, enclosure, empty, disjoint, and shared cases are explicit.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Intersection takes coordinate maxima/minima; enclosure uses the opposite endpoint choices.

    Regression: Keep intersection/enclosure bounds and identify disjoint intersections.
    """

    regions = (
        BoxRegion(np.array([0.5, 0.25]), np.array([2.5, 3.5])),
        BoxRegion(np.array([1.5, 0.0]), np.array([3.5, 2.5])),
    )
    lower, upper = common_bounds(regions) or (None, None)
    np.testing.assert_allclose(lower, [1.5, 0.25])
    np.testing.assert_allclose(upper, [2.5, 2.5])
    inclusive_lower, inclusive_upper = all_inclusive_bounds(regions)
    np.testing.assert_allclose(inclusive_lower, [0.5, 0.0])
    np.testing.assert_allclose(inclusive_upper, [3.5, 3.5])
    assert (
        common_bounds(
            (
                BoxRegion(np.array([0.0]), np.array([1.0])),
                BoxRegion(np.array([2.0]), np.array([3.0])),
            )
        )
        is None
    )


def test_declared_domains_bound_the_search_of_regions_without_membership_boxes() -> None:
    """Declared bounds are a family requirement, also for regions without a membership box.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both analytical regions accept every design, also outside their declared bounds [0, 1], so
    neither has a membership box. Their disjoint proposal boxes prove nothing, but their
    declared domains bound the search box to [0, 1]. With the box region [2, 3] in the domain
    [0, 3], the declared domain [0, 1] of the analytical region and the membership box [2, 3]
    are disjoint. The design 2.5, which the analytical region accepts, lies outside its
    product's design space, so the group is certified infeasible.

    Regression: Reject shared designs outside a variant's declared domain.
    """
    unbounded = [
        AnalyticalRegion(
            Box([0], [1]),
            score_function=lambda points: -np.ones(points.shape[0]),
            sampling_bounds=Box([0], [0.4]),
            consider_sampling_box=False,
        ),
        AnalyticalRegion(
            Box([0], [1]),
            score_function=lambda points: -np.ones(points.shape[0]),
            sampling_bounds=Box([0.6], [1]),
            consider_sampling_box=False,
        ),
    ]
    shared = find_common_design(
        unbounded, CommonDesignOptions(known_designs=[[0.5]], check_score_optimization=False)
    )
    assert shared.feasible
    np.testing.assert_allclose([shared.lower_bounds, shared.upper_bounds], [[0], [1]], atol=1e-12)
    bounded = BoundingBoxRegion(Box([0], [3]), Box([2], [3]))
    disjoint = find_common_design(
        [unbounded[0], bounded],
        CommonDesignOptions(known_designs=[[2.5]], check_score_optimization=False),
    )
    assert disjoint.certified_infeasible
    assert disjoint.design is None
    assert common_bounds([unbounded[0], bounded]) is None


def test_disjoint_fitted_boxes_in_one_domain_are_certified_infeasible() -> None:
    """Fitted boxes [0, 0.2]^3 and [0.6, 1]^3 share the domain [0, 1]^3 but no design.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Disjoint exact membership boxes prove no witness exists without model evaluations.

    Regression: Prevent shared outer domains from hiding disjoint exact fitted-box geometry.
    """
    domain = Box(np.zeros(3), np.ones(3))
    regions = [
        BoundingBoxRegion(domain, Box(np.zeros(3), np.full(3, 0.2))),
        BoundingBoxRegion(domain, Box(np.full(3, 0.6), np.ones(3))),
    ]
    result = find_common_design(regions)
    assert result.certified_infeasible
    assert result.evaluations == 0


def test_hull_facet_tolerance_keeps_a_wedge_tip_box_uncertified() -> None:
    """The hull accepts (-0.05, 0), 50 times its 1e-3 facet tolerance outside its vertex box.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The thin wedge (0, 0), (1, 0.01), (1, -0.01) has facets through its tip with slope 0.01. A
    point 0.05 before the tip violates them by only 0.0005. The small box around (-0.05, 0) lies
    outside the vertex box, but the two regions share that point, so no certificate is allowed.

    Regression: Vertex bounding boxes falsely proving tolerant hull intersections empty.
    """
    domain = Box([-1.0, -1.0], [2.0, 2.0])
    wedge = np.array([[0.0, 0.0], [1.0, 0.01], [1.0, -0.01]])
    hull = ConvexHullRegion.fit(
        domain, wedge, np.ones(3, dtype=bool), classification_tolerance=1e-3
    )
    tip_box = BoundingBoxRegion(domain, Box([-0.06, -0.01], [-0.04, 0.01]))
    result = find_common_design(
        [hull, tip_box],
        CommonDesignOptions(known_designs=[[-0.05, 0.0]], check_score_optimization=False),
    )
    assert not result.certified_infeasible
    assert result.feasible


def test_family_and_region_query_protocols_accept_concrete_boxes() -> None:
    """Built-in regions and a small adapter satisfy the shared membership query members.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The shared query protocol needs declared bounds and membership classification rather than a
    separate family wrapper.

    Regression: Preserve direct family-search support for built-in regions and small box adapters.
    """
    region = _family_fixture()[0]
    assert isinstance(region, RegionQuery)
    assert isinstance(BoxRegion(np.array([0.0]), np.array([1.0])), RegionQuery)
    assert find_common_design(
        [region],
        CommonDesignOptions(
            known_designs=[[0.1]], check_existing_samples=False, check_score_optimization=False
        ),
    ).feasible


def test_common_design_uses_active_samples_and_can_stop_before_optimization() -> None:
    """The pooled minimax search stops at the configured termination threshold.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The pooled row 0.75 belongs to both analytical intervals and satisfies the early-stop
    policy.

    Regression: Needless optimizer work after retained evidence supplies an accepted witness.
    """

    regions = (
        analytical_interval_region(np.array([0.0]), np.array([2.0]), 0.0, 1.0, np.array([[0.75]])),
        analytical_interval_region(np.array([0.0]), np.array([2.0]), 0.5, 1.5, np.empty((0, 1))),
    )

    def unexpected_optimizer(*args: object, **kwargs: object) -> Never:
        """Fail if score optimization runs after a retained feasible witness permits early
        stopping.

        Parameters
        ----------
        *args : object
            Remaining positional arguments of the wrapped callback interface. Ignored by this
            controlled callback.
        **kwargs : object
            Additional keyword options forwarded by the workflow. Ignored by this controlled
            callback.

        Returns
        -------
        Never
            No normal return; this controlled failure always raises the exception described
            below.

        Raises
        ------
        AssertionError
            Always raised when this deliberately failing callback is invoked.

        Notes
        -----
        The pooled row 0.75 belongs to both analytical intervals and satisfies the early-stop
        policy.
        """
        raise AssertionError("score optimization should have been skipped")

    result = find_common_design(
        regions,
        CommonDesignOptions(stop_when_existing_feasible=True, score_optimizer=unexpected_optimizer),
    )
    assert result.feasible
    np.testing.assert_allclose(result.design, [0.75])
    assert result.evaluations == 1


def test_common_design_binds_optimizer_score_and_constraint_options() -> None:
    """Supplied functions receive keyword options and start from the best sample.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The best retained witness seeds score search while nonlinear options bind the requested
    constraint.

    Regression: Forward solver options, use the retained start, and bind scoped constraints.
    """

    regions = (
        analytical_interval_region(np.array([0.0]), np.array([2.0]), 0.0, 1.0, np.array([[0.75]])),
        analytical_interval_region(np.array([0.0]), np.array([2.0]), 0.5, 1.5, np.empty((0, 1))),
    )
    observed_markers: set[int] = set()

    def optimizer(
        objective: Callable[[NDArray[np.float64]], float],
        initial_design: NDArray[np.float64],
        lower_bounds: NDArray[np.float64],
        upper_bounds: NDArray[np.float64],
        constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
        equality_constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
        *,
        marker: int,
    ) -> SubproblemResult:
        """Record the marker, validate the retained start and constraints, and return the start
        unchanged.

        Parameters
        ----------
        objective : callable
            Scalar score function of a finite design-coordinate vector.
        initial_design : ndarray
            Finite initial design vector inside the supplied bounds.
        lower_bounds : ndarray
            Lower coordinate bounds in component order.
        upper_bounds : ndarray
            Upper coordinate bounds in component order.
        constraint : callable or None
            Inequality callback of one design vector; nonpositive values satisfy its
            constraints, or None if absent.
        equality_constraint : callable or None
            Equality callback of one design vector; zero values satisfy its constraints, or None
            if absent.
        marker : int
            Literal integer marker used to observe scoped option forwarding.

        Returns
        -------
        SubproblemResult
            Record the marker, validate the retained start and constraints, and return the start
            unchanged.

        Notes
        -----
        The best retained witness seeds score search while nonlinear options bind the requested
        constraint.
        """
        observed_markers.add(marker)
        np.testing.assert_allclose(initial_design, [0.75])
        np.testing.assert_allclose([lower_bounds, upper_bounds], [[0.0], [2.0]])
        assert constraint is not None
        assert equality_constraint is None
        assert constraint(initial_design)[0] <= 0.0
        return SubproblemResult(initial_design, objective(initial_design), "injected")

    result = find_common_design(
        regions,
        CommonDesignOptions(
            score_optimizer=optimizer,
            score_optimizer_options={"marker": 17},
            constraint_function=lambda design, *, limit: design - limit,
            constraint_options={"limit": 1.0},
            use_variant_score=False,
        ),
    )
    assert result.feasible
    assert observed_markers == {17}
    np.testing.assert_allclose(result.design, [0.75], atol=1e-12)


def test_common_design_retains_existing_samples_when_score_optimization_is_disabled() -> None:
    """Disabling score search retains the best infeasible existing sample.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An infeasible retained design can explain a search miss without certifying a common witness.

    Regression: Prevent disabled score search from discarding the best diagnostic existing row.
    """

    regions = (
        analytical_interval_region(np.array([0.0]), np.array([3.0]), 0.0, 0.5, np.array([[0.25]])),
        analytical_interval_region(np.array([0.0]), np.array([3.0]), 2.5, 3.0, np.empty((0, 1))),
    )
    result = find_common_design(regions, CommonDesignOptions(check_score_optimization=False))
    assert not result.feasible
    np.testing.assert_allclose(result.design, [0.25])


def test_existing_designs_obey_score_and_constraints_without_optimization() -> None:
    """An invalid best result so far cannot hide a satisfying known design.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Region membership, custom score, and nonlinear constraints must all pass before accepting an
    existing design.

    Regression: Prevent an invalid lower-score row from hiding a later valid known witness.
    """
    region = AnalyticalRegion(Box([0.0], [1.0]))
    result = find_common_design(
        [region],
        CommonDesignOptions(
            known_designs=np.array([[0.25], [0.75]]),
            score_function=lambda x: x[:, 0] - 0.9,
            constraint_function=lambda x: np.array([0.5 - x[0]]),
            check_score_optimization=False,
            stop_when_existing_feasible=True,
        ),
    )
    assert result.feasible
    np.testing.assert_allclose(result.design, [0.75], atol=1e-12)
    rejected = find_common_design(
        [region],
        CommonDesignOptions(
            known_designs=np.array([[0.25]]),
            score_function=lambda x: np.ones(len(x)),
            check_score_optimization=False,
        ),
    )
    assert not rejected.feasible


def test_known_design_physics_is_checked_in_ranking_order_up_to_the_first_pass() -> None:
    """The physical check of pooled rows follows the ranking and stops at the first pass.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The pool is 0.8, 0.2, 0.3 in this order. Worst-case ranking gives -0.1 to 0.8 and -0.2 to
    0.2 and 0.3, so the check visits 0.2, then 0.3 (the earlier pooled row of the tie), then
    0.8. The constraint rejects 0.2, accepts 0.3, and returns NaN at 0.8. Row 0.3 is the first
    best-ranked passing row, so the NaN residual of 0.8 is never computed.

    Regression: Prevent the physical check from calling the constraint on pooled rows that
    rank after the selected witness.
    """
    tested: list[float] = []

    def constraint(design: NDArray[np.float64]) -> NDArray[np.float64]:
        """Record the tested design; reject 0.2, return NaN above 0.5, and accept the rest.

        Parameters
        ----------
        design : ndarray, shape (1,)
            One pooled design row.

        Returns
        -------
        ndarray, shape (1,)
            ``+1`` for the design 0.2, NaN for a design above 0.5, otherwise ``-1``.
        """
        tested.append(float(design[0]))
        if design[0] > 0.5:
            return np.array([np.nan])
        return np.array([1.0 if design[0] == 0.2 else -1.0])

    result = find_common_design(
        _margin_regions(),
        CommonDesignOptions(
            known_designs=[[0.8], [0.2], [0.3]],
            constraint_function=constraint,
            check_score_optimization=False,
        ),
    )
    assert result.feasible
    assert result.reason == "existing-design"
    np.testing.assert_allclose(result.design, [0.3], atol=1e-12)
    assert tested == [0.2, 0.3]


@pytest.mark.parametrize(("ranking", "expected"), [("worst-case", 0.2), ("cumulative", 0.8)])
def test_retained_rows_are_ranked_by_the_selected_rule(ranking: str, expected: float) -> None:
    """Worst-case ranking keeps the deepest tightest margin; cumulative ranking the best mean.

    Parameters
    ----------
    ranking : str
        Witness-ranking rule: worst-case margin or cumulative margin.
    expected : float
        Independently specified result for the selected case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The region scores are [-0.2, -0.2] at 0.2 and [-0.1, -0.9] at 0.8. Worst-case ranking
    selects 0.2, and cumulative ranking selects 0.8.

    Regression: Retained-witness selection ignoring worst-case versus cumulative ranking.
    """
    result = find_common_design(
        _margin_regions(),
        CommonDesignOptions(
            known_designs=[[0.2], [0.8]],
            check_score_optimization=False,
            existing_sample_ranking=ranking,  # type: ignore[arg-type]
        ),
    )
    assert result.feasible
    np.testing.assert_allclose(result.design, [expected], atol=1e-12)


def test_score_search_starts_at_a_validated_initial_design() -> None:
    """A supplied start replaces the retained row and the midpoint; a start outside raises.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A caller-supplied start takes precedence over retained samples and the midpoint after domain
    validation.

    Regression: Preserve an explicit valid optimizer start and reject an out-of-domain start.
    """
    starts: list[FloatArray] = []

    def recorder(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Record the start and propose it unchanged.

        Parameters
        ----------
        objective : callable
            Scalar score function of a finite design-coordinate vector.
        initial : ndarray of float
            Finite initial design vector inside the supplied bounds.
        lower : ndarray of float
            Lower endpoints of the current sampling or optimization box. Ignored by this
            controlled callback.
        upper : ndarray of float
            Upper endpoints of the current sampling or optimization box. Ignored by this
            controlled callback.
        constraint : callable or None
            Inequality callback of one design vector; nonpositive values satisfy its
            constraints, or None if absent. Ignored by this controlled callback.
        equality_constraint : callable or None
            Equality callback of one design vector; zero values satisfy its constraints, or None
            if absent. Ignored by this controlled callback.

        Returns
        -------
        SubproblemResult
            Record the start and propose it unchanged.

        Notes
        -----
        A caller-supplied start takes precedence over retained samples and the midpoint after
        domain validation.
        """
        starts.append(initial.copy())
        return SubproblemResult(initial, objective(initial))

    region = AnalyticalRegion(Box([0.0], [1.0]))
    result = find_common_design(
        [region], CommonDesignOptions(initial_design=[0.2], score_optimizer=recorder)
    )
    np.testing.assert_allclose(starts, [[0.2]], atol=1e-12)
    assert result.feasible
    with pytest.raises(ValueError, match="initial_design"):
        find_common_design([region], CommonDesignOptions(initial_design=[1.5]))


@pytest.mark.parametrize("proposal", [[2.0], [0.9]])
def test_failed_refinement_preserves_feasible_incumbent(proposal: list[float]) -> None:
    """An outside or constraint-violating refinement preserves .5.

    Parameters
    ----------
    proposal : list[float]
        Controlled unsuccessful solver design, either outside bounds or violating the supplied
        constraint.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The returned solver cost cannot override independent bounds, membership, and constraint
    checks.

    Regression: An outside or constraint-violating solver proposal replacing a known witness.
    """
    region = AnalyticalRegion(Box([0], [1]))

    def optimizer(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Return the controlled unsuccessful refinement.

        Parameters
        ----------
        objective : callable
            Scalar score function of a finite design-coordinate vector. Ignored by this
            controlled callback.
        initial : ndarray of float
            Finite initial design vector inside the supplied bounds. Ignored by this controlled
            callback.
        lower : ndarray of float
            Lower endpoints of the current sampling or optimization box. Ignored by this
            controlled callback.
        upper : ndarray of float
            Upper endpoints of the current sampling or optimization box. Ignored by this
            controlled callback.
        constraint : callable or None
            Inequality callback of one design vector; nonpositive values satisfy its
            constraints, or None if absent. Ignored by this controlled callback.
        equality_constraint : callable or None
            Equality callback of one design vector; zero values satisfy its constraints, or None
            if absent. Ignored by this controlled callback.

        Returns
        -------
        SubproblemResult
            The controlled unsuccessful refinement.

        Notes
        -----
        The returned solver cost cannot override independent bounds, membership, and constraint
        checks.
        """
        return SubproblemResult(np.array(proposal), -100)

    result = find_common_design(
        [region],
        CommonDesignOptions(
            known_designs=np.array([[0.5]]),
            constraint_function=lambda x: np.array([abs(x[0] - 0.5) - 0.1]),
            score_optimizer=optimizer,
        ),
    )
    assert result.feasible
    np.testing.assert_allclose(result.design, [0.5], atol=1e-12)


def test_common_design_rejects_infinite_score_and_retains_known_witness() -> None:
    """A finite solver placeholder cannot replace the valid x=.5 witness with rejected x=.9.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The workflow recomputes raw engineering evidence before comparing a proposed design with its
    incumbent.

    Regression: Prevent a finite solver placeholder from accepting a raw positive-infinity score.
    """
    result = find_common_design(
        [AnalyticalRegion(Box([0], [1]))],
        CommonDesignOptions(
            known_designs=[[0.5]],
            score_function=lambda x: np.where(x[:, 0] > 0.8, np.inf, -x[:, 0]),
            score_optimizer=_propose_invalid,
        ),
    )
    assert result.feasible
    np.testing.assert_allclose(result.design, [0.5], atol=1e-12)
    assert result.score == pytest.approx(-0.5)


def test_common_design_preserves_inactive_and_rejected_constraint_signals() -> None:
    """An inactive requirement stays satisfied while a positive-infinity requirement rejects .9.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Negative infinity disables a constraint; positive infinity rejects the proposal regardless
    of solver placeholders.

    Regression: Keep inactive and rejected physical signals distinct during solver adaptation.
    """
    result = find_common_design(
        [AnalyticalRegion(Box([0], [1]))],
        CommonDesignOptions(
            known_designs=[[0.5]],
            score_function=lambda x: -x[:, 0],
            constraint_function=lambda x: np.array([-np.inf, np.inf if x[0] > 0.8 else -1.0]),
            score_optimizer=_propose_invalid,
        ),
    )
    assert result.feasible
    np.testing.assert_allclose(result.design, [0.5], atol=1e-12)


def test_custom_common_score_cannot_hide_physical_membership_rejection() -> None:
    """A custom negative score cannot certify x=.9 outside the physically valid interval.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Authoritative region membership remains a separate acceptance condition from score ranking.

    Regression: Prevent a favorable custom score from certifying a physically outside design.
    """
    result = find_common_design(
        [PhysicalInterval()],
        CommonDesignOptions(
            known_designs=[[0.5]],
            score_function=lambda x: -x[:, 0],
            score_optimizer=_propose_invalid,
        ),
    )
    assert result.feasible
    np.testing.assert_allclose(result.design, [0.5], atol=1e-12)


@pytest.mark.parametrize("default_optimizer", [False, True])
def test_common_design_without_valid_witness_reports_rejected_score(
    default_optimizer: bool,
) -> None:
    """An all-rejected score batch remains an unresolved search miss with raw infinite evidence.

    Parameters
    ----------
    default_optimizer : bool
        Whether to use the built-in solver instead of the injected proposal callback.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Positive infinity remains raw rejected evidence; unsuccessful local search proves no global
    impossibility.

    Regression: All-rejected model responses appearing feasible or certified infeasible.
    """
    settings = (
        CommonDesignOptions(score_function=lambda x: np.full(len(x), np.inf))
        if default_optimizer
        else CommonDesignOptions(
            score_function=lambda x: np.full(len(x), np.inf), score_optimizer=_propose_invalid
        )
    )
    result = find_common_design([AnalyticalRegion(Box([0], [1]))], settings)
    assert not result.feasible
    assert result.search_miss
    assert np.isposinf(result.score)


@pytest.mark.parametrize("channel", ["score", "constraint"])
def test_common_design_nan_remains_a_callback_error(channel: str) -> None:
    """NaN is diagnostic and never becomes an inactive or rejected engineering placeholder.

    Parameters
    ----------
    channel : str
        Requirement channel selected by the case: performance, physical, score, or constraint.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    NaN indicates invalid callback output, unlike intentional signed-infinity requirement
    signals.

    Regression: Prevent NaN callbacks from becoming inactive or rejected engineering signals.
    """
    options = (
        {"score_function": lambda x: np.full(len(x), np.nan)}
        if channel == "score"
        else {"constraint_function": lambda x: np.array([np.nan])}
    )
    with pytest.raises(ValueError, match="NaN"):
        find_common_design(
            [AnalyticalRegion(Box([0], [1]))],
            CommonDesignOptions(known_designs=[[0.5]], check_score_optimization=False, **options),
        )


def test_score_optimizer_receives_physical_signed_score_and_guidance_columns() -> None:
    """Every score optimizer receives one inequality layout with finite placeholders.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The raw physical channels are inactive, rejected, and satisfied: the solver sees -1, +1, and
    -3. The membership-signed score 0.25 follows them, and the membership guidance column -2
    comes last. The score search passes no equality constraint.

    Regression: Preserve finite solver placeholders and inequality-channel order.
    """
    received: dict[str, object] = {}

    def recorder(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
        **options: object,
    ) -> SubproblemResult:
        """Record the solver-facing objective and constraint values at the midpoint.

        Parameters
        ----------
        objective : callable
            Scalar score function of a finite design-coordinate vector.
        initial : ndarray of float
            Finite initial design vector inside the supplied bounds.
        lower : ndarray of float
            Lower endpoints of the current sampling or optimization box. Ignored by this
            controlled callback.
        upper : ndarray of float
            Upper endpoints of the current sampling or optimization box. Ignored by this
            controlled callback.
        constraint : callable or None
            Inequality callback of one design vector; nonpositive values satisfy its
            constraints, or None if absent.
        equality_constraint : callable or None
            Equality callback of one design vector; zero values satisfy its constraints, or None
            if absent.
        **options : object
            Scoped keyword options forwarded by the calling workflow. Ignored by this controlled
            callback.

        Returns
        -------
        SubproblemResult
            Record the solver-facing objective and constraint values at the midpoint.

        Notes
        -----
        Solver adaptation changes numerical representations while the workflow retains raw
        channels for verification.
        """
        assert constraint is not None
        received["constraint"] = constraint(np.array([0.5]))
        received["objective"] = objective(np.array([0.5]))
        received["equality"] = equality_constraint
        return SubproblemResult(initial, objective(initial))

    find_common_design(
        [AnalyticalRegion(Box([0], [1]))],
        CommonDesignOptions(
            score_function=lambda x: x[:, 0] ** 2,
            constraint_function=lambda x: np.array([-np.inf, np.inf, -3.0]),
            membership_residual_function=lambda designs, regions: np.array([[-2.0]]),
            score_optimizer=recorder,
        ),
    )
    np.testing.assert_allclose(received["constraint"], [-1.0, 1.0, -3.0, 0.25, -2.0], atol=1e-12)
    assert received["objective"] == pytest.approx(0.25, abs=1e-12)
    assert received["equality"] is None


def test_feasible_intermediate_solver_evaluation_is_not_returned() -> None:
    """Only the start and the proposal are verified; an evaluated feasible point stays unused.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The constraint accepts x <= 0.3, so the midpoint start 0.5 and the proposal 0.9 fail. The
    solver evaluates the feasible 0.25 during its run, but it proposes 0.9, so the search
    reports a search miss with the unverified proposal for diagnosis.

    Regression: Incidental objective evaluations becoming unverified accepted witnesses.
    """

    def wandering(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Evaluate a feasible point, then propose an infeasible one.

        Parameters
        ----------
        objective : callable
            Scalar score function of a finite design-coordinate vector.
        initial : ndarray of float
            Finite initial design vector inside the supplied bounds. Ignored by this controlled
            callback.
        lower : ndarray of float
            Lower endpoints of the current sampling or optimization box. Ignored by this
            controlled callback.
        upper : ndarray of float
            Upper endpoints of the current sampling or optimization box. Ignored by this
            controlled callback.
        constraint : callable or None
            Inequality callback of one design vector; nonpositive values satisfy its
            constraints, or None if absent. Ignored by this controlled callback.
        equality_constraint : callable or None
            Equality callback of one design vector; zero values satisfy its constraints, or None
            if absent. Ignored by this controlled callback.

        Returns
        -------
        SubproblemResult
            Evaluate a feasible point, then propose an infeasible one.

        Notes
        -----
        Only admitted start and final proposal evidence qualify; an internal solver query does
        not submit a candidate.
        """
        objective(np.array([0.25]))
        return SubproblemResult(np.array([0.9]), -1.0)

    result = find_common_design(
        [BoundingBoxRegion(Box([0], [1]))],
        CommonDesignOptions(
            constraint_function=lambda point: np.array([point[0] - 0.3]),
            score_optimizer=wandering,
        ),
    )
    assert result.search_miss
    np.testing.assert_allclose(result.design, [0.9], atol=1e-12)
    assert result.evidence is not None
    assert result.evidence.source == "none"
    assert result.evidence.candidate is not None
    assert result.evidence.candidate.rejection_reason == "nonlinear-inequality"


def test_score_reuse_keeps_the_witness_and_counts_only_scored_rows() -> None:
    """One search scores each distinct row once; the witness and its score do not change.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents the default score reuse of ``find_common_design`` from changing a
    witness, and prevents ``evaluations`` from counting rows that were not scored again.

    The two analytical intervals ``[0.2, 0.6]`` and ``[0.4, 0.9]`` share ``[0.4, 0.6]``. The
    SLSQP score search requests the objective and the inequality at the same points, and the
    result step scores the returned design again, so reuse scores fewer rows.
    """
    regions = [
        AnalyticalRegion(
            Box([0.0], [1.0]),
            score_function=lambda x, low, high: np.maximum(low - x[:, 0], x[:, 0] - high),
            score_parameters=bounds,
        )
        for bounds in ((0.2, 0.6), (0.4, 0.9))
    ]
    reused, fresh = (
        find_common_design(
            regions,
            CommonDesignOptions(
                check_existing_samples=False,
                initial_design=np.array([0.1]),
                reuse_observations=reuse,
            ),
        )
        for reuse in (True, False)
    )
    assert reused.feasible and fresh.feasible
    assert reused.reason == fresh.reason
    assert np.array_equal(reused.design, fresh.design)
    assert reused.score == fresh.score
    assert 0 < reused.evaluations < fresh.evaluations


def test_score_reuse_checks_cancellation_before_a_stored_request() -> None:
    """A cancellation after the solver scored the start stops the verification of the start.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents the default observation reuse of ``find_common_design`` from
    answering a stored solver request without the cancellation check. The verification then
    accepted the start after the cancellation and reported a witness.

    The optimizer requests the objective and the inequality at the start, requests
    cancellation, and proposes the start. The verification of the start requests the same
    design again, so it must stop with a cancelled search miss.
    """
    cancelled = False

    def optimizer(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Score the start, request cancellation, and propose the start.

        Parameters
        ----------
        objective : callable
            Solver score.
        initial : FloatArray
            Start design.
        lower, upper : FloatArray
            Bounds; unused.
        constraint : callable or None
            Solver inequalities.
        equality_constraint : callable or None
            Equalities; unused.

        Returns
        -------
        SubproblemResult
            The start as the proposal.
        """
        nonlocal cancelled
        del lower, upper, equality_constraint
        assert constraint is not None
        value = objective(initial)
        constraint(initial)
        cancelled = True
        return SubproblemResult(initial.copy(), value)

    result = find_common_design(
        [BoundingBoxRegion(Box([0.0], [1.0]))],
        CommonDesignOptions(
            check_existing_samples=False,
            check_with_linear_program=False,
            cancellation=lambda: cancelled,
            score_optimizer=optimizer,
        ),
    )
    assert result.search_miss
    assert result.reason == "cancelled"
    assert result.design is None


def test_common_design_cancellation_stops_before_scoring_known_rows() -> None:
    """Cancellation returns an unresolved result even when known rows are supplied.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Cancellation before admission leaves an unresolved result with zero evaluations.

    Regression: Cancelled common-design search scoring known rows or inventing a witness.
    """
    result = find_common_design(
        [BoundingBoxRegion(Box([0], [1]))],
        CommonDesignOptions(
            known_designs=np.array([[0.5]]),
            cancellation=lambda: True,
        ),
    )
    assert result.search_miss
    assert result.evaluations == 0
    assert result.design is None
    assert result.reason == "cancelled"


def test_common_design_search_takes_only_an_options_record() -> None:
    """A mapping is not a search configuration.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Search configuration must use CommonDesignOptions so validation occurs before search.

    Regression: Reject mappings that bypass the typed common-design options contract.
    """
    with pytest.raises(TypeError, match="options"):
        find_common_design(_family_fixture(), {"known_designs": [[0.1]]})  # type: ignore[arg-type]


@pytest.mark.parametrize("workflow", [clique_compatible_groups, validate_component_commonality])
def test_grouping_common_design_accepts_only_options_or_a_finder(
    workflow: Callable[..., CliqueGroupingResult | CommonalityValidationResult],
) -> None:
    """A value that is neither options nor a finder function is rejected before any search.

    Parameters
    ----------
    workflow : callable
        Grouping or commonality-validation function whose extension input is checked.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Grouping accepts either validated options or a callable witness finder.

    Regression: Reject invalid common-design extension values before grouping work starts.
    """
    with pytest.raises(TypeError, match="common_design"):
        workflow(_family_fixture(), common_design=3)


def test_interval_commonality_and_grouping() -> None:
    """Share the first two intervals and assign the third interval its own group.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Their common interval is [0.5, 1.0], from the largest lower and smallest upper bounds. The
    third interval [2.0, 3.0] is disjoint, so at least two groups are necessary.

    Regression: Intersect shared intervals and separate disjoint variants.
    """

    intervals = np.array([[0.0, 0.5, 2.0], [1.0, 1.5, 3.0]])
    pattern = np.array([[1, 1, 0], [1, 0, 1]], dtype=bool)
    valid, intersection = interval_commonality(intervals, pattern)
    np.testing.assert_array_equal(valid, [True, False])
    np.testing.assert_allclose(intersection[0], [0.5, 1.0])
    grouping = group_intervals(intervals)
    assert grouping.assignment.number_of_groups == 2
    assert grouping.assignment.groups == (0, 0, 1)
    np.testing.assert_allclose(grouping.bounds, [[0.5, 2.0], [1.0, 3.0]], atol=1e-12)


def test_interval_group_bounds_remain_with_their_variants() -> None:
    """Every assigned common interval restricts its original interval.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A group's common bounds must be contained in every original interval assigned to it.

    Regression: Prevent canonical group labels from pairing variants with another group's interval.
    """
    intervals = np.array([[0.0, 2.0], [1.0, 3.0]])
    grouped = group_intervals(intervals)
    assert len(grouped.assignment.groups) == 2
    assert grouped.assignment.groups[0] != grouped.assignment.groups[1]
    np.testing.assert_allclose(grouped.bounds, [[0.0, 2.0], [1.0, 3.0]], atol=1e-12)
    for variant, group in enumerate(grouped.assignment.groups):
        assert grouped.bounds[0, group] >= intervals[0, variant]
        assert grouped.bounds[1, group] <= intervals[1, variant]


def test_interval_grouping_handles_closed_and_degenerate_intervals() -> None:
    """Closed endpoints can share, including a singleton degenerate interval.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Closed bounds include their endpoints, so touching intervals can share a point design.

    Regression: Prevent shared endpoints or zero-width intervals from being treated as disjoint.
    """

    closed = group_intervals(np.array([[0.0, 1.0], [1.0, 2.0]]))
    assert closed.assignment.groups == (0, 0)
    np.testing.assert_allclose(closed.bounds, [[1.0], [1.0]])
    degenerate = group_intervals(np.array([[2.0], [2.0]]))
    assert degenerate.assignment.groups == (0,)
    np.testing.assert_allclose(degenerate.bounds, [[2.0], [2.0]])


def test_box_commonality_uses_every_component_dimension() -> None:
    """Reject sharing when one coordinate has disjoint intervals.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The first coordinate intersects at [0.5, 1.0], but the second has [0, 1] and [2, 3]. A
    common multidimensional design must satisfy every coordinate simultaneously.

    Regression: Overlap in one coordinate certifying a disjoint multidimensional component.
    """

    boxes = np.array(
        [
            [[0.0, 0.5], [0.0, 2.0]],
            [[1.0, 1.5], [1.0, 3.0]],
        ]
    )
    result = box_commonality(boxes, ((0, 1),), np.array([[1, 1]], dtype=bool))[0]
    assert result.patterns.shape[0] == 0


def test_multidimensional_box_grouping_exposes_shared_bounds() -> None:
    """The box heuristic handles component dimensions together.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The first two boxes overlap in both coordinates; the third needs its own group.

    Regression: Preserve shared multidimensional bounds and the variant-to-group assignment.
    """

    boxes = np.array(
        [
            [[0.0, 0.5, 2.0], [0.0, 0.25, 2.0]],
            [[1.0, 1.5, 3.0], [1.0, 1.25, 3.0]],
        ]
    )
    grouping = group_boxes(boxes, ((0, 1),))[0]
    assert grouping.assignment.groups == (0, 0, 1)
    assert grouping.bounds.shape == (2, 2, 2)
    np.testing.assert_allclose(grouping.bounds[:, :, 0], [[0.5, 0.25], [1.0, 1.0]])


def test_box_grouping_reports_the_exact_intersection_of_kept_boxes() -> None:
    """A later coordinate drops box B, so B no longer sets the group's lower bound.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Let A = [0, 3] x [2, 3], B = [2, 3] x [0, 1], and C = A. The first coordinate chooses
    the endpoint 2 from B. The second coordinate keeps only A and C. Their intersection is
    [0, 3] x [2, 3].

    Regression: Prevent removed variants from continuing to constrain a group's intersection bounds.
    """
    # Each box is (lower vector, upper vector); the stack has shape (2, n_dimensions, n_variants).
    a_box, b_box = ([0.0, 2.0], [3.0, 3.0]), ([2.0, 0.0], [3.0, 1.0])
    boxes = np.stack([np.array(box) for box in (a_box, b_box, a_box)], axis=2)
    grouping = group_boxes(boxes, ((0, 1),))[0]
    assert grouping.assignment.groups == (0, 1, 0)
    np.testing.assert_allclose(grouping.bounds[:, :, 0], [[0.0, 2.0], [3.0, 3.0]])
    np.testing.assert_allclose(grouping.bounds[:, :, 1], [[2.0, 0.0], [3.0, 1.0]])


def test_box_commonality_and_grouping_match_each_component_independently() -> None:
    """Independent interval intersections determine each component's shared bounds.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each component intersects only its own coordinate intervals and retains its own pattern
    membership.

    Regression: Component groups or commonality bounds leaking across independent coordinate blocks.
    """

    boxes = np.array(
        [
            [[0.0, 0.5, 2.0], [0.0, 2.0, 0.5]],
            [[1.0, 1.5, 3.0], [1.0, 3.0, 1.5]],
        ]
    )
    grouping = group_boxes(boxes, ((0,), (1,)))
    assert grouping[0].assignment.groups == (0, 0, 1)
    assert grouping[1].assignment.groups == (0, 1, 0)
    np.testing.assert_allclose(grouping[0].bounds[:, 0, :], [[0.5, 2.0], [1.0, 3.0]])
    np.testing.assert_allclose(grouping[1].bounds[:, 0, :], [[0.5, 2.0], [1.0, 3.0]])

    workflow_boxes = np.empty((2, 3, 3), dtype=np.float64)
    workflow_boxes[:, :, 0] = [[0.2, 0.2, 0.2], [0.8, 0.3, 0.7]]
    workflow_boxes[:, :, 1] = [[0.2, 0.5, 0.4], [0.8, 0.6, 0.5]]
    workflow_boxes[:, :, 2] = [[0.2, 0.8, 0.1], [0.8, 0.9, 0.2]]
    patterns = np.array(
        [[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
        dtype=bool,
    )
    commonality = box_commonality(workflow_boxes, ((0, 1), (2,)), patterns)
    assert commonality[0].patterns.shape == (0, 3)
    np.testing.assert_array_equal(commonality[1].patterns, patterns[:2])
    np.testing.assert_allclose(commonality[1].lower_bounds, [[0.4], [0.2]])
    np.testing.assert_allclose(commonality[1].upper_bounds, [[0.5], [0.2]])


@pytest.mark.parametrize("entry", [interval_commonality, box_commonality])
def test_box_patterns_reject_complex_and_nonbinary_values(
    entry: Callable[..., tuple[BoolArray, FloatArray] | tuple[BoxCommonality, ...]],
) -> None:
    """Both interval and multidimensional commonality validate raw binary patterns.

    Parameters
    ----------
    entry : callable
        Interval or multidimensional box commonality function selected for pattern validation.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Patterns are Boolean membership indicators, so numeric 2, NaN, and complex entries are
    invalid.

    Regression: Reject complex and nonbinary commonality patterns in both entry points.
    """
    boxes = np.array([[0, 0], [1, 1]])
    if entry is box_commonality:
        boxes = boxes[:, None, :]
    for pattern in ([[2, 1]], [[np.nan, 1]], [[1 + 0j, 0j]]):
        with pytest.raises(ValueError, match="patterns"):
            entry(boxes, patterns=np.asarray(pattern))


def test_commonality_validation_reports_unresolved_patterns_and_a_budget_stop() -> None:
    """Without known designs, retained samples, or score search, every check is unresolved.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two overlapping intervals give three explicit checks: both singletons and the pair. None is
    witnessed or certified, so all three masks are unresolved and still grow. A budget of two
    checks stops before the pair and names it as the next pattern.

    Regression: Search misses being labeled infeasible or budget stops from being labeled complete.
    """
    regions = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([0.5]), np.array([1.5])),
    )
    options = CommonDesignOptions(check_existing_samples=False, check_score_optimization=False)
    result = validate_component_commonality(regions, common_design=options)
    assert result.patterns.shape == (0, 2)
    assert result.failed_patterns.shape == (0, 2)
    assert {tuple(row) for row in result.unresolved_patterns} == {(1, 0), (0, 1), (1, 1)}
    assert result.complete and result.stop_reason == "completed"
    assert result.number_evaluations == 3
    assert result.next_pattern.shape == (0, 2)
    partial = validate_component_commonality(regions, common_design=options, evaluation_budget=2)
    assert not partial.complete and partial.stop_reason == "evaluation-budget"
    assert partial.number_evaluations == 2
    np.testing.assert_array_equal(partial.next_pattern, [[True, True]])


def test_disjoint_regions_validate_without_a_pattern_preflight() -> None:
    """Seventeen pairwise disjoint intervals need 17 singleton and 136 pair checks.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The former preflight rejected the ``2**17 - 1`` possible patterns before any search. Every
    pair is certified infeasible, so pruning skips every larger pattern.

    Regression: Prevent an exponential pattern-count preflight from rejecting a small pruned search.
    """
    regions = tuple(
        BoxRegion(np.array([2.0 * index]), np.array([2.0 * index + 1.0])) for index in range(17)
    )
    result = validate_component_commonality(
        regions,
        common_design=CommonDesignOptions(check_score_optimization=False),
    )
    assert result.complete
    assert result.number_evaluations == 17 + 136
    assert result.failed_patterns.shape == (136, 17)


def test_product_family_accepts_native_solution_space_regions() -> None:
    """No adapter is needed between solution space and product-family regions.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each returned pattern must carry a design accepted by every selected region.

    Regression: Preserve direct native-region scoring and verified commonality witnesses.
    """

    regions = (
        BoundingBoxRegion(
            Box(np.array([0.0]), np.array([2.0])),
            Box(np.array([0.0]), np.array([1.0])),
        ),
        BoundingBoxRegion(
            Box(np.array([0.0]), np.array([2.0])),
            Box(np.array([0.5]), np.array([1.5])),
        ),
    )
    scores = component_cumulative_score(np.array([[0.75], [1.75]]), regions)
    assert scores[0] < 0.0
    assert scores[1] > 0.0
    result = validate_component_commonality(regions)
    assert result.patterns.shape == (3, 2)
    assert result.failed_patterns.shape == (0, 2)
    assert {tuple(row) for row in result.patterns} == {(1, 0), (0, 1), (1, 1)}
    for pattern, design in zip(result.patterns, result.designs, strict=True):
        for selected, region in zip(pattern, regions, strict=True):
            if selected:
                assert region.classify(np.asarray(design)[None, :]).is_inside[0]


def test_commonality_validation_prunes_failed_supersets_exactly() -> None:
    """Level-wise validation preserves valid and minimal failed patterns.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Certified failed subsets invalidate supersets; witnessed patterns retain their own designs
    and common bounds.

    Regression: Commonality pruning dropping valid patterns or duplicating minimal failures.
    """

    regions = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([0.5]), np.array([1.5])),
        BoxRegion(np.array([2.0]), np.array([3.0])),
    )
    result = validate_component_commonality(
        regions,
        common_design=CommonDesignOptions(
            known_designs=np.array([[0.5], [1.0], [2.5], [0.75]]),
            check_existing_samples=False,
            stop_when_existing_feasible=True,
        ),
    )
    expected = {
        (1, 0, 0): (0.5, 0.0, 1.0),
        (0, 1, 0): (1.0, 0.5, 1.5),
        (0, 0, 1): (2.5, 2.0, 3.0),
        (1, 1, 0): (0.75, 0.5, 1.0),
    }
    observed = {
        tuple(pattern): (float(design[0]), float(lower[0]), float(upper[0]))
        for pattern, design, lower, upper in zip(
            result.patterns,
            result.designs,
            result.lower_bounds,
            result.upper_bounds,
            strict=True,
        )
    }
    assert len(result.patterns) == len(expected)
    assert observed.keys() == expected.keys()
    for pattern, values in observed.items():
        np.testing.assert_allclose(values, expected[pattern], atol=1e-12)
    failed = {tuple(row) for row in result.failed_patterns}
    assert len(result.failed_patterns) == len(failed)
    assert failed == {(1, 0, 1), (0, 1, 1)}


def test_unknown_singletons_do_not_prune_feasible_common_pairs() -> None:
    """Search misses are retryable uncertainty rather than subset proofs.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A search miss is uncertainty rather than an infeasibility proof.

    Regression: Prevent unresolved singleton searches from pruning a later feasible pair.
    """
    region = AnalyticalRegion(Box([0.0], [1.0]))

    def finder(regions: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Return a feasible pair while leaving singleton search unresolved.

        Parameters
        ----------
        regions : Sequence[CandidateRegion]
            Candidate component regions in layout order.

        Returns
        -------
        CommonDesignResult
            A feasible pair while leaving singleton search unresolved.

        Notes
        -----
        A search miss is uncertainty rather than an infeasibility proof.
        """
        return CommonDesignResult(
            len(regions) > 1, np.array([0.5]) if len(regions) > 1 else None, 0, 0
        )

    result = validate_component_commonality([region, region], common_design=finder)
    assert any(np.all(pattern) for pattern in result.patterns)


def test_search_miss_is_searched_again_within_one_call() -> None:
    """A miss is not stored: the clique stage queries the missed pair again and finds a witness.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The pair stage of the compatibility graph misses. Repeat search then queries the same pair
    as its largest subset; the second search succeeds, so both variants share one group.

    Regression: Prevent a cached pair miss from blocking a later successful clique search.
    """
    regions = [AnalyticalRegion(Box([0], [1])) for _ in range(2)]
    pair_searches = 0

    def finder(selected: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Witness singletons; miss the first pair search and witness the second.

        Parameters
        ----------
        selected : Sequence[CandidateRegion]
            Variant regions included in this common-design query.

        Returns
        -------
        CommonDesignResult
            Witness singletons; miss the first pair search and witness the second.

        Notes
        -----
        Unresolved searches remain retryable; only verified witnesses or certificates support
        persistent conclusions.
        """
        nonlocal pair_searches
        if len(selected) == 1:
            return CommonDesignResult(True, np.array([0.5]), -1.0, 1)
        pair_searches += 1
        found = pair_searches > 1
        return CommonDesignResult(found, np.array([0.5]) if found else None, -1.0, 1)

    result = clique_compatible_groups(
        regions,
        common_design=finder,
        options=CliqueSearchOptions(method=CliqueSelectionMethod.REPEAT_SEARCH),
    )
    assert pair_searches == 2
    assert result.assignment.groups == (0, 0)


def _nearest_site_score(samples: FloatArray, centers: FloatArray) -> FloatArray:
    """Return the distance of each sample to its nearest accepted site, less ``1e-8``.

    Parameters
    ----------
    samples : FloatArray
        Finite design matrix of shape ``(n_samples, 1)``.
    centers : FloatArray
        Accepted site coordinates of one region, shape ``(n_sites,)``, at least one site.

    Returns
    -------
    FloatArray
        One score per row; a score at or below zero is inside, so only the sites are inside.
    """
    return np.min(np.abs(samples - centers[None, :]), axis=1) - 1e-8


def _one_site_region(lower: float, upper: float, site: float) -> AnalyticalRegion:
    """Return a one-dimensional region that accepts only ``site`` and retains it as a sample.

    Parameters
    ----------
    lower, upper : float
        Declared and sampling bounds of the region, ``lower <= site <= upper``.
    site : float
        The only accepted design, kept as a retained inside sample.

    Returns
    -------
    AnalyticalRegion
        Region whose common-design search with retained samples only can witness ``site`` alone.
    """
    centers = np.array([site])
    return AnalyticalRegion(
        Box([lower], [upper]),
        score_function=_nearest_site_score,
        score_parameters=(centers,),
        sampling_bounds=Box([lower], [upper]),
        definition=RegionDefinition(centers[:, None], np.array([True])),
    )


@pytest.mark.parametrize(
    ("reuse", "expected_searches", "expected_misses", "expected_hits"),
    [(False, 7, 2, 0), (True, 6, 1, 1)],
)
def test_search_misses_count_searches_without_witness_or_proof(
    reuse: bool, expected_searches: int, expected_misses: int, expected_hits: int
) -> None:
    """``search_misses`` counts the actual searches that end with neither a witness nor a proof.

    Parameters
    ----------
    reuse : bool
        Value of ``CliqueSearchOptions.reuse_search_misses``.
    expected_searches, expected_misses, expected_hits : int
        Expected ``common_design_evaluations``, ``search_misses``, and ``cache_hits``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Region A accepts site 0.1 and region B site 0.9, both in bounds ``[0, 1]``; region C accepts
    2.5 in ``[2, 3]``. The search checks only the retained sites. The automatic method selects
    repeat search for three products. It searches the pairs AB, AC, and BC, then AB again as
    the largest remaining subset, then the three singletons. AB has no common site, but its
    common bounds ``[0, 1]`` prove nothing, so both AB searches are misses. AC and BC are
    certified by empty common bounds, and the singletons are witnessed. With
    ``reuse_search_misses``, the second AB query returns the stored miss as a cache hit, so it
    is neither a new search nor a new miss.

    Regression: a missed search is not counted, or a certified answer or a reused miss is counted
    as a miss.
    """
    regions = [
        _one_site_region(0.0, 1.0, 0.1),
        _one_site_region(0.0, 1.0, 0.9),
        _one_site_region(2.0, 3.0, 2.5),
    ]
    result = clique_compatible_groups(
        regions,
        common_design=CommonDesignOptions(
            check_score_optimization=False, stop_when_existing_feasible=True
        ),
        options=CliqueSearchOptions(reuse_search_misses=reuse),
    )
    diagnostics = result.diagnostics
    assert result.assignment.groups == (0, 1, 2)
    assert diagnostics.common_design_evaluations == expected_searches
    assert diagnostics.search_misses == expected_misses
    assert diagnostics.cache_hits == expected_hits


def test_repeated_grouping_calls_search_independently() -> None:
    """Nothing is reused across calls: a second call repeats every common-design search.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Search evidence and counters belong to one invocation rather than global state.

    Regression: One grouping call's cached search state suppressing later independent work.
    """
    calls: list[int] = []

    def finder(selected: Sequence[RegionQuery]) -> CommonDesignResult:
        """Record every actual search while supplying literal interval witnesses.

        Parameters
        ----------
        selected : Sequence[RegionQuery]
            Variant regions included in this common-design query.

        Returns
        -------
        CommonDesignResult
            Record every actual search while supplying literal interval witnesses.

        Notes
        -----
        Search evidence and counters belong to one invocation rather than global state.
        """
        calls.append(len(selected))
        return _intersection_finder(selected)

    first = clique_compatible_groups(_family_fixture(), common_design=finder)
    first_calls = len(calls)
    second = clique_compatible_groups(_family_fixture(), common_design=finder)
    assert first_calls > 0
    assert len(calls) == 2 * first_calls
    assert first.assignment == second.assignment
    assert second.subset_results


def test_commonality_accepts_raw_inactive_scores_for_valid_membership() -> None:
    """A verified witness with an inactive score remains usable in commonality qualification.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An inactive score is satisfied evidence when authoritative membership accepts the design.

    Regression: Negative-infinity inactive scores rejecting a physically verified witness.
    """
    result = validate_component_commonality(
        [AnalyticalRegion(Box([0], [1]))],
        common_design=CommonDesignOptions(
            known_designs=[[0.5]],
            score_function=lambda x: np.full(len(x), -np.inf),
            check_score_optimization=False,
        ),
    )
    np.testing.assert_array_equal(result.patterns, [[True]])
    np.testing.assert_allclose(result.designs, [[0.5]], atol=1e-12)


def test_clique_and_random_heuristics_return_feasible_covers() -> None:
    """Clique and random grouping return feasible covers of the variants.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Every variant must accept its assigned group's witness; completed counters are immutable
    snapshots.

    Regression: Return verified grouping witnesses and immutable completed diagnostics.
    """

    regions = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([0.25]), np.array([1.25])),
        BoxRegion(np.array([2.0]), np.array([3.0])),
    )
    clique = clique_compatible_groups(
        regions,
        options=CliqueSearchOptions(method=CliqueSelectionMethod.REPEAT_SEARCH),
    )
    random = random_compatible_groups(
        regions,
        options=RandomGroupingOptions(number_samples=500, maximum_sampling_attempts=3),
        rng=np.random.default_rng(7),
    )
    for result in (clique, random):
        assert result.assignment.number_of_groups == 2
        assert len(result.designs) == 2
        for variant, group in enumerate(result.assignment.groups):
            witness = np.asarray(result.designs[group])[None, :]
            assert regions[variant].classify(witness).is_inside[0]
    assert clique.diagnostics.requested_method == "repeat-search"
    assert clique.diagnostics.selected_method == "repeat-search"
    assert clique.diagnostics.number_product_variants == 3
    assert clique.diagnostics.number_component_variants == 2
    assert clique.diagnostics.elapsed_seconds is not None
    # A completed result keeps a read-only snapshot of the counters.
    with pytest.raises(AttributeError, match="snapshot"):
        clique.diagnostics.cache_hits = 0
    with pytest.raises(AttributeError, match="snapshot"):
        del clique.diagnostics.cache_hits


def test_empty_regions_do_not_receive_fabricated_feasible_covers() -> None:
    """A failed search in an empty analytical region reports unresolved input.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A cover requires a verified witness for every variant, including singleton groups.

    Regression: Prevent an unresolved singleton from receiving a fabricated feasible group.
    """
    region = AnalyticalRegion(Box([0.0], [1.0]), lambda x: np.ones(len(x)))
    with pytest.raises(ValueError, match="common_design"):
        clique_compatible_groups(
            [region],
            common_design=lambda regions: CommonDesignResult(False, None, np.inf, 0),
        )


@pytest.mark.parametrize("group", [clique_compatible_groups, random_compatible_groups])
def test_canonical_group_labels_keep_witnesses_with_their_variants(
    group: Callable[..., CliqueGroupingResult],
) -> None:
    """Group discovery order may differ from variant-first canonical label order.

    Parameters
    ----------
    group : callable
        Clique or random grouping function selected for canonical witness association checks.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Group discovery order can differ from first-variant label order, so associated payloads must
    move together.

    Regression: Canonical relabeling separating group witnesses or bounds from their variants.
    """
    regions = _family_fixture()
    if group is random_compatible_groups:
        # Fixed fractions of the envelope: rows 0.1, 0.8, and 0.85 in the first envelope [0, 1].
        result = group(
            regions,
            options=RandomGroupingOptions(number_samples=3),
            sampler=lambda low, high, n, rng: low + np.array([[0.1], [0.8], [0.85]]) * (high - low),
        )
    else:
        result = group(regions, common_design=_intersection_finder)
    assert result.complete
    for variant, label in enumerate(result.assignment.groups):
        witness = result.designs[label]
        assert regions[variant].classify(witness[None, :]).is_inside[0]
        lower, upper = result.bounds[label]
        assert lower[0] <= witness[0] <= upper[0]


def test_clique_option_thresholds_are_validated() -> None:
    """Automatic method thresholds cannot be reversed.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The repeat-search range must end before the depth-level range ends.

    Regression: Reject reversed automatic clique-method thresholds.
    """

    with pytest.raises(ValueError, match="threshold"):
        CliqueSearchOptions(
            auto_repeat_search_maximum_variants=9,
            auto_depth_level_maximum_variants=8,
        )


def test_clique_auto_thresholds_select_three_method_ranges() -> None:
    """Two thresholds divide variant counts into three automatic method ranges.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Counts up to two use repeat search; three or four use depth-level search. Larger counts use
    pure backtracking.

    Regression: Preserve the three automatic method ranges at their threshold boundaries.
    """

    options = CliqueSearchOptions(
        auto_repeat_search_maximum_variants=2, auto_depth_level_maximum_variants=4
    )
    assert options.resolve(2) == CliqueSelectionMethod.REPEAT_SEARCH
    assert options.resolve(3) == CliqueSelectionMethod.DEPTH_LEVEL
    assert options.resolve(5) == CliqueSelectionMethod.PURE_BACKTRACKING


def test_clique_auto_selection_is_exercised_for_every_method() -> None:
    """Automatic thresholds drive the actual clique algorithm, not just resolution.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Actual grouping diagnostics must identify the selected algorithm while every witness remains
    feasible.

    Regression: Prevent clique execution from ignoring the automatically resolved method.
    """

    regions = tuple(BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(3))
    for repeat, depth, expected in (
        (3, 4, "repeat-search"),
        (1, 3, "depth-level"),
        (1, 2, "pure-backtracking"),
    ):
        result = clique_compatible_groups(
            regions,
            options=CliqueSearchOptions(
                auto_repeat_search_maximum_variants=repeat,
                auto_depth_level_maximum_variants=depth,
            ),
        )
        assert result.assignment.groups == (0, 0, 0)
        assert result.diagnostics.requested_method == "auto"
        assert result.diagnostics.selected_method == expected
        for variant, group in enumerate(result.assignment.groups):
            assert regions[variant].classify(result.designs[group][None, :]).is_inside[0]


def test_clique_accepts_complete_common_design_options() -> None:
    """Clique searches route the same common-design configuration as score search.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The supplied known witness 0.5 satisfies both intervals and avoids unrequested sample
    search.

    Regression: Preserve forwarding of complete common-design options through clique search.
    """

    regions = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([0.25]), np.array([1.25])),
    )
    result = clique_compatible_groups(
        regions,
        common_design=CommonDesignOptions(
            known_designs=np.array([[0.5]]),
            check_existing_samples=False,
            stop_when_existing_feasible=True,
        ),
    )
    assert result.assignment.groups == (0, 0)
    np.testing.assert_allclose(result.designs, [[0.5]])


def test_unresolved_singletons_raise_for_each_clique_method() -> None:
    """Every explicit method rejects a failed singleton witness search.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    All cover methods require a verified singleton witness before assigning a remaining variant.

    Regression: Prevent any explicit clique method from fabricating an unwitnessed singleton cover.
    """

    region = BoxRegion(np.array([2.0]), np.array([3.0]))

    def infeasible_finder(
        selected: tuple[BoxRegion, ...],
    ) -> CommonDesignResult:
        """Return an unresolved singleton search miss without a witness.

        Parameters
        ----------
        selected : tuple[BoxRegion, ...]
            Variant regions included in this common-design query. Ignored by this controlled
            callback.

        Returns
        -------
        CommonDesignResult
            An unresolved singleton search miss without a witness.

        Notes
        -----
        All cover methods require a verified singleton witness before assigning a remaining
        variant.
        """
        del selected
        return CommonDesignResult(False, None, np.inf, 1)

    for method in (
        CliqueSelectionMethod.PURE_BACKTRACKING,
        CliqueSelectionMethod.DEPTH_LEVEL,
        CliqueSelectionMethod.REPEAT_SEARCH,
    ):
        with pytest.raises(ValueError, match="common_design"):
            clique_compatible_groups(
                (region, region),
                common_design=infeasible_finder,
                options=CliqueSearchOptions(method=method),
            )


def test_clique_search_falls_back_after_unresolved_triple_search() -> None:
    """Use two groups when the supplied finder misses the overlapping triple.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    All three intervals share [0, 1], so geometry does not prove the triple infeasible. The
    injected finder deliberately returns an unresolved search miss for that triple.

    Regression: Preserve a feasible smaller-group fallback after a finder misses the full triple.
    """

    regions = tuple(BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(3))

    def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
        """Return an unresolved miss for triples and a midpoint witness for smaller groups.

        Parameters
        ----------
        selected : Sequence[BoxRegion]
            Variant regions included in this common-design query.

        Returns
        -------
        CommonDesignResult
            An unresolved miss for triples and a midpoint witness for smaller groups.

        Notes
        -----
        An unresolved triple is not an infeasibility certificate, but verified pairs and
        singletons can still form a cover.
        """
        if len(selected) == 3:
            return CommonDesignResult(False, None, np.inf, 1)
        return CommonDesignResult(
            True,
            np.array([0.5]),
            -1.0,
            1,
            np.array([0.0]),
            np.array([1.0]),
        )

    result = clique_compatible_groups(regions, common_design=finder)
    assert result.assignment.number_of_groups == 2
    assert result.assignment.groups == (0, 0, 1)
    assert len(result.designs) == 2


@pytest.mark.parametrize("method", ["pure-backtracking", "depth-level", "repeat-search"])
def test_witnessed_pairs_guide_a_two_group_cover(method: str) -> None:
    """Four literal sites admit a two-group cover despite unresolved pair searches.

    Parameters
    ----------
    method : str
        Explicit clique-selection method spelling supplied by the case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Bit i in each mask admits site i. Site zero covers variants 0, 2, 4, and 5; site two covers
    variants 0, 1, and 3. These two witnesses cover all six variants. Variant 4 admits only site
    zero, while variant 3 admits sites two and three. They cannot share one witness, so two
    groups are necessary.

    Regression: Prevent unresolved pair searches from hiding a verified two-group site cover.
    """
    sites = np.array([0.125, 0.375, 0.625, 0.875])
    regions = []
    for mask in [7, 6, 3, 12, 1, 9]:
        admitted = sites[[bool(mask & (1 << index)) for index in range(4)]]
        regions.append(
            AnalyticalRegion(
                Box([0], [1]),
                score_function=lambda points, allowed=admitted: (
                    np.min(np.abs(points[:, :1] - allowed), axis=1) - 1e-8
                ),
                definition=RegionDefinition(admitted[:, None], np.ones(admitted.size, dtype=bool)),
            )
        )
    result = clique_compatible_groups(
        regions,
        options=CliqueSearchOptions(method=method),
        common_design=CommonDesignOptions(
            check_score_optimization=False, stop_when_existing_feasible=True
        ),
    )
    assert result.assignment.number_of_groups == 2
    assert result.complete
    for index, region in enumerate(regions):
        design = result.designs[result.assignment.groups[index]]
        assert region.classify(design[None, :]).is_inside[0]


def test_repeat_search_finds_the_two_group_cover_of_the_site_case() -> None:
    """Five products with retained sites {0,1,2,3}, {0,4}, {1,4}, {2,4}, and {3} need two groups.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A product accepts a design within 1e-8 of one of its sites; every declared box is [0, 4].
    Repeat search uses no seed. It tests the largest subsets first and accepts products 1, 2,
    and 3, which share site 4; products 0 and 4 then share site 3. Pure backtracking keeps the
    best-connected seed 0, commits {0, 1}, and needs three groups on this case.

    Regression: Repeat search inheriting a fixed-seed choice that needs an unnecessary third group.
    """
    regions = []
    for sites in ([0.0, 1.0, 2.0, 3.0], [0.0, 4.0], [1.0, 4.0], [2.0, 4.0], [3.0]):
        accepted = np.asarray(sites)
        regions.append(
            AnalyticalRegion(
                Box([0.0], [4.0]),
                score_function=lambda points, allowed=accepted: (
                    np.min(np.abs(points[:, :1] - allowed), axis=1) - 1e-8
                ),
                definition=RegionDefinition(accepted[:, None], np.ones(accepted.size, dtype=bool)),
            )
        )
    result = clique_compatible_groups(
        regions,
        options=CliqueSearchOptions(method=CliqueSelectionMethod.REPEAT_SEARCH),
        common_design=CommonDesignOptions(
            check_score_optimization=False, stop_when_existing_feasible=True
        ),
    )
    assert result.assignment.groups == (0, 1, 1, 1, 0)
    np.testing.assert_allclose(result.designs, [[3.0], [4.0]], atol=1e-12)


@pytest.mark.parametrize("method", ["pure-backtracking", "depth-level", "repeat-search"])
def test_unresolved_pairs_remain_eligible_for_a_joint_witness(method: str) -> None:
    """A pair search miss cannot exclude a verified three-product common design.

    Parameters
    ----------
    method : str
        Explicit clique-selection method spelling supplied by the case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The complete cover reports ``stop_reason="completed"``.

    Regression: Prevent pair search misses from excluding a verified joint three-variant group.
    """
    regions = [AnalyticalRegion(Box([0], [1])) for _ in range(3)]

    def finder(selected: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Miss pair searches and verify the literal midpoint for other group sizes.

        Parameters
        ----------
        selected : Sequence[CandidateRegion]
            Variant regions included in this common-design query.

        Returns
        -------
        CommonDesignResult
            Miss pair searches and verify the literal midpoint for other group sizes.

        Notes
        -----
        Uncertainty cannot prune a larger set that has its own common witness.
        """
        if len(selected) == 2:
            return CommonDesignResult(False, None, np.inf, 0)
        return find_common_design(
            selected, CommonDesignOptions(known_designs=[[0.5]], check_score_optimization=False)
        )

    result = clique_compatible_groups(
        regions, common_design=finder, options=CliqueSearchOptions(method=method)
    )
    assert result.assignment.number_of_groups == 1
    assert result.complete
    assert result.stop_reason == "completed"
    np.testing.assert_allclose(result.designs[0], [0.5], atol=1e-12)


@pytest.mark.parametrize("method", ["pure-backtracking", "depth-level", "repeat-search"])
@pytest.mark.parametrize(("number_variants", "expected_fallbacks"), [(3, 2), (1, 0)])
def test_clique_fallback_counts_completed_singleton_passes(
    method: str,
    number_variants: int,
    expected_fallbacks: int,
    singleton_witness_problem: tuple[
        tuple[BoundingBoxRegion, ...], Callable[[Sequence[CandidateRegion]], CommonDesignResult]
    ],
) -> None:
    """Three unresolved variants require two fallback passes; a lone variant requires none.

    Parameters
    ----------
    method : str
        Explicit clique-selection method spelling supplied by the case.
    number_variants : int
        Number of singleton-witness regions to include: one or three.
    expected_fallbacks : int
        Expected completed singleton fallback passes: zero or two.
    singleton_witness_problem : tuple
        Pytest fixture containing three unit-interval regions and a finder that witnesses
        singletons only.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each pass counts once after completing a singleton query while several variants remain.

    Regression: Singleton fallback counters counting a lone final variant or incomplete passes.
    """
    available, finder = singleton_witness_problem
    regions = available[:number_variants]
    result = clique_compatible_groups(
        regions, common_design=finder, options=CliqueSearchOptions(method=method)
    )
    assert result.complete
    assert result.assignment.groups == tuple(range(number_variants))
    assert result.diagnostics.singleton_fallbacks == expected_fallbacks
    for index, region in enumerate(regions):
        design = result.designs[result.assignment.groups[index]]
        assert region.classify(design[None, :]).is_inside[0]


@pytest.mark.parametrize(
    ("stop", "reason"), [("evaluation-budget", "evaluation-budget"), ("cancellation", "cancelled")]
)
def test_clique_interrupted_at_singleton_admission_does_not_count_fallback(
    stop: str, reason: str
) -> None:
    """A completed pair proof followed by denied singleton admission produces no fallback count.

    Parameters
    ----------
    stop : str
        Admission stop mechanism: evaluation budget or cooperative cancellation.
    reason : str
        Expected operation stop reason in the selected case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The two admitted intervals [0.2, 0.3] and [0.7, 0.8] are disjoint inside a shared proposal
    box. Their joint search supplies a manual infeasibility certificate. A one-search budget or
    cancellation then stops the first singleton query. A stop before the singleton query cannot
    count either. The result names the stop: ``"evaluation-budget"`` for the budget and
    ``"cancelled"`` for the cancellation predicate.

    Regression: Prevent denied singleton admission from incrementing completed fallback diagnostics.
    """
    sites = np.array([[0.25], [0.75]])
    regions = tuple(
        AnalyticalRegion(
            Box([0.0], [1.0]),
            score_function=lambda points, center=center: np.abs(points[:, 0] - center) - 0.05,
        )
        for center in (0.25, 0.75)
    )
    joint_completed = False

    def finder(selected: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Certify disjoint intervals; a singleton uses its admitted literal site.

        Parameters
        ----------
        selected : Sequence[CandidateRegion]
            Variant regions included in this common-design query.

        Returns
        -------
        CommonDesignResult
            Certify disjoint intervals; a singleton uses its admitted literal site.

        Notes
        -----
        A completed pair proof does not imply that the subsequent singleton fallback performed
        work.
        """
        nonlocal joint_completed
        if len(selected) > 1:
            joint_completed = True
            return CommonDesignResult(
                False,
                None,
                np.inf,
                1,
                outcome=SearchOutcome.CERTIFIED_INFEASIBLE,
                certificate="disjoint-site-intervals",
            )
        inside = selected[0].classify(sites).is_inside
        return CommonDesignResult(True, sites[np.flatnonzero(inside)[0]], -0.05, 1)

    result = clique_compatible_groups(
        regions,
        common_design=finder,
        options=CliqueSearchOptions(
            evaluation_budget=1 if stop == "evaluation-budget" else None,
            cancellation=(lambda: joint_completed) if stop == "cancellation" else None,
        ),
    )
    assert joint_completed
    assert not result.complete
    assert result.stop_reason == reason
    assert result.diagnostics.singleton_fallbacks == 0


def test_clique_evaluation_budget_caps_actual_finder_work_and_reports_unresolved_variants() -> None:
    """A partial cover never fabricates witnesses for work that was not performed.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Unsearched variants remain unresolved when the shared operation budget is exhausted.

    Regression: Prevent finder budget overruns and fabricated witnesses in partial covers.
    """
    observed: list[int] = []

    def finder(regions: Sequence[RegionQuery]) -> CommonDesignResult:
        """Record actual configured function searches while supplying valid interval evidence.

        Parameters
        ----------
        regions : Sequence[RegionQuery]
            Candidate component regions in layout order.

        Returns
        -------
        CommonDesignResult
            Record actual configured function searches while supplying valid interval evidence.

        Notes
        -----
        Unsearched variants remain unresolved when the shared operation budget is exhausted.
        """
        observed.append(len(regions))
        return _intersection_finder(regions)

    result = clique_compatible_groups(
        _family_fixture(),
        common_design=finder,
        options=CliqueSearchOptions(evaluation_budget=1),
    )
    assert len(observed) == 1
    assert not result.complete
    assert set(result.unresolved_variants) == {0, 1, 2}
    assert result.stop_reason == "evaluation-budget"


def test_clique_cancellation_returns_a_truthful_empty_cover() -> None:
    """Cancellation before any search leaves all supplied variants unresolved.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With no admitted search, every supplied variant remains unresolved.

    Regression: Prevent cancellation before search from reporting a completed or fabricated cover.
    """
    result = clique_compatible_groups(
        _family_fixture(), options=CliqueSearchOptions(cancellation=lambda: True)
    )
    assert not result.complete and not result.assignment.groups
    assert set(result.unresolved_variants) == {0, 1, 2}
    assert result.stop_reason == "cancelled"


def test_random_grouping_empty_input_returns_no_groups_or_designs() -> None:
    """An empty variant set yields an empty assignment and no group designs.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Zero variants require an empty assignment and no shared designs.

    Regression: Prevent empty random-grouping input from creating a group or witness.
    """

    empty = random_compatible_groups(())
    assert empty.assignment.groups == ()
    assert empty.designs == ()


def test_random_grouping_samples_small_boxes_in_a_large_domain() -> None:
    """Boxes [0.4, 0.5]^5 and [0.45, 0.55]^5 in the domain [0, 1]^5 form one group.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Samples from the proposal envelope [0.4, 0.55]^5 hit the shared box [0.45, 0.5]^5 with
    probability (1/3)^5, about 41 of the 10,000 default samples. The domain itself would give
    probability 0.05^5, about 3e-7 per sample.

    Regression: Random grouping sampling the entire domain when a tighter proposal envelope exists.
    """
    domain = Box(np.zeros(5), np.ones(5))
    regions = [
        BoundingBoxRegion(domain, Box(np.full(5, 0.40), np.full(5, 0.50))),
        BoundingBoxRegion(domain, Box(np.full(5, 0.45), np.full(5, 0.55))),
    ]
    result = random_compatible_groups(regions, rng=np.random.default_rng(0))
    assert result.complete
    assert result.stop_reason == "completed"
    assert result.assignment.groups == (0, 0)
    assert all(region.classify(result.designs[0][None, :]).is_inside[0] for region in regions)
    np.testing.assert_allclose(result.bounds[0], [np.full(5, 0.45), np.full(5, 0.5)])


def test_random_grouping_forwards_sampler_options() -> None:
    """Custom samplers receive their configured positional options.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A repeated midpoint lies in both identical intervals and makes the supplied marker
    observable.

    Regression: Preserve scoped custom-sampler keyword forwarding and its midpoint witness.
    """

    regions = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([0.0]), np.array([1.0])),
    )
    markers: list[int] = []

    def sampler(
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        number_samples: int,
        rng: np.random.Generator,
        *,
        marker: int,
    ) -> NDArray[np.float64]:
        """Record the supplied marker and repeat the midpoint of the current sampling envelope.

        Parameters
        ----------
        lower : ndarray
            Lower endpoints of the current sampling or optimization box.
        upper : ndarray
            Upper endpoints of the current sampling or optimization box.
        number_samples : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.
        marker : int
            Literal integer marker used to observe scoped option forwarding.

        Returns
        -------
        ndarray
            Record the supplied marker and repeat the midpoint of the current sampling envelope.

        Notes
        -----
        A repeated midpoint lies in both identical intervals and makes the supplied marker
        observable.
        """
        del rng
        markers.append(marker)
        return np.repeat(((lower + upper) / 2.0)[None, :], number_samples, axis=0)

    result = random_compatible_groups(
        regions,
        options=RandomGroupingOptions(number_samples=4, maximum_sampling_attempts=1),
        sampler=sampler,
        sampler_options={"marker": 23},
    )
    assert result.assignment.groups == (0, 0)
    assert markers
    assert set(markers) == {23}
    np.testing.assert_allclose(result.designs, [[0.5]], atol=1e-12)


def test_random_grouping_resolves_frequency_and_score_ties() -> None:
    """Controlled equally frequent patterns use scores to select feasible groups.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Coverage frequency ranks patterns first; membership scores distinguish their observed
    witnesses.

    Regression: Preserve score-based witness selection among equally frequent coverage patterns.
    """

    regions = (
        BoxRegion(np.array([0.0]), np.array([2.0])),
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([1.0]), np.array([2.0])),
    )

    def pattern_sampler(
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        number_samples: int,
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        """Return four fixed envelope fractions to create equally frequent coverage patterns.

        Parameters
        ----------
        lower : ndarray
            Lower endpoints of the current sampling or optimization box.
        upper : ndarray
            Upper endpoints of the current sampling or optimization box.
        number_samples : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.

        Returns
        -------
        ndarray
            Four fixed envelope fractions to create equally frequent coverage patterns.

        Notes
        -----
        Coverage frequency ranks patterns first; membership scores distinguish their observed
        witnesses.
        """
        del rng
        assert number_samples == 4
        fractions = np.array([0.125, 0.25, 0.75, 0.875])[:, None]
        return lower + fractions * (upper - lower)

    grouping = random_compatible_groups(
        regions,
        options=RandomGroupingOptions(number_samples=4, maximum_sampling_attempts=1),
        sampler=pattern_sampler,
    )
    assert grouping.assignment.groups == (0, 0, 1)
    np.testing.assert_allclose(grouping.designs, [[0.5], [1.25]])
    np.testing.assert_allclose(grouping.bounds, [[[0.0], [1.0]], [[1.0], [2.0]]])


@pytest.mark.parametrize("frequent_first", [False, True])
def test_random_pattern_ties_use_frequency_before_best_worst_score(frequent_first: bool) -> None:
    """Equal pattern frequency selects the better -0.5 score; larger frequency keeps priority.

    Parameters
    ----------
    frequent_first : bool
        Whether the first coverage pattern has greater frequency rather than an exact frequency
        tie.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Frequency has priority; equal frequencies then choose the deeper worst-case margin.

    Regression: Prevent better scores from overriding higher pattern frequency.
    """
    regions = [
        AnalyticalRegion(
            Box([0.0], [1.0]), lambda samples: np.maximum(-samples[:, 0], samples[:, 0] - 1)
        ),
        AnalyticalRegion(
            Box([2.0], [3.0]), lambda samples: np.maximum(2 - samples[:, 0], samples[:, 0] - 3)
        ),
    ]
    count = 3 if frequent_first else 2

    def sampler(
        lower: FloatArray, upper: FloatArray, count: int, rng: np.random.Generator
    ) -> FloatArray:
        """Provide asymmetric observed scores, then the remaining interval's midpoint.

        Parameters
        ----------
        lower : ndarray of float
            Lower endpoints of the current sampling or optimization box.
        upper : ndarray of float
            Upper endpoints of the current sampling or optimization box.
        count : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.

        Returns
        -------
        ndarray of float
            At envelope [0, 3], rows [0.9, 0.8, 2.5] when frequent_first is true and [0.9, 2.5]
            otherwise; later envelopes repeat their midpoint.

        Notes
        -----
        Frequency has priority; equal frequencies then choose the deeper worst-case margin.
        """
        if np.allclose(lower, [0.0], atol=1e-12) and np.allclose(upper, [3.0], atol=1e-12):
            return np.array([[0.9], [0.8], [2.5]]) if frequent_first else np.array([[0.9], [2.5]])
        return np.tile((lower + upper) / 2, (count, 1))

    result = random_compatible_groups(
        regions,
        options=RandomGroupingOptions(number_samples=count, maximum_sampling_attempts=1),
        sampler=sampler,
    )
    np.testing.assert_allclose(
        result.designs, [[0.8 if frequent_first else 0.5], [2.5]], atol=1e-12
    )
    assert result.assignment == AssignmentScheme((0, 1))


def test_random_grouping_stops_at_configured_retry_budget() -> None:
    """Unavailable witnesses exhaust the explicitly configured sampling budget.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Repeated outside proposals supply no witness, so the operation must fail after two permitted
    attempts.

    Regression: Prevent unsuccessful random grouping from exceeding its configured retry count.
    """

    retry_calls = 0

    def infeasible_sampler(
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        number_samples: int,
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        """Count a sampling attempt and return zero rows outside the accepted middle interval.

        Parameters
        ----------
        lower : ndarray
            Lower endpoints of the current sampling or optimization box. Ignored by this
            controlled callback.
        upper : ndarray
            Upper endpoints of the current sampling or optimization box. Ignored by this
            controlled callback.
        number_samples : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.

        Returns
        -------
        ndarray
            Count a sampling attempt and return zero rows outside the accepted middle interval.

        Notes
        -----
        Repeated outside proposals supply no witness, so the operation must fail after two
        permitted attempts.
        """
        nonlocal retry_calls
        del lower, upper, rng
        retry_calls += 1
        return np.zeros((number_samples, 1))

    with pytest.raises(RuntimeError, match="did not find"):
        random_compatible_groups(
            (
                AnalyticalRegion(
                    Box(np.array([0.0]), np.array([1.0])),
                    score_function=lambda designs: np.maximum(
                        0.4 - designs[:, 0],
                        designs[:, 0] - 0.6,
                    ),
                ),
            ),
            options=RandomGroupingOptions(
                number_samples=2,
                maximum_sampling_attempts=2,
            ),
            sampler=infeasible_sampler,
        )
    assert retry_calls == 2


def test_random_grouping_rejects_physically_infeasible_samples_before_coverage() -> None:
    """A rejected sample loses every membership, so it cannot form the most-covering group.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Samples 0.2 and 0.8 of the envelope [0, 1] cover [0, 1] and [0.5, 1]. Without constraints,
    0.8 covers both variants. The constraint rejects designs within 0.05 of 0.8, so 0.2 covers
    the first variant alone. The second pass samples 0.6 and 0.9 in [0.5, 1]; their box scores
    tie, so the first row, 0.6, is the witness.

    Regression: Prevent physically rejected designs from winning a coverage comparison.
    """
    regions = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([0.5]), np.array([1.0])),
    )

    def sampler(
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        number_samples: int,
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        """Return fixed fractions 0.2 and 0.8 of the sampling envelope.

        Parameters
        ----------
        lower : ndarray
            Lower endpoints of the current sampling or optimization box.
        upper : ndarray
            Upper endpoints of the current sampling or optimization box.
        number_samples : int
            Requested sample count, a nonnegative integer. Ignored by this controlled callback.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.

        Returns
        -------
        ndarray
            Fixed fractions 0.2 and 0.8 of the sampling envelope.

        Notes
        -----
        Constraint rejection removes every membership before ranking the most-covering pattern.
        """
        return lower + np.array([[0.2], [0.8]]) * (upper - lower)

    settings = RandomGroupingOptions(number_samples=2, maximum_sampling_attempts=1)
    unconstrained = random_compatible_groups(regions, options=settings, sampler=sampler)
    assert unconstrained.assignment.groups == (0, 0)
    constrained = random_compatible_groups(
        regions,
        options=settings,
        sampler=sampler,
        constraint_function=lambda design: np.array([0.05 - abs(design[0] - 0.8)]),
    )
    assert constrained.assignment.groups == (0, 1)
    np.testing.assert_allclose(constrained.designs, [[0.2], [0.6]], atol=1e-12)


def test_random_grouping_checks_physics_only_down_to_the_first_passing_coverage_level() -> None:
    """The physical filter stops at the highest coverage level with a passing sample.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The fixed samples 0.2 and 0.8 of the envelope [0, 1] lie in one and in both regions. The
    constraint accepts 0.8 and returns NaN at 0.2. Sample 0.8 passes at the top coverage level,
    so sample 0.2 cannot become the witness and its NaN residual is never computed.

    Regression: Prevent the physical filter from calling the constraint on rows that cannot
    reach the maximum coverage.
    """
    regions = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([0.5]), np.array([1.0])),
    )
    tested: list[float] = []

    def constraint(design: NDArray[np.float64]) -> NDArray[np.float64]:
        """Record the tested design and return NaN below 0.5, a feasible residual otherwise.

        Parameters
        ----------
        design : ndarray, shape (1,)
            One sampled design row.

        Returns
        -------
        ndarray, shape (1,)
            NaN for a design below 0.5, otherwise ``-1``.
        """
        tested.append(float(design[0]))
        return np.array([np.nan if design[0] < 0.5 else -1.0])

    result = random_compatible_groups(
        regions,
        options=RandomGroupingOptions(number_samples=2, maximum_sampling_attempts=1),
        sampler=lambda lower, upper, count, rng: lower + np.array([[0.2], [0.8]]) * (upper - lower),
        constraint_function=constraint,
    )
    assert result.assignment.groups == (0, 0)
    np.testing.assert_allclose(result.designs, [[0.8]], atol=1e-12)
    assert tested == [0.8]


@pytest.mark.parametrize(("ranking", "expected"), [("worst-case", 0.2), ("cumulative", 0.8)])
def test_random_grouping_ranks_the_witness_by_the_selected_rule(
    ranking: str, expected: float
) -> None:
    """Both samples cover both regions; the ranking rule selects the witness.

    Parameters
    ----------
    ranking : str
        Witness-ranking rule: worst-case margin or cumulative margin.
    expected : float
        Independently specified result for the selected case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The region scores are [-0.2, -0.2] at 0.2 and [-0.1, -0.9] at 0.8: worst-case ranking
    selects 0.2 and cumulative ranking selects 0.8.

    Regression: Prevent random grouping from ignoring the requested witness ranking policy.
    """
    result = random_compatible_groups(
        _margin_regions(),
        options=RandomGroupingOptions(number_samples=2, maximum_sampling_attempts=1),
        sampler=lambda lower, upper, count, rng: np.array([[0.2], [0.8]]),
        sample_ranking=ranking,  # type: ignore[arg-type]
    )
    assert result.assignment.groups == (0, 0)
    np.testing.assert_allclose(result.designs, [[expected]], atol=1e-12)


@pytest.mark.parametrize("batch_kind", ["numeric", "object", "list"])
def test_oversized_sampler_is_rejected_before_region_classification(batch_kind: str) -> None:
    """Reject oversized batches before library conversion or region classification.

    Parameters
    ----------
    batch_kind : str
        Oversized raw sampler representation: numeric array, object array, or nested list.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Raw batch shape is checked before conversion because even conversion can execute caller
    code.

    Regression: Oversized sampler batches reaching numeric conversion or region callbacks.
    """

    class UnconvertedValue:
        """Fail if invalid batch objects reach library-owned numeric conversion."""

        def __float__(self) -> Never:
            """An oversized batch must be rejected before numeric conversion.

            No explicit arguments.

            Returns
            -------
            Never
                No normal return; this controlled failure always raises the exception described
                below.

            Raises
            ------
            pytest.fail.Exception
                Always raised when this deliberately failing callback is invoked.

            Notes
            -----
            Raw batch shape is checked before conversion because even conversion can execute
            caller code.
            """
            pytest.fail("oversized sampler reached numeric conversion")

    batch = (
        np.full((10, 1), UnconvertedValue(), dtype=object)
        if batch_kind == "object"
        else [[0.25]] * 10
        if batch_kind == "list"
        else np.full((10, 1), 0.25)
    )

    class UnqueriedRegion(ThresholdRegion):
        """Fail if oversized rows cross the sampler validation boundary."""

        def classify(self, samples: FloatArray) -> Never:
            """An invalid sampler batch must not reach native region classification.

            Parameters
            ----------
            samples : ndarray of float
                Finite real design matrix with one row per sample and one column per coordinate.
                Ignored by this controlled callback.

            Returns
            -------
            Never
                No normal return; this controlled failure always raises the exception described
                below.

            Raises
            ------
            pytest.fail.Exception
                Always raised when this deliberately failing callback is invoked.

            Notes
            -----
            Raw batch shape is checked before conversion because even conversion can execute
            caller code.
            """
            pytest.fail("oversized sampler reached region classification")

    with pytest.raises(ValueError, match="number_samples"):
        random_compatible_groups(
            [UnqueriedRegion(1.0)],
            options=RandomGroupingOptions(number_samples=1),
            sampler=lambda lower, upper, count, rng: batch,
        )


def test_inner_cancellation_ends_the_grouping_as_cancelled() -> None:
    """A cancelled inner search stops the grouping; it is not evidence about a subset.

    No inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Without this rule, every cancelled search is a miss, and the singleton error follows.

    Regression: Prevents a cancelled search from reaching the grouping as a search miss.
    """
    region = AnalyticalRegion(Box([0.0], [1.0]))
    result = clique_compatible_groups(
        (region, region), common_design=CommonDesignOptions(cancellation=lambda: True)
    )
    assert result.stop_reason == "cancelled"
    assert result.unresolved_variants == (0, 1)


def test_classification_outside_a_declared_membership_box_raises() -> None:
    """A region that accepts a row outside its declared membership box fails at once.

    No inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a false certificate from causing a false emptiness claim.
    """

    @dataclass(frozen=True, slots=True, eq=False)
    class FalseCertificateRegion(AnalyticalRegion):
        """Analytical region whose declared box excludes rows that it accepts."""

        @property
        def membership_box(self) -> Box:
            """Return a box that excludes accepted rows.

            No call-time inputs.

            Returns
            -------
            Box
                The false certificate ``[0, 0.1]``.
            """
            return Box([0.0], [0.1])

    region = FalseCertificateRegion(
        Box([0.0], [1.0]), lambda points: points[:, 0] - 1.0, consider_sampling_box=False
    )
    with pytest.raises(ValueError, match="membership_box"):
        find_common_design(
            (region,),
            CommonDesignOptions(known_designs=np.array([[0.5]]), check_score_optimization=False),
        )


def test_non_finite_proposal_records_invalid_design_and_keeps_the_start() -> None:
    """A NaN proposal is a rejection reason, and the verified start survives.

    No inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents NaN from passing both bound comparisons and reaching ``classify``.
    """

    def nan_optimizer(
        objective: object,
        initial_design: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        inequality: object,
        equality: object,
    ) -> SubproblemResult:
        """Propose a design of NaN entries.

        Parameters
        ----------
        objective, inequality, equality : object
            Solver inputs; unused.
        initial_design : FloatArray
            Start design; gives the width.
        lower, upper : FloatArray
            Bounds; unused.

        Returns
        -------
        SubproblemResult
            Result with the NaN design.
        """
        del objective, lower, upper, inequality, equality
        return SubproblemResult(np.full(initial_design.shape, np.nan), np.inf)

    result = find_common_design(
        (AnalyticalRegion(Box([0.0], [1.0])),),
        CommonDesignOptions(score_optimizer=nan_optimizer),
    )
    assert result.feasible
    assert result.evidence is not None
    assert result.evidence.candidate is not None
    assert result.evidence.candidate.rejection_reason == "invalid-design"
    assert result.reason == "score-search-start"


_UNIT_SQUARE = Box([0.0, 0.0], [1.0, 1.0])
_NO_NUMERICAL_SEARCH = CommonDesignOptions(
    check_existing_samples=False, check_score_optimization=False
)


def _half_plane(anchor: list[float], normal: list[float]) -> PlanarRegion:
    """Return the unit square cut by one plane through ``anchor`` with an inward ``normal``.

    Parameters
    ----------
    anchor : list[float]
        Point on the plane, two coordinates.
    normal : list[float]
        Inward normal, two coordinates; the region keeps ``(x - anchor) @ normal >= 0``.

    Returns
    -------
    PlanarRegion
        Planar region with unit normalization.
    """
    return PlanarRegion(_UNIT_SQUARE, (PlanarCut(anchor, normal, [1.0, 1.0]),))


def test_thin_common_region_is_found_feasible() -> None:
    """The linear program finds a verified witness in a thin overlap without samples.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The regions keep ``x + y <= 1.001`` and ``x + y >= 0.999``: a band of width about 0.0014
    with no retained sample. With the sample check and the score search off, only the linear
    program can decide. Its Chebyshev center lies inside both regions; without the program the
    search is a miss.

    Regression: Prevent a thin overlap from staying unresolved when its regions are planar.
    """
    regions = (_half_plane([1.001, 0.0], [-1.0, -1.0]), _half_plane([0.999, 0.0], [1.0, 1.0]))
    result = find_common_design(regions, _NO_NUMERICAL_SEARCH)
    assert result.feasible and result.reason == "linear-program"
    assert result.design is not None
    assert all(region.classify(result.design[None, :]).is_inside[0] for region in regions)
    assert result.linear_program is not None and result.linear_program.decision == "interior"
    without = find_common_design(
        regions,
        CommonDesignOptions(
            check_existing_samples=False,
            check_score_optimization=False,
            check_with_linear_program=False,
        ),
    )
    assert without.outcome is SearchOutcome.SEARCH_MISS


def test_early_linear_program_certifies_without_the_score_search() -> None:
    """The early test certifies an empty pair with the outcome of the default order, unsearched.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents ``linear_program_before_score_search`` from changing a certified
    outcome, and prevents it from running the score search before a certificate.

    The half-planes ``x + y >= 1.2`` and ``x + y <= 0.8`` share the unit square as their box
    but no design. Without samples, the default order runs the score search first and then
    certifies emptiness. The early test certifies at once: same outcome, reason, and
    decision, but no score-search evidence and fewer scored rows.
    """
    regions = (_half_plane([0.6, 0.6], [1.0, 1.0]), _half_plane([0.4, 0.4], [-1.0, -1.0]))
    default, early = (
        find_common_design(
            regions,
            CommonDesignOptions(
                check_existing_samples=False, linear_program_before_score_search=flag
            ),
        )
        for flag in (False, True)
    )
    for result in (default, early):
        assert result.outcome is SearchOutcome.CERTIFIED_INFEASIBLE
        assert result.reason == "linear-program-certificate"
        assert result.linear_program is not None and result.linear_program.decision == "empty"
    assert default.evidence is not None and early.evidence is None
    assert early.evaluations == 0 < default.evaluations


def test_accepted_linear_program_witness_replaces_the_score_search() -> None:
    """With the opt-in acceptance, the verified Chebyshev center is the witness.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents ``accept_linear_program_witness`` from returning an unverified
    center or from running without the early test.

    The half-planes ``x + y >= 0.8`` and ``x + y <= 1.2`` overlap in a band with no retained
    sample. The default score search finds its own witness; the accepted center lies inside
    both regions and carries the reason ``"linear-program"``.
    """
    regions = (_half_plane([0.4, 0.4], [1.0, 1.0]), _half_plane([0.6, 0.6], [-1.0, -1.0]))
    accepted = find_common_design(
        regions,
        CommonDesignOptions(
            check_existing_samples=False,
            linear_program_before_score_search=True,
            accept_linear_program_witness=True,
        ),
    )
    default = find_common_design(regions, CommonDesignOptions(check_existing_samples=False))
    assert default.feasible and default.reason.startswith("score-search")
    assert accepted.feasible and accepted.reason == "linear-program"
    assert accepted.design is not None and accepted.evidence is None
    assert all(region.classify(accepted.design[None, :]).is_inside[0] for region in regions)
    with pytest.raises(ValueError, match="requires linear_program_before_score_search"):
        CommonDesignOptions(accept_linear_program_witness=True)


def test_only_disjoint_regions_are_certified_infeasible() -> None:
    """A checked certificate proves disjoint planar regions empty, but never touching ones.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    ``x + y <= 0.4`` and ``x + y >= 0.6`` share the unit-square bounds, so the bounds prove
    nothing, but the planes exclude each other with a gap: the certificate proves emptiness,
    also with the default numerical search on. Caller rows ``x <= -0.5`` of the physical
    constraint exclude the whole square, so they prove emptiness of overlapping regions too.
    ``x + y <= 0.5`` and ``x + y >= 0.5`` share the line ``x + y = 0.5``, which has no volume:
    the program cannot decide it (``s = 0``), and the result must not be a certified emptiness.
    Its minimax point lies on that line, and both regions accept the points of the line, so the
    check of the undecided point makes it the witness.

    Regression: Prevent a missing proof for separated regions and a false proof for touching
    regions.
    """
    disjoint = (_half_plane([0.4, 0.0], [-1.0, -1.0]), _half_plane([0.6, 0.0], [1.0, 1.0]))
    result = find_common_design(disjoint)
    assert result.outcome is SearchOutcome.CERTIFIED_INFEASIBLE
    assert result.reason == "linear-program-certificate"
    assert result.linear_program is not None
    assert result.linear_program.certificate_residual is not None
    assert result.linear_program.certificate_residual < 0.0
    overlapping = (_half_plane([1.0, 0.0], [-1.0, -1.0]), _half_plane([0.0, 0.0], [1.0, 1.0]))
    excluded = find_common_design(
        overlapping,
        CommonDesignOptions(
            check_existing_samples=False,
            check_score_optimization=False,
            physical_linear_inequalities=(np.array([[1.0, 0.0]]), np.array([-0.5])),
        ),
    )
    assert excluded.outcome is SearchOutcome.CERTIFIED_INFEASIBLE
    touching = (_half_plane([0.5, 0.0], [-1.0, -1.0]), _half_plane([0.5, 0.0], [1.0, 1.0]))
    undecided = find_common_design(touching, _NO_NUMERICAL_SEARCH)
    assert undecided.outcome is SearchOutcome.FEASIBLE
    assert undecided.reason == "linear-program"
    assert undecided.linear_program is not None
    assert undecided.linear_program.decision == "undecided"
    assert undecided.design is not None
    np.testing.assert_allclose(np.sum(undecided.design), 0.5, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(
    ("constraint", "outcome", "reason"),
    [
        (
            lambda x: np.array([x[0] - 0.4, 0.4 + 5e-7 - x[0]]),
            SearchOutcome.FEASIBLE,
            "linear-program",
        ),
        (lambda x: np.array([1.0]), SearchOutcome.SEARCH_MISS, "score-search-disabled"),
    ],
)
def test_common_design_checks_the_point_of_an_undecided_linear_program(
    constraint: Callable[[FloatArray], FloatArray],
    outcome: SearchOutcome,
    reason: str,
) -> None:
    """The minimax point of an undecided test becomes the witness only when it passes the check.

    Parameters
    ----------
    constraint : Callable[[FloatArray], FloatArray]
        Physical inequality residuals of one design.
    outcome : SearchOutcome
        Expected outcome of the search.
    reason : str
        Expected reason of the result.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The caller rows ``x0 <= 0.4`` and ``x0 >= 0.4 + 5e-7`` exclude each other by ``5e-7``,
    below the allowance ``feasibility_tolerance = 1e-6``, so the test is undecided. Its minimax
    point is ``0.4 + 2.5e-7``. (a) The physical constraint is the pair of rows itself: both
    residuals are ``2.5e-7 <= 1e-6`` at that point, so it is a physically feasible witness.
    (b) The physical constraint rejects every design, so the point fails the check, and the
    search miss stands with the test evidence.

    Regression: The point of an undecided test is ignored, or a point that fails the check
    becomes a witness.
    """
    box = Box([0.0], [1.0])
    result = find_common_design(
        [BoundingBoxRegion(box, box)],
        CommonDesignOptions(
            check_existing_samples=False,
            check_score_optimization=False,
            constraint_function=constraint,
            feasibility_tolerance=1e-6,
            physical_linear_inequalities=(
                np.array([[1.0], [-1.0]]),
                np.array([0.4, -(0.4 + 5e-7)]),
            ),
        ),
    )
    assert result.outcome is outcome and result.reason == reason
    assert result.linear_program is not None
    assert result.linear_program.decision == "undecided"
    if outcome is SearchOutcome.FEASIBLE:
        assert result.design is not None
        np.testing.assert_allclose(result.design, [0.4 + 2.5e-7], rtol=0.0, atol=1e-9)


def test_extreme_row_coefficients_give_no_false_decision() -> None:
    """Rows with extreme coefficients give a verified witness, not a false emptiness.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    A normalization of ``1e-150`` makes the cut direction ``1e150`` times its normal, and a
    normalization of ``1e150`` makes it ``1e-150`` times. The regions keep ``x >= 0.3`` and
    ``x <= 0.7``, which overlap. Each row is scaled by its largest coefficient before its norm,
    so no square overflows or underflows, and the decision is a verified witness. A caller row
    ``1e-320 * x <= 1`` has a normalized right-hand side beyond float64, so the program has no
    float64 form: the decision is undecided, and the search does not raise.

    Regression: Prevent overflow or underflow in the row normalization from deciding a group or
    from raising an error.
    """
    regions = (
        PlanarRegion(_UNIT_SQUARE, (PlanarCut([0.3, 0.0], [1.0, 0.0], [1e-150, 1e-150]),)),
        PlanarRegion(_UNIT_SQUARE, (PlanarCut([0.7, 0.0], [-1.0, 0.0], [1e150, 1e150]),)),
    )
    result = find_common_design(regions, _NO_NUMERICAL_SEARCH)
    assert result.outcome is SearchOutcome.FEASIBLE
    assert result.design is not None
    assert 0.3 <= result.design[0] <= 0.7
    tiny_row = find_common_design(
        regions,
        CommonDesignOptions(
            check_existing_samples=False,
            check_score_optimization=False,
            physical_linear_inequalities=(np.array([[1e-320, 0.0]]), np.array([1.0])),
        ),
    )
    assert tiny_row.outcome is not SearchOutcome.CERTIFIED_INFEASIBLE
    assert tiny_row.linear_program is not None
    assert tiny_row.linear_program.decision == "undecided"


def test_unsupported_region_class_skips_the_linear_program() -> None:
    """A region without a linear membership description makes the program not applicable.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    A corner-removal region removes an open orthant, a nonconvex membership that one linear
    program cannot describe. The search then stays a miss with the decision
    ``"not-applicable"``.

    Regression: Prevent the program from deciding a group from an incomplete description.
    """
    corner = CornerRemovalRegion(_UNIT_SQUARE, (CornerCut([0.5, 0.5], [True, True]),))
    planar = _half_plane([0.4, 0.0], [-1.0, -1.0])
    result = find_common_design((corner, planar), _NO_NUMERICAL_SEARCH)
    assert result.outcome is SearchOutcome.SEARCH_MISS
    assert result.linear_program is not None
    assert result.linear_program.decision == "not-applicable"


def _unit_interval_test(
    dimension: int,
    *,
    inequalities: tuple[list[list[float]], list[float]] | None = None,
    equalities: tuple[list[list[float]], list[float]] | None = None,
    feasibility_tolerance: float = 1e-6,
) -> PolyhedralIntersection:
    """Run the linear-program test of one box region on the unit box with caller rows.

    Parameters
    ----------
    dimension : int
        Number of design variables; the region domain and box are ``[0, 1]**dimension``.
    inequalities, equalities : tuple[list[list[float]], list[float]] | None
        Caller rows ``(A, b)`` of ``A @ x <= b`` and ``(E, e)`` of ``E @ x = e``.
    feasibility_tolerance : float, default=1e-6
        Allowance of the caller rows.

    Returns
    -------
    PolyhedralIntersection
        Decision and evidence of the test.
    """
    box = Box(np.zeros(dimension), np.ones(dimension))
    return polyhedral_intersection(
        [BoundingBoxRegion(box, box)],
        np.zeros(dimension),
        np.ones(dimension),
        physical_inequalities=None
        if inequalities is None
        else (np.asarray(inequalities[0]), np.asarray(inequalities[1])),
        physical_equalities=None
        if equalities is None
        else (np.asarray(equalities[0]), np.asarray(equalities[1])),
        feasibility_tolerance=feasibility_tolerance,
    )


def test_linear_program_accepts_caller_equality_rows() -> None:
    """Caller equality rows hold exactly in the program and enter the emptiness certificate.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    A. In ``[0, 1]**2`` with ``x0 + x1 = 0.5``, the point of the line farthest from the box faces
    is ``[0.25, 0.25]``, at distance ``0.25``: ``s = -0.25`` and the decision is interior.
    B. In ``[0, 1]`` with ``x0 <= 0.1`` and ``x0 = 0.6``, the equality fixes ``x0 = 0.6``, which
    violates the inequality by ``0.5``: ``s = 0.5``. The multipliers ``y = 1`` and ``z = -1``
    give ``g = 0`` and ``R = 0.1 - 0.6`` plus the allowances, so the certificate residual is
    about ``-0.5`` and proves emptiness. The minimax point is ``[0.6]``.
    C. ``x0 = 3`` has no solution in ``[0, 1]``: the program is infeasible, so the decision is
    undecided without a point.

    Regression: Equality rows are ignored, their multipliers are missing from the certificate,
    or an infeasible program is reported as empty.
    """
    interior = _unit_interval_test(2, equalities=([[1.0, 1.0]], [0.5]))
    assert interior.decision == "interior" and interior.equality_count == 1
    assert interior.point is not None and interior.largest_normalized_residual is not None
    np.testing.assert_allclose(interior.point, [0.25, 0.25], rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(interior.largest_normalized_residual, -0.25, rtol=0.0, atol=1e-9)
    empty = _unit_interval_test(1, inequalities=([[1.0]], [0.1]), equalities=([[1.0]], [0.6]))
    assert empty.decision == "empty" and empty.point is None
    assert empty.minimax_point is not None and empty.largest_normalized_residual is not None
    np.testing.assert_allclose(empty.minimax_point, [0.6], rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(empty.largest_normalized_residual, 0.5, rtol=0.0, atol=1e-9)
    assert empty.certificate_residual is not None
    np.testing.assert_allclose(empty.certificate_residual, -0.5, rtol=0.0, atol=1e-5)
    infeasible = _unit_interval_test(1, equalities=([[1.0]], [3.0]))
    assert infeasible.decision == "undecided"
    assert infeasible.point is None and infeasible.minimax_point is None
    with pytest.raises(ValueError, match="physical equality rows must have shape"):
        _unit_interval_test(1, equalities=([[1.0, 1.0]], [0.5]))


def test_caller_rows_receive_the_feasibility_allowance() -> None:
    """A gap below the caller-row allowance is undecided; the same gap without it is empty.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Case D: ``x0 <= 0.4`` and ``x0 >= 0.4 + 5e-7`` exclude each other by ``5e-7``. The minimax
    point is the middle of the gap, ``0.4 + 2.5e-7``, with ``s = 2.5e-7``. The physical check
    accepts a residual up to ``feasibility_tolerance``, so with ``1e-6`` that point is a
    physically feasible design, and no certificate may exclude it. With ``0`` the rows have only
    their rounding allowance, and the certificate proves emptiness.

    Regression: A certificate excludes a design that the physical check accepts within the
    tolerance.
    """
    rows = ([[1.0], [-1.0]], [0.4, -(0.4 + 5e-7)])
    allowed = _unit_interval_test(1, inequalities=rows)
    exact = _unit_interval_test(1, inequalities=rows, feasibility_tolerance=0.0)
    assert allowed.decision == "undecided" and exact.decision == "empty"
    for test in (allowed, exact):
        assert test.minimax_point is not None and test.largest_normalized_residual is not None
        np.testing.assert_allclose(test.minimax_point, [0.4 + 2.5e-7], rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(test.largest_normalized_residual, 2.5e-7, rtol=0.0, atol=1e-9)
    assert allowed.certificate_residual is not None and allowed.certificate_residual >= 0.0
    assert exact.certificate_residual is not None and exact.certificate_residual < 0.0


def test_linear_program_reports_the_minimax_point_of_empty_and_undecided_tests() -> None:
    """The program point is kept as evidence of empty and undecided tests, not as a witness.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Case E: ``x0 <= 0.2`` and ``x0 >= 0.6`` violate each other by ``0.4``; the point of smallest
    largest residual is the middle ``0.4`` with ``s = 0.2``, and the certificate proves
    emptiness. Case F: ``x0 <= 0.4`` and ``x0 >= 0.4`` touch at ``0.4``, so ``s = 0`` and the test
    cannot decide. In both cases ``point``, the Chebyshev center of an interior test, stays
    ``None``.

    Regression: The diagnostic point is dropped, or it is reported as an interior center.
    """
    empty = _unit_interval_test(1, inequalities=([[1.0], [-1.0]], [0.2, -0.6]))
    touching = _unit_interval_test(1, inequalities=([[1.0], [-1.0]], [0.4, -0.4]))
    assert empty.decision == "empty" and touching.decision == "undecided"
    for test, residual in ((empty, 0.2), (touching, 0.0)):
        assert test.point is None
        assert test.minimax_point is not None and test.largest_normalized_residual is not None
        np.testing.assert_allclose(test.minimax_point, [0.4], rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(test.largest_normalized_residual, residual, rtol=0.0, atol=1e-9)


def test_linear_program_evidence_reports_the_status_name() -> None:
    """The intersection evidence stores the status name of its LP solve, not a SciPy integer.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    On the unit square, ``x + y >= 0.8`` and ``x + y <= 1.2`` share a band, so the program
    finds an interior Chebyshev center and reports ``"optimal"``. A bounding-box region alone
    gives no row, so no program runs and ``solver_status`` is ``None``.

    Regression: The SciPy ``linprog`` integer reaches the record again, or the DesignOptPy
    status name differs from the DesignOptRs name.
    """
    planar = (_half_plane([0.4, 0.4], [1.0, 1.0]), _half_plane([0.6, 0.6], [-1.0, -1.0]))
    interior = polyhedral_intersection(planar, np.zeros(2), np.ones(2))
    assert interior.decision == "interior"
    assert interior.solver_status == "optimal"
    no_program = polyhedral_intersection(
        [BoundingBoxRegion(_UNIT_SQUARE, _UNIT_SQUARE)], np.zeros(2), np.ones(2)
    )
    assert no_program.row_count == 0
    assert no_program.solver_status is None


# Two interval regions of the domain [0, 4] with the common bounds [1, 2], for the linear rows.
_LINEAR_ROW_DOMAIN = Box([0.0], [4.0])
_LINEAR_ROW_REGIONS = (
    BoundingBoxRegion(_LINEAR_ROW_DOMAIN, Box([0.0], [2.0])),
    BoundingBoxRegion(_LINEAR_ROW_DOMAIN, Box([1.0], [3.0])),
)


@pytest.mark.parametrize(
    ("settings", "design", "reason", "member_rows"),
    [
        pytest.param(
            {"known_designs": [[1.5], [1.2], [2.5]], "linear_inequalities": ([[1.0]], [1.3])},
            [1.2],
            "existing-design",
            1,
            id="L1-inequality",
        ),
        pytest.param(
            {"known_designs": [[1.5], [1.2]], "linear_equalities": ([[1.0]], [1.2000005])},
            [1.2],
            "existing-design",
            1,
            id="L2-equality-within-the-allowance",
        ),
        pytest.param(
            {
                "known_designs": [[1.5], [1.2]],
                "linear_equalities": ([[1.0]], [1.2000005]),
                "feasibility_tolerance": 0.0,
            },
            [1.5],
            "score-search-disabled",
            0,
            id="L3-equality-without-the-allowance",
        ),
    ],
)
def test_common_design_linear_rows_qualify_retained_designs(
    settings: dict[str, object], design: list[float], reason: str, member_rows: int
) -> None:
    """Linear rows decide which known designs become the retained witness.

    Parameters
    ----------
    settings : dict[str, object]
        Known designs, linear rows, and an optional tolerance of the case.
    design : list[float]
        Expected witness (feasible cases) or diagnostic row (the miss).
    reason : str
        Expected reason of the result.
    member_rows : int
        Expected ``pooled_member_rows``: the pooled rows that pass bounds, membership, and the
        linear rows.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The common bounds are ``[1, 2]``, so ``2.5`` fails the bounds. Without rows the search
    selects ``1.5``, the deepest row. The row ``x <= 1.3`` rejects ``1.5``, so ``1.2`` is the
    only member row. The equality ``x = 1.2000005`` leaves ``1.2`` the residual ``5e-7``, which
    the default allowance ``1e-6`` accepts and the allowance ``0`` rejects; the miss then keeps
    the first pooled row as its diagnostic row. The score search and the linear program are
    off. These are cases L1 to L3 of the reference vector
    ``G342-common-design-linear-rows.json``.

    Regression: linear rows ignored by the retained-row step, or applied without the
    allowance.
    """
    result = find_common_design(
        _LINEAR_ROW_REGIONS,
        CommonDesignOptions(
            check_existing_samples=False,
            check_score_optimization=False,
            check_with_linear_program=False,
            **settings,  # type: ignore[arg-type]
        ),
    )
    assert result.feasible is (reason == "existing-design")
    assert result.reason == reason
    assert result.design is not None
    np.testing.assert_array_equal(result.design, design)
    assert result.pooled_rows == len(settings["known_designs"])  # type: ignore[arg-type]
    assert result.pooled_member_rows == member_rows


@pytest.mark.parametrize(
    ("settings", "outcome", "reason", "design"),
    [
        pytest.param(
            {"linear_inequalities": ([[1.0]], [0.5])},
            SearchOutcome.CERTIFIED_INFEASIBLE,
            "linear-program-certificate",
            None,
            id="L4-certificate",
        ),
        pytest.param(
            {"linear_inequalities": ([[1.0]], [1.25])},
            SearchOutcome.FEASIBLE,
            "linear-program",
            [1.125],
            id="L5-inequality-witness",
        ),
        pytest.param(
            {"linear_equalities": ([[1.0]], [1.2])},
            SearchOutcome.FEASIBLE,
            "linear-program",
            [1.2],
            id="L6-equality-witness",
        ),
    ],
)
def test_common_design_linear_rows_reach_the_linear_program(
    settings: dict[str, object],
    outcome: SearchOutcome,
    reason: str,
    design: list[float] | None,
) -> None:
    """The linear-program test proves emptiness and centers its witness with the linear rows.

    Parameters
    ----------
    settings : dict[str, object]
        Linear rows of the case.
    outcome : SearchOutcome
        Expected outcome.
    reason : str
        Expected reason.
    design : list[float] | None
        Expected witness, or ``None`` for the certificate.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The common bounds are ``[1, 2]``. The row ``x <= 0.5`` excludes the whole box, so the
    Farkas certificate proves emptiness. The row ``x <= 1.25`` leaves ``[1, 1.25]``, whose
    Chebyshev center is ``1.125``. The equality ``x = 1.2`` leaves one point. No known design
    and no score search take part, so only the linear program can decide. These are cases L4
    to L6 of the reference vector ``G342-common-design-linear-rows.json``.

    Regression: the certificate or the witness check ignores the linear rows.
    """
    result = find_common_design(
        _LINEAR_ROW_REGIONS,
        CommonDesignOptions(
            check_existing_samples=False,
            check_score_optimization=False,
            **settings,  # type: ignore[arg-type]
        ),
    )
    assert result.outcome is outcome
    assert result.reason == reason
    if design is None:
        assert result.design is None
    else:
        assert result.design is not None
        np.testing.assert_allclose(result.design, design, rtol=0.0, atol=1e-9)


def test_score_search_respects_and_reports_linear_rows() -> None:
    """The score search sees the linear rows, and its checks report them with their residuals.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Without known designs the start is the bound midpoint ``1.5``. The row ``x <= 1.1``
    rejects it with the residual ``0.4`` (reason ``"linear-inequality"``), and the solver moves
    to ``[1, 1.1]``. The row ``max * x <= -max`` overflows to ``+inf`` at every design of
    ``[1, 2]``: the solver receives the placeholder ``+1`` and raises nothing, and the checks
    reject both points with ``"nonfinite-linear-residual"``, so the search is a miss. The
    linear program is off. These are cases L7 and L8 of the specification.

    Regression: the solver does not see the rows, the start passes a violated row, or an
    overflowing residual raises or certifies a point.
    """
    options = CommonDesignOptions(check_existing_samples=False, check_with_linear_program=False)
    found = find_common_design(
        _LINEAR_ROW_REGIONS, replace(options, linear_inequalities=([[1.0]], [1.1]))
    )
    assert found.feasible
    assert found.reason == "score-search-proposal"
    assert found.design is not None
    assert 1.0 <= found.design[0] <= 1.1 + 1e-6
    assert found.evidence is not None
    assert found.evidence.incumbent.rejection_reason == "linear-inequality"
    assert found.evidence.incumbent.linear_inequality is not None
    np.testing.assert_allclose(found.evidence.incumbent.linear_inequality, [0.4], atol=1e-12)
    assert found.evidence.incumbent.linear_equality is None
    huge = sys.float_info.max
    missed = find_common_design(
        _LINEAR_ROW_REGIONS, replace(options, linear_inequalities=([[huge]], [-huge]))
    )
    assert missed.search_miss
    assert missed.reason == "score-search-miss"
    assert missed.evidence is not None
    assert missed.evidence.incumbent.rejection_reason == "nonfinite-linear-residual"
    assert missed.evidence.incumbent.linear_inequality is not None
    np.testing.assert_array_equal(missed.evidence.incumbent.linear_inequality, [np.inf])


def test_linear_rows_must_match_the_region_width() -> None:
    """Linear rows with another column count than the regions raise before any search step.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The regions have one coordinate and the row has two columns. The check runs before the
    bound intersection, so it does not depend on the regions overlapping.

    Regression: a row of the wrong width reaches the solver or the linear program.
    """
    with pytest.raises(ValueError, match="one column per design variable"):
        find_common_design(
            _LINEAR_ROW_REGIONS,
            CommonDesignOptions(linear_inequalities=([[1.0, 2.0]], [1.0])),
        )
