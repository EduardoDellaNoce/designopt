# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test common-design search, its linear-program test, and product-family grouping."""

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
        """Return the box as the declared domain."""
        return Box(self.lower_bounds, self.upper_bounds)

    @property
    def membership_box(self) -> Box:
        """Return the box; classify accepts no design outside it."""
        return self.bounds

    def classify(self, designs: NDArray[np.float64]) -> RegionClassification:
        """Classify designs against the closed box."""
        return RegionClassification(*self.bounds.classify(designs))


def interval_score(
    designs: NDArray[np.float64],
    feasible_lower: float,
    feasible_upper: float,
) -> NDArray[np.float64]:
    """Return ``max(lower - x, x - upper)``, nonpositive exactly in the closed interval."""

    return np.maximum(feasible_lower - designs[:, 0], designs[:, 0] - feasible_upper)


def analytical_interval_region(
    lower_bounds: NDArray[np.float64],
    upper_bounds: NDArray[np.float64],
    feasible_lower: float,
    feasible_upper: float,
    definition_samples: NDArray[np.float64],
) -> AnalyticalRegion:
    """Build an analytical interval; nonempty ``definition_samples`` are retained inside rows."""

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
        """Set the score scale independently of the membership boundary."""
        self.bounds = Box([0.0], [1.0])
        self.membership_box = self.bounds
        self.scale = scale

    def classify(self, samples: FloatArray) -> RegionClassification:
        """Return membership ``x <= 0.5`` and the signed distance times the scale."""
        inside = (samples[:, 0] >= 0.0) & (samples[:, 0] <= 0.5)
        return RegionClassification(inside, (samples[:, 0] - 0.5) * self.scale)


@dataclass(frozen=True)
class PhysicalInterval:
    """Reject x above .8 independently of the satisfying performance ranking score."""

    @property
    def bounds(self) -> Box:
        """Return the domain ``[0, 1]``."""
        return Box([0.0], [1.0])

    @property
    def membership_box(self) -> Box:
        """Return the domain, which contains the accepted interval ``[0, 0.8]``."""
        return self.bounds

    def classify(self, designs: FloatArray) -> RegionClassification:
        """Return membership ``x <= 0.8`` and the satisfying score ``-1`` for every row."""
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
    """Check that the solver callbacks are finite at 0.9, then propose 0.9 with a false cost."""
    proposal = np.full_like(initial, 0.9)
    assert np.isfinite(objective(proposal))
    if constraint is not None:
        assert np.all(np.isfinite(constraint(proposal)))
    return SubproblemResult(proposal, -100.0)


def _margin_regions() -> list[AnalyticalRegion]:
    """Return two regions with scores ``[-0.2, -0.2]`` below 0.5 and ``[-0.1, -0.9]`` above."""
    # Worst-case ranking prefers 0.2: its tightest margin 0.2 exceeds 0.1. Cumulative ranking
    # prefers 0.8: its geometric-mean margin sqrt(0.1 * 0.9) = 0.3 exceeds 0.2.
    return [
        AnalyticalRegion(
            Box([0.0], [1.0]),
            score_function=lambda points, far=far: np.where(points[:, 0] < 0.5, -0.2, far),
            consider_sampling_box=False,
        )
        for far in (-0.1, -0.9)
    ]


def _family_fixture() -> list[BoundingBoxRegion]:
    """Return the intervals ``[0, 0.2]``, ``[0.6, 1]``, and ``[0.7, 1]`` in variant order."""
    domain = Box([0], [1])
    return [
        BoundingBoxRegion(domain, Box([0], [0.2])),
        BoundingBoxRegion(domain, Box([0.6], [1])),
        BoundingBoxRegion(domain, Box([0.7], [1])),
    ]


def _intersection_finder(regions: Sequence[CandidateRegion]) -> CommonDesignResult:
    """Return the midpoint of the exact interval intersection, or an unresolved miss."""
    lower = max(region.sampling_box.lower[0] for region in regions)
    upper = min(region.sampling_box.upper[0] for region in regions)
    if lower > upper:
        return CommonDesignResult(False, None, np.inf, 0)
    return CommonDesignResult(True, np.array([(lower + upper) / 2]), -1, 1)


@pytest.fixture
def singleton_witness_problem() -> tuple[
    tuple[BoundingBoxRegion, ...], Callable[[Sequence[CandidateRegion]], CommonDesignResult]
]:
    """Supply three unit intervals and a finder that witnesses only singleton queries."""
    regions = tuple(BoundingBoxRegion(Box([0.0], [1.0])) for _ in range(3))

    def finder(selected: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Return 0.5 for a singleton and a search miss for larger groups."""
        if len(selected) == 1:
            return CommonDesignResult(True, np.array([0.5]), -1.0, 1)
        return CommonDesignResult(False, None, np.inf, 1)

    return regions, finder


def test_common_design() -> None:
    """Common-design search returns a verified point of the shared interval ``[0.5, 1]``."""

    regions = [
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([0.5]), np.array([1.5])),
    ]
    result = find_common_design(regions)
    assert result.feasible
    assert result.design is not None
    assert 0.5 <= result.design[0] <= 1.0


def test_common_design_reports_pooled_and_member_row_counts() -> None:
    """Search and grouping report pooled and member rows; an empty pool reports zero."""
    domain = Box([0.0], [4.0])
    regions = [
        BoundingBoxRegion(domain, Box([0.0], [2.0])),
        BoundingBoxRegion(domain, Box([1.0], [3.0])),
    ]
    options = CommonDesignOptions(
        # Only 1.5 and 1.2 lie in the shared box [1, 2]: 5 pooled rows and 2 member rows.
        known_designs=np.array([[0.5], [1.5], [2.5], [1.2], [3.5]]),
        check_existing_samples=False,
        check_score_optimization=False,
        check_with_linear_program=False,
    )
    result = find_common_design(regions, options)
    assert result.feasible
    assert (result.pooled_rows, result.pooled_member_rows) == (5, 2)
    # The whole group is the pair, so the grouping searches only the pair: same totals.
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
        """Return the declared domain ``[0, 1]``."""
        return Box([0.0], [1.0])

    @property
    def membership_box(self) -> Box | None:
        """Return no membership box."""
        return None

    def classify(self, designs: FloatArray) -> RegionClassification:
        """Return the fixed score for every row, inside exactly when it is at most zero."""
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
        """Return the declared domain ``[0, 10]``."""
        return Box([0.0], [10.0])

    @property
    def membership_box(self) -> Box | None:
        """Return no membership box."""
        return None

    def classify(self, designs: FloatArray) -> RegionClassification:
        """Return membership ``x <= limit`` and the score ``x - limit``."""
        return RegionClassification(designs[:, 0] <= self.limit, designs[:, 0] - self.limit)


@dataclass(frozen=True)
class _UnclassifiedRegion:
    """Region stub on ``[0, 1]`` whose classification fails, to prove that none runs."""

    @property
    def bounds(self) -> Box:
        """Return the declared domain ``[0, 1]``."""
        return Box([0.0], [1.0])

    @property
    def membership_box(self) -> Box | None:
        """Return no membership box."""
        return None

    def classify(self, designs: FloatArray) -> RegionClassification:
        """Fail, because the test expects an input error before any classification."""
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
    """Policy weights and rules set the score magnitude, and membership sets its sign."""
    # A satisfying row scores -prod(|d_i| ** (w_i / sum(w_i))): [-1, -4] gives -2 for equal
    # weights, and [-2, -8, -inf] gives -4 because the inactive -inf and its weight drop out.
    # A violating row scores norm(w_i * max(d_i, 0)): [3, -4] gives 3, and 6 with [2, 2].
    # "worst-case" takes the largest weighted deficit: max(-0.5 / 2, -1 / 1) = -0.25 and
    # max(3 * 2, 1 * 1) = 6. A row without an active deficit scores -1. Without the transform,
    # the largest score -1 remains.
    regions = [_FixedScoreRegion(score) for score in scores]
    value = component_cumulative_score(
        np.array([[0.5]]),
        regions,
        use_variant_score=use_variant_score,
        variant_score_policy=policy,
    )
    np.testing.assert_allclose(value, [expected], rtol=1e-12, atol=0.0)


def test_family_constraints_use_the_weights_of_each_group() -> None:
    """Each group column of the family constraints uses the weights of its own members."""
    regions = [_ThresholdRegion(2.0), _ThresholdRegion(5.0), _ThresholdRegion(3.0)]
    columns = component_product_family_constraints(
        np.array([[4.0, 1.0]]),
        regions,
        AssignmentScheme((0, 1, 0)),
        variant_score_policy=DeficitScoringPolicy(deficit_weight=[1.0, 2.0, 3.0]),
    )
    # Group 0 holds variants 0 and 2 (limits 2 and 3, weights 1 and 3). The block x = 4 violates
    # them by [2, 1]: sqrt((1 * 2)**2 + (3 * 1)**2) = sqrt(13). The block x = 1 of group 1 has
    # the margin 4. The first weights [1, 2] would give sqrt(8), and unit weights sqrt(5).
    np.testing.assert_allclose(columns, [[np.sqrt(13.0), -4.0]], rtol=1e-12, atol=0.0)


def _unused_cost(design: FloatArray, assignment: AssignmentScheme) -> float:
    """Fail, because the tests expect an input error before any cost evaluation."""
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
    """A variant-score policy that no score would use raises before any model work."""
    # The regions fail when classified and the cost fails when called, so each error comes first.
    with pytest.raises(ValueError, match=message):
        configure()


def test_empty_and_disjoint_regions_have_no_common_design() -> None:
    """Empty or disjoint region inputs receive no fabricated common witness."""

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


@pytest.mark.parametrize("known", [[[np.nan]], [[0.0, 0.0]]], ids=["nonfinite", "wide"])
def test_invalid_known_designs_raise_before_the_disjoint_bounds_return(
    known: list[list[float]],
) -> None:
    """Invalid known designs raise ValueError also when the region bounds are disjoint."""
    disjoint = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([2.0]), np.array([3.0])),
    )
    with pytest.raises(ValueError, match="known_designs"):
        find_common_design(disjoint, CommonDesignOptions(known_designs=np.array(known)))


def test_component_bounds_and_common_design_edge_contracts() -> None:
    """Common bounds intersect boxes, inclusive bounds enclose them; disjoint boxes give None."""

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
    """Declared domains bound the search, also for regions without a membership box."""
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
    # Both regions accept every design, so neither has a membership box. Their disjoint sampling
    # boxes prove nothing, but their declared domains bound the search box to [0, 1].
    shared = find_common_design(
        unbounded, CommonDesignOptions(known_designs=[[0.5]], check_score_optimization=False)
    )
    assert shared.feasible
    np.testing.assert_allclose([shared.lower_bounds, shared.upper_bounds], [[0], [1]], atol=1e-12)
    # The analytical region accepts 2.5, but 2.5 lies outside its declared domain [0, 1],
    # which is disjoint from the box [2, 3].
    bounded = BoundingBoxRegion(Box([0], [3]), Box([2], [3]))
    disjoint = find_common_design(
        [unbounded[0], bounded],
        CommonDesignOptions(known_designs=[[2.5]], check_score_optimization=False),
    )
    assert disjoint.certified_infeasible
    assert disjoint.design is None
    assert common_bounds([unbounded[0], bounded]) is None


def test_disjoint_fitted_boxes_in_one_domain_are_certified_infeasible() -> None:
    """Disjoint fitted boxes in one shared domain are certified infeasible with no evaluation."""
    domain = Box(np.zeros(3), np.ones(3))
    regions = [
        BoundingBoxRegion(domain, Box(np.zeros(3), np.full(3, 0.2))),
        BoundingBoxRegion(domain, Box(np.full(3, 0.6), np.ones(3))),
    ]
    result = find_common_design(regions)
    assert result.certified_infeasible
    assert result.evaluations == 0


def test_hull_facet_tolerance_keeps_a_wedge_tip_box_uncertified() -> None:
    """A hull that accepts a point outside its vertex box is not certified disjoint from it."""
    domain = Box([-1.0, -1.0], [2.0, 2.0])
    wedge = np.array([[0.0, 0.0], [1.0, 0.01], [1.0, -0.01]])
    hull = ConvexHullRegion.fit(
        domain, wedge, np.ones(3, dtype=bool), classification_tolerance=1e-3
    )
    # The wedge facets through the tip have slope 0.01, so (-0.05, 0) violates them by only
    # 0.0005, within the tolerance 1e-3. The tip box lies outside the vertex box.
    tip_box = BoundingBoxRegion(domain, Box([-0.06, -0.01], [-0.04, 0.01]))
    result = find_common_design(
        [hull, tip_box],
        CommonDesignOptions(known_designs=[[-0.05, 0.0]], check_score_optimization=False),
    )
    assert not result.certified_infeasible
    assert result.feasible


def test_family_and_region_query_protocols_accept_concrete_boxes() -> None:
    """Built-in regions and a small box adapter satisfy RegionQuery for common-design search."""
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
    """A retained witness stops the search before score optimization when early stop is on."""

    regions = (
        analytical_interval_region(np.array([0.0]), np.array([2.0]), 0.0, 1.0, np.array([[0.75]])),
        analytical_interval_region(np.array([0.0]), np.array([2.0]), 0.5, 1.5, np.empty((0, 1))),
    )

    def unexpected_optimizer(*args: object, **kwargs: object) -> Never:
        """Fail, because the retained witness must stop the search before this call."""
        raise AssertionError("score optimization should have been skipped")

    # The retained row 0.75 lies in both intervals, so it is an accepted witness.
    result = find_common_design(
        regions,
        CommonDesignOptions(stop_when_existing_feasible=True, score_optimizer=unexpected_optimizer),
    )
    assert result.feasible
    np.testing.assert_allclose(result.design, [0.75])
    assert result.evaluations == 1


def test_common_design_binds_optimizer_score_and_constraint_options() -> None:
    """The score optimizer gets its options, the bound constraint, and the best retained start."""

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
        """Record the marker, check the start and the constraint, and return the start."""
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
    """Without score search, a miss keeps the best existing sample as its diagnostic design."""

    regions = (
        analytical_interval_region(np.array([0.0]), np.array([3.0]), 0.0, 0.5, np.array([[0.25]])),
        analytical_interval_region(np.array([0.0]), np.array([3.0]), 2.5, 3.0, np.empty((0, 1))),
    )
    result = find_common_design(regions, CommonDesignOptions(check_score_optimization=False))
    assert not result.feasible
    np.testing.assert_allclose(result.design, [0.25])


def test_existing_designs_obey_score_and_constraints_without_optimization() -> None:
    """A better-ranked invalid known design cannot hide a later design that passes every check."""
    region = AnalyticalRegion(Box([0.0], [1.0]))
    result = find_common_design(
        [region],
        CommonDesignOptions(
            # 0.25 ranks first but fails the constraint 0.5 - x <= 0; 0.75 passes every check.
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
    """The physical check visits pooled rows in ranking order and stops at the first pass."""
    tested: list[float] = []

    def constraint(design: NDArray[np.float64]) -> NDArray[np.float64]:
        """Record the design; reject 0.2, return NaN above 0.5, and accept the rest."""
        tested.append(float(design[0]))
        if design[0] > 0.5:
            return np.array([np.nan])
        return np.array([1.0 if design[0] == 0.2 else -1.0])

    result = find_common_design(
        _margin_regions(),
        CommonDesignOptions(
            # Worst-case ranking gives 0.2 and 0.3 the margin 0.2 and gives 0.8 the margin 0.1. The
            # check visits 0.2 (rejected), then 0.3 (the later row of the tie, accepted), and stops.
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
    """Worst-case ranking keeps the deepest tightest margin; cumulative ranking the best mean."""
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
    """A supplied start replaces the retained row and the midpoint; a start outside raises."""
    starts: list[FloatArray] = []

    def recorder(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Record the start and propose it unchanged."""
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
    """An outside or constraint-violating proposal cannot replace the known witness 0.5."""
    region = AnalyticalRegion(Box([0], [1]))

    def optimizer(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Return the controlled unsuccessful proposal with a false low cost."""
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
    """A finite solver placeholder cannot replace the witness 0.5 with the rejected 0.9."""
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
    """An inactive ``-inf`` constraint stays satisfied, and a ``+inf`` constraint rejects 0.9."""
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
    """A favorable custom score cannot accept 0.9 outside the physically valid interval."""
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
    """An all-rejected score batch is a search miss with a ``+inf`` score, not a certificate."""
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
    """A NaN score or constraint raises instead of becoming an inactive or rejected signal."""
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
    """The score optimizer sees finite physical placeholders, the signed score, then guidance."""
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
        """Record the solver-facing objective, constraint, and equality at 0.5."""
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
    # The physical rows -inf, +inf, and -3 become -1, +1, and -3; the membership-signed
    # score 0.25 and the guidance column -2 follow.
    np.testing.assert_allclose(received["constraint"], [-1.0, 1.0, -3.0, 0.25, -2.0], atol=1e-12)
    assert received["objective"] == pytest.approx(0.25, abs=1e-12)
    assert received["equality"] is None


def test_feasible_intermediate_solver_evaluation_is_not_returned() -> None:
    """Only the start and the proposal are verified; an evaluated feasible point stays unused."""

    def wandering(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Evaluate the feasible 0.25, then propose the infeasible 0.9."""
        objective(np.array([0.25]))
        return SubproblemResult(np.array([0.9]), -1.0)

    result = find_common_design(
        [BoundingBoxRegion(Box([0], [1]))],
        CommonDesignOptions(
            constraint_function=lambda point: np.array([point[0] - 0.3]),
            score_optimizer=wandering,
        ),
    )
    # The start 0.5 and the proposal 0.9 violate x <= 0.3; the evaluated 0.25 is never verified.
    assert result.search_miss
    np.testing.assert_allclose(result.design, [0.9], atol=1e-12)
    assert result.evidence is not None
    assert result.evidence.source == "none"
    assert result.evidence.candidate is not None
    assert result.evidence.candidate.rejection_reason == "nonlinear-inequality"


def test_score_reuse_keeps_the_witness_and_counts_only_scored_rows() -> None:
    """Score reuse keeps the witness and its score, and counts only rows that were scored."""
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
    # SLSQP requests the objective and the inequality at the same points, and the result step
    # scores the returned design again, so reuse scores fewer rows.
    assert 0 < reused.evaluations < fresh.evaluations


def test_score_reuse_checks_cancellation_before_a_stored_request() -> None:
    """Score reuse checks cancellation before it answers a stored solver request."""
    cancelled = False

    def optimizer(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        equality_constraint: Callable[[FloatArray], FloatArray] | None,
    ) -> SubproblemResult:
        """Score the start, request cancellation, and propose the start."""
        nonlocal cancelled
        del lower, upper, equality_constraint
        assert constraint is not None
        value = objective(initial)
        constraint(initial)
        cancelled = True
        return SubproblemResult(initial.copy(), value)

    # The verification requests the start again; that stored request must stop as cancelled.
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
    """Cancellation returns an unresolved result before any known row is scored."""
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
    """A mapping in place of ``CommonDesignOptions`` raises a TypeError."""
    with pytest.raises(TypeError, match="options"):
        find_common_design(_family_fixture(), {"known_designs": [[0.1]]})  # type: ignore[arg-type]


@pytest.mark.parametrize("workflow", [clique_compatible_groups, validate_component_commonality])
def test_grouping_common_design_accepts_only_options_or_a_finder(
    workflow: Callable[..., CliqueGroupingResult | CommonalityValidationResult],
) -> None:
    """A ``common_design`` value that is neither options nor a finder raises before search."""
    with pytest.raises(TypeError, match="common_design"):
        workflow(_family_fixture(), common_design=3)


def test_interval_commonality_and_grouping() -> None:
    """The first two intervals share ``[0.5, 1]``, and the disjoint third gets its own group."""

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
    """Each group's common interval lies inside every interval assigned to that group."""
    intervals = np.array([[0.0, 2.0], [1.0, 3.0]])
    grouped = group_intervals(intervals)
    assert len(grouped.assignment.groups) == 2
    assert grouped.assignment.groups[0] != grouped.assignment.groups[1]
    np.testing.assert_allclose(grouped.bounds, [[0.0, 2.0], [1.0, 3.0]], atol=1e-12)
    for variant, group in enumerate(grouped.assignment.groups):
        assert grouped.bounds[0, group] >= intervals[0, variant]
        assert grouped.bounds[1, group] <= intervals[1, variant]


def test_interval_grouping_handles_closed_and_degenerate_intervals() -> None:
    """Touching closed intervals and a zero-width interval can share a point design."""

    closed = group_intervals(np.array([[0.0, 1.0], [1.0, 2.0]]))
    assert closed.assignment.groups == (0, 0)
    np.testing.assert_allclose(closed.bounds, [[1.0], [1.0]])
    degenerate = group_intervals(np.array([[2.0], [2.0]]))
    assert degenerate.assignment.groups == (0,)
    np.testing.assert_allclose(degenerate.bounds, [[2.0], [2.0]])


def test_box_commonality_uses_every_component_dimension() -> None:
    """Boxes that are disjoint in one coordinate have no commonality pattern."""

    # Coordinate 0 overlaps in [0.5, 1]; coordinate 1 holds the disjoint [0, 1] and [2, 3].
    boxes = np.array(
        [
            [[0.0, 0.5], [0.0, 2.0]],
            [[1.0, 1.5], [1.0, 3.0]],
        ]
    )
    result = box_commonality(boxes, ((0, 1),), np.array([[1, 1]], dtype=bool))[0]
    assert result.patterns.shape[0] == 0


def test_multidimensional_box_grouping_exposes_shared_bounds() -> None:
    """Box grouping treats the component coordinates together and reports the shared bounds."""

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
    """A box dropped in a later coordinate no longer sets the group's bounds."""
    # Each box is (lower vector, upper vector); the stack has shape (2, n_dimensions, n_variants).
    # A = [0, 3] x [2, 3], B = [2, 3] x [0, 1], C = A. Coordinate 0 takes the endpoint 2 from
    # B, but coordinate 1 keeps only A and C, whose intersection is [0, 3] x [2, 3].
    a_box, b_box = ([0.0, 2.0], [3.0, 3.0]), ([2.0, 0.0], [3.0, 1.0])
    boxes = np.stack([np.array(box) for box in (a_box, b_box, a_box)], axis=2)
    grouping = group_boxes(boxes, ((0, 1),))[0]
    assert grouping.assignment.groups == (0, 1, 0)
    np.testing.assert_allclose(grouping.bounds[:, :, 0], [[0.0, 2.0], [3.0, 3.0]])
    np.testing.assert_allclose(grouping.bounds[:, :, 1], [[2.0, 0.0], [3.0, 1.0]])


def test_box_commonality_and_grouping_match_each_component_independently() -> None:
    """Each component intersects only its own coordinates and keeps its own patterns."""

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
    """Interval and box commonality reject nonbinary, NaN, and complex patterns."""
    boxes = np.array([[0, 0], [1, 1]])
    if entry is box_commonality:
        boxes = boxes[:, None, :]
    for pattern in ([[2, 1]], [[np.nan, 1]], [[1 + 0j, 0j]]):
        with pytest.raises(ValueError, match="patterns"):
            entry(boxes, patterns=np.asarray(pattern))


def test_commonality_validation_reports_unresolved_patterns_and_a_budget_stop() -> None:
    """Unwitnessed checks are unresolved, not failed, and a budget stop names the next pattern."""
    regions = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([0.5]), np.array([1.5])),
    )
    options = CommonDesignOptions(check_existing_samples=False, check_score_optimization=False)
    # Two overlapping intervals give three checks: both singletons, then the pair.
    result = validate_component_commonality(regions, common_design=options)
    assert result.patterns.shape == (0, 2)
    assert result.failed_patterns.shape == (0, 2)
    assert {tuple(row) for row in result.unresolved_patterns} == {(1, 0), (0, 1), (1, 1)}
    assert result.complete and result.stop_reason == "completed"
    assert result.number_evaluations == 3
    assert result.next_pattern.shape == (0, 2)
    # A budget of two checks stops before the pair.
    partial = validate_component_commonality(regions, common_design=options, evaluation_budget=2)
    assert not partial.complete and partial.stop_reason == "evaluation-budget"
    assert partial.number_evaluations == 2
    np.testing.assert_array_equal(partial.next_pattern, [[True, True]])


def test_disjoint_regions_validate_without_a_pattern_preflight() -> None:
    """Seventeen disjoint intervals validate with 17 singleton and 136 pair checks."""
    regions = tuple(
        BoxRegion(np.array([2.0 * index]), np.array([2.0 * index + 1.0])) for index in range(17)
    )
    result = validate_component_commonality(
        regions,
        common_design=CommonDesignOptions(check_score_optimization=False),
    )
    assert result.complete
    # Every pair is certified infeasible, so pruning skips all 2**17 - 1 - 153 larger patterns.
    assert result.number_evaluations == 17 + 136
    assert result.failed_patterns.shape == (136, 17)


def test_product_family_accepts_native_solution_space_regions() -> None:
    """Native solution space regions score and validate commonality without an adapter."""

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
    """Validation keeps every witnessed pattern and only the minimal certified failed patterns."""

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
    """An unresolved singleton search does not prune a later feasible pair."""
    region = AnalyticalRegion(Box([0.0], [1.0]))

    def finder(regions: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Witness the pair and leave singleton searches unresolved."""
        return CommonDesignResult(
            len(regions) > 1, np.array([0.5]) if len(regions) > 1 else None, 0, 0
        )

    result = validate_component_commonality([region, region], common_design=finder)
    assert any(np.all(pattern) for pattern in result.patterns)


@pytest.mark.parametrize("trust", [False, True])
def test_finder_infeasible_pair_decides_supersets_only_when_trusted(trust: bool) -> None:
    """An untrusted finder claim on a pair stays unresolved for supersets; a trusted one prunes."""
    regions = [AnalyticalRegion(Box([0.0], [1.0])) for _ in range(3)]
    claimed = [id(regions[0]), id(regions[1])]
    triples = 0

    def finder(selected: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Claim the pair (0, 1) infeasible; witness every other subset at 0.5."""
        nonlocal triples
        triples += len(selected) == 3
        if [id(region) for region in selected] == claimed:
            return CommonDesignResult(
                False, None, np.inf, 1, outcome=SearchOutcome.CERTIFIED_INFEASIBLE
            )
        return CommonDesignResult(True, np.array([0.5]), -1.0, 1)

    validation = validate_component_commonality(
        regions, common_design=finder, trust_finder_infeasibility=trust
    )
    stored = {entry.members: entry.result for entry in validation.subset_results}
    assert stored[(0, 1)].outcome is SearchOutcome.FINDER_INFEASIBLE
    grouping = clique_compatible_groups(
        regions,
        common_design=finder,
        options=CliqueSearchOptions(trust_finder_infeasibility=trust),
    )
    pair_rows = [[True, True, False]]
    if trust:
        np.testing.assert_array_equal(validation.failed_patterns, pair_rows)
        assert validation.number_pruned == 1
        assert triples == 0
        assert grouping.assignment.number_of_groups == 2
    else:
        np.testing.assert_array_equal(validation.unresolved_patterns, pair_rows)
        assert validation.failed_patterns.shape[0] == 0
        assert triples == 2
        assert grouping.assignment.groups == (0, 0, 0)


def test_search_miss_is_searched_again_within_one_call() -> None:
    """A pair miss is not stored, so repeat search queries the pair again and finds a witness."""
    regions = [AnalyticalRegion(Box([0], [1])) for _ in range(2)]
    pair_searches = 0

    def finder(selected: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Witness singletons; miss the first pair search and witness the second."""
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
    """Return the distance to the nearest site less ``1e-8``, so only the sites are inside."""
    return np.min(np.abs(samples - centers[None, :]), axis=1) - 1e-8


def _one_site_region(lower: float, upper: float, site: float) -> AnalyticalRegion:
    """Return a region on ``[lower, upper]`` that accepts and retains only ``site``."""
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
    """``search_misses`` counts actual searches that end with neither a witness nor a proof."""
    # A, B, and C accept only 0.1, 0.9, and 2.5. Automatic repeat search queries AB, AC, BC,
    # then AB again, then the singletons. Both AB searches are misses: no common site, and the
    # common bounds [0, 1] prove nothing. Empty common bounds certify AC and BC. With
    # reuse_search_misses, the second AB query is a cache hit, not a new search or miss.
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
    """A second grouping call repeats every common-design search of the first call."""
    calls: list[int] = []

    def finder(selected: Sequence[RegionQuery]) -> CommonDesignResult:
        """Record every actual search and return the interval-intersection witness."""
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
    """A witness with an inactive ``-inf`` score stays valid in commonality validation."""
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
    """Clique and random grouping return verified covers and read-only completed diagnostics."""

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
    """An unresolved singleton search raises instead of receiving a fabricated group."""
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
    """Canonical relabeling keeps each group's witness and bounds with its variants."""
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
    """Reversed automatic clique-method thresholds raise."""

    with pytest.raises(ValueError, match="threshold"):
        CliqueSearchOptions(
            auto_repeat_search_maximum_variants=9,
            auto_depth_level_maximum_variants=8,
        )


def test_clique_auto_thresholds_select_three_method_ranges() -> None:
    """Two thresholds divide variant counts into three automatic method ranges."""

    options = CliqueSearchOptions(
        auto_repeat_search_maximum_variants=2, auto_depth_level_maximum_variants=4
    )
    assert options.resolve(2) == CliqueSelectionMethod.REPEAT_SEARCH
    assert options.resolve(3) == CliqueSelectionMethod.DEPTH_LEVEL
    assert options.resolve(5) == CliqueSelectionMethod.PURE_BACKTRACKING


def test_clique_auto_selection_is_exercised_for_every_method() -> None:
    """Clique grouping runs and reports the method that automatic selection resolves."""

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
    """Clique grouping forwards complete common-design options to its searches."""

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
    """Every explicit clique method raises on an unresolved singleton search."""

    region = BoxRegion(np.array([2.0]), np.array([3.0]))

    def infeasible_finder(
        selected: tuple[BoxRegion, ...],
    ) -> CommonDesignResult:
        """Return an unresolved search miss without a witness."""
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
    """A missed triple search falls back to a feasible two-group cover."""

    regions = tuple(BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(3))

    def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
        """Miss triples and return a midpoint witness for smaller groups."""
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

    # All three intervals share [0, 1], so geometry cannot prove the triple infeasible.
    result = clique_compatible_groups(regions, common_design=finder)
    assert result.assignment.number_of_groups == 2
    assert result.assignment.groups == (0, 0, 1)
    assert len(result.designs) == 2


@pytest.mark.parametrize("method", ["pure-backtracking", "depth-level", "repeat-search"])
def test_witnessed_pairs_guide_a_two_group_cover(method: str) -> None:
    """Unresolved pair searches do not hide the two-group site cover for any clique method."""
    # Bit i of a mask admits site i. Site 0 covers variants 0, 2, 4, and 5; site 2 covers 0, 1,
    # and 3. Variant 4 admits only site 0 and variant 3 only sites 2 and 3: two groups needed.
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
    """Repeat search finds the two-group cover where a fixed seed would need three groups."""
    # Products 1, 2, and 3 share site 4; products 0 and 4 share site 3. Pure backtracking keeps
    # the best-connected seed 0, commits {0, 1}, and needs three groups here.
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
    """Pair search misses cannot exclude a verified three-variant common design."""
    regions = [AnalyticalRegion(Box([0], [1])) for _ in range(3)]

    def finder(selected: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Miss pair searches and verify the midpoint for other group sizes."""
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
    """Three unresolved variants need two singleton fallback passes; a lone variant needs none."""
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
    """A budget stop or cancellation before the singleton query counts no fallback."""
    # The intervals [0.2, 0.3] and [0.7, 0.8] share a sampling box but are disjoint. The pair
    # search certifies that; the budget or the cancellation then stops the singleton query.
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
        """Certify groups disjoint; a singleton returns its own site."""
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
    """A one-search budget runs one finder call and leaves every variant unresolved."""
    observed: list[int] = []

    def finder(regions: Sequence[RegionQuery]) -> CommonDesignResult:
        """Record each search and return the interval-intersection witness."""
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
    """Cancellation before any search leaves all variants unresolved."""
    result = clique_compatible_groups(
        _family_fixture(), options=CliqueSearchOptions(cancellation=lambda: True)
    )
    assert not result.complete and not result.assignment.groups
    assert set(result.unresolved_variants) == {0, 1, 2}
    assert result.stop_reason == "cancelled"


def test_random_grouping_empty_input_returns_no_groups_or_designs() -> None:
    """An empty variant set gives an empty assignment and no group designs."""

    empty = random_compatible_groups(())
    assert empty.assignment.groups == ()
    assert empty.designs == ()


def test_random_grouping_samples_small_boxes_in_a_large_domain() -> None:
    """Random grouping samples the box envelope, not the domain, to group two small boxes."""
    domain = Box(np.zeros(5), np.ones(5))
    regions = [
        BoundingBoxRegion(domain, Box(np.full(5, 0.40), np.full(5, 0.50))),
        BoundingBoxRegion(domain, Box(np.full(5, 0.45), np.full(5, 0.55))),
    ]
    # The envelope [0.4, 0.55]^5 hits the shared box [0.45, 0.5]^5 with probability (1/3)^5,
    # about 41 of 10,000 default samples. The domain would give 0.05^5, about 3e-7 per sample.
    result = random_compatible_groups(regions, rng=np.random.default_rng(0))
    assert result.complete
    assert result.stop_reason == "completed"
    assert result.assignment.groups == (0, 0)
    assert all(region.classify(result.designs[0][None, :]).is_inside[0] for region in regions)
    np.testing.assert_allclose(result.bounds[0], [np.full(5, 0.45), np.full(5, 0.5)])


def test_random_grouping_forwards_sampler_options() -> None:
    """Random grouping forwards ``sampler_options`` to a custom sampler."""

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
        """Record the marker and repeat the envelope midpoint."""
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
    """Equally frequent coverage patterns use the witness score to select feasible groups."""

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
        """Return four fixed envelope fractions that tie two coverage patterns."""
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
    """Frequency ranks coverage patterns first; equal frequencies pick the better worst score."""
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
        """Return fixed rows for the first envelope and the midpoint of later envelopes."""
        if np.allclose(lower, [0.0], atol=1e-12) and np.allclose(upper, [3.0], atol=1e-12):
            return np.array([[0.9], [0.8], [2.5]]) if frequent_first else np.array([[0.9], [2.5]])
        return np.tile((lower + upper) / 2, (count, 1))

    # With frequent_first, 0.9 and 0.8 cover region 0 twice and win over the deeper 2.5.
    # Otherwise, 0.9 and 2.5 tie in frequency, 2.5 wins with the score -0.5, and region 0 then
    # gets 0.5.
    result = random_compatible_groups(
        regions,
        options=RandomGroupingOptions(number_samples=count, maximum_sampling_attempts=1),
        sampler=sampler,
    )
    np.testing.assert_allclose(
        result.designs, [[0.8 if frequent_first else 0.5], [2.5]], atol=1e-12
    )
    assert result.assignment == AssignmentScheme((0, 1))


def test_random_grouping_keeps_accepted_groups_when_sampling_is_exhausted() -> None:
    """Exhausted sampling attempts return the accepted groups and the unresolved variants."""

    retry_calls = 0

    def zero_sampler(
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        number_samples: int,
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        """Count the attempt and return rows at 0, inside region 0 and outside region 1."""
        nonlocal retry_calls
        del lower, upper, rng
        retry_calls += 1
        return np.zeros((number_samples, 1))

    result = random_compatible_groups(
        (
            BoxRegion(np.array([0.0]), np.array([1.0])),
            AnalyticalRegion(
                Box(np.array([0.0]), np.array([1.0])),
                score_function=lambda designs: np.maximum(0.4 - designs[:, 0], designs[:, 0] - 0.6),
            ),
        ),
        options=RandomGroupingOptions(number_samples=2, maximum_sampling_attempts=2),
        sampler=zero_sampler,
    )
    # The first attempt covers variant 0; the next pass spends both attempts without a hit.
    assert retry_calls == 3
    assert result.stop_reason == "sampling-exhausted"
    assert result.variant_indices == (0,)
    assert result.unresolved_variants == (1,)
    np.testing.assert_array_equal(result.designs[0], [0.0])


def test_random_grouping_rejects_physically_infeasible_samples_before_coverage() -> None:
    """A physically rejected sample covers no variant, so it cannot win the coverage ranking."""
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
        """Return the fixed fractions 0.2 and 0.8 of the sampling envelope."""
        return lower + np.array([[0.2], [0.8]]) * (upper - lower)

    settings = RandomGroupingOptions(number_samples=2, maximum_sampling_attempts=1)
    unconstrained = random_compatible_groups(regions, options=settings, sampler=sampler)
    assert unconstrained.assignment.groups == (0, 0)
    # Without constraints, 0.8 covers both variants. The constraint rejects designs within 0.05
    # of 0.8, so 0.2 covers the first variant alone. The second pass samples 0.6 and 0.9 in
    # [0.5, 1]; their box scores tie, so the first row, 0.6, is the witness.
    constrained = random_compatible_groups(
        regions,
        options=settings,
        sampler=sampler,
        constraint_function=lambda design: np.array([0.05 - abs(design[0] - 0.8)]),
    )
    assert constrained.assignment.groups == (0, 1)
    np.testing.assert_allclose(constrained.designs, [[0.2], [0.6]], atol=1e-12)


def test_random_grouping_checks_physics_only_down_to_the_first_passing_coverage_level() -> None:
    """The physical filter stops at the highest coverage level that has a passing sample."""
    regions = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([0.5]), np.array([1.0])),
    )
    tested: list[float] = []

    def constraint(design: NDArray[np.float64]) -> NDArray[np.float64]:
        """Record the design; return NaN below 0.5 and a feasible residual otherwise."""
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
    # 0.8 lies in both regions and passes, so the NaN residual of 0.2 is never computed.
    assert tested == [0.8]


@pytest.mark.parametrize(("ranking", "expected"), [("worst-case", 0.2), ("cumulative", 0.8)])
def test_random_grouping_ranks_the_witness_by_the_selected_rule(
    ranking: str, expected: float
) -> None:
    """Both samples cover both regions, and the selected ranking rule picks the witness."""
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
    """An oversized sampler batch raises before numeric conversion or region classification."""

    # Conversion can run caller code, such as __float__, so the shape check comes first.
    class UnconvertedValue:
        """Fail if invalid batch objects reach library-owned numeric conversion."""

        def __float__(self) -> Never:
            """Fail: an oversized batch must be rejected before numeric conversion."""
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
            """Fail: an oversized batch must not reach region classification."""
            pytest.fail("oversized sampler reached region classification")

    with pytest.raises(ValueError, match="number_samples"):
        random_compatible_groups(
            [UnqueriedRegion(1.0)],
            options=RandomGroupingOptions(number_samples=1),
            sampler=lambda lower, upper, count, rng: batch,
        )


def test_inner_cancellation_ends_the_grouping_as_cancelled() -> None:
    """A cancelled inner search ends the grouping as cancelled, not as a search miss."""
    region = AnalyticalRegion(Box([0.0], [1.0]))
    result = clique_compatible_groups(
        (region, region), common_design=CommonDesignOptions(cancellation=lambda: True)
    )
    assert result.stop_reason == "cancelled"
    assert result.unresolved_variants == (0, 1)


def test_classification_outside_a_declared_membership_box_raises() -> None:
    """A region that accepts a row outside its declared membership box raises at once."""

    @dataclass(frozen=True, slots=True, eq=False)
    class FalseCertificateRegion(AnalyticalRegion):
        """Analytical region whose declared box excludes rows that it accepts."""

        @property
        def membership_box(self) -> Box:
            """Return the false certificate ``[0, 0.1]``."""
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
    """A NaN proposal is rejected as an invalid design, and the verified start survives."""

    def nan_optimizer(
        objective: object,
        initial_design: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        inequality: object,
        equality: object,
    ) -> SubproblemResult:
        """Propose a design of NaN entries."""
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
    """Return the unit square cut to ``(x - anchor) @ normal >= 0``."""
    return PlanarRegion(_UNIT_SQUARE, (PlanarCut(anchor, normal, [1.0, 1.0]),))


def test_thin_common_region_is_found_feasible() -> None:
    """The linear program finds a verified witness in a thin planar overlap without samples."""
    # The band 0.999 <= x + y <= 1.001 is about 0.0014 wide and holds no retained sample.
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
    """The early linear-program test gives the default certificate without the score search."""
    # x + y >= 1.2 and x + y <= 0.8 share the unit-square box but no design.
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
    """With the opt-in acceptance, the verified Chebyshev center is the witness."""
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
    """A certificate proves separated planar regions empty, but never touching regions."""
    # x + y <= 0.4 and x + y >= 0.6 share the box bounds, but the planes leave a gap.
    disjoint = (_half_plane([0.4, 0.0], [-1.0, -1.0]), _half_plane([0.6, 0.0], [1.0, 1.0]))
    result = find_common_design(disjoint, _NO_NUMERICAL_SEARCH)
    assert result.outcome is SearchOutcome.CERTIFIED_INFEASIBLE
    assert result.reason == "linear-program-certificate"
    assert result.linear_program is not None
    assert result.linear_program.certificate_residual is not None
    assert result.linear_program.certificate_residual < 0.0
    # The caller row x <= -0.5 excludes the whole square, so it proves emptiness too.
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
    # x + y <= 0.5 and x + y >= 0.5 share a line without volume: the program cannot decide
    # (s = 0). Both regions accept its minimax point on the line, so it becomes the witness.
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
    """The point of an undecided test is the witness only when it passes the physical check."""
    # The caller rows x <= 0.4 and x >= 0.4 + 5e-7 exclude each other by 5e-7, below the
    # allowance 1e-6, so the test is undecided with the minimax point 0.4 + 2.5e-7. The first
    # case uses the rows as the constraint (residual 2.5e-7 passes); the second rejects all.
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
    """Rows with extreme coefficients neither raise nor give a false decision."""
    # Normalizations 1e-150 and 1e150 scale the cut rows by 1e150 and 1e-150. Each row is
    # scaled by its largest coefficient before its norm, so no square overflows or underflows.
    regions = (
        PlanarRegion(_UNIT_SQUARE, (PlanarCut([0.3, 0.0], [1.0, 0.0], [1e-150, 1e-150]),)),
        PlanarRegion(_UNIT_SQUARE, (PlanarCut([0.7, 0.0], [-1.0, 0.0], [1e150, 1e150]),)),
    )
    result = find_common_design(regions, _NO_NUMERICAL_SEARCH)
    assert result.outcome is SearchOutcome.FEASIBLE
    assert result.design is not None
    assert 0.3 <= result.design[0] <= 0.7
    # The row 1e-320 * x <= 1 has a normalized right-hand side beyond float64: undecided.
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
    """A nonconvex corner-removal region makes the linear program not applicable."""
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
    """Run the linear-program test on the unit box with caller rows ``A x <= b`` and ``E x = e``."""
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
    """Caller equality rows hold in the program and enter the emptiness certificate."""
    # On x0 + x1 = 0.5, the point farthest from the box faces is [0.25, 0.25]: s = -0.25.
    interior = _unit_interval_test(2, equalities=([[1.0, 1.0]], [0.5]))
    assert interior.decision == "interior" and interior.equality_count == 1
    assert interior.point is not None and interior.largest_normalized_residual is not None
    np.testing.assert_allclose(interior.point, [0.25, 0.25], rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(interior.largest_normalized_residual, -0.25, rtol=0.0, atol=1e-9)
    # x0 = 0.6 violates x0 <= 0.1 by 0.5. The multipliers y = 1 and z = -1 give g = 0 and
    # R = 0.1 - 0.6 plus the allowances, so the certificate residual is about -0.5.
    empty = _unit_interval_test(1, inequalities=([[1.0]], [0.1]), equalities=([[1.0]], [0.6]))
    assert empty.decision == "empty" and empty.point is None
    assert empty.minimax_point is not None and empty.largest_normalized_residual is not None
    np.testing.assert_allclose(empty.minimax_point, [0.6], rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(empty.largest_normalized_residual, 0.5, rtol=0.0, atol=1e-9)
    assert empty.certificate_residual is not None
    np.testing.assert_allclose(empty.certificate_residual, -0.5, rtol=0.0, atol=1e-5)
    # x0 = 3 has no solution in [0, 1], so the program is infeasible and the test undecided.
    infeasible = _unit_interval_test(1, equalities=([[1.0]], [3.0]))
    assert infeasible.decision == "undecided"
    assert infeasible.point is None and infeasible.minimax_point is None
    with pytest.raises(ValueError, match="physical equality rows must have shape"):
        _unit_interval_test(1, equalities=([[1.0, 1.0]], [0.5]))


def test_caller_rows_receive_the_feasibility_allowance() -> None:
    """A gap below the caller-row allowance is undecided; the same gap without it is empty."""
    # The minimax point 0.4 + 2.5e-7 has s = 2.5e-7. The physical check accepts it with the
    # tolerance 1e-6, so no certificate may exclude it. With 0, the certificate proves emptiness.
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
    """The minimax point is kept as evidence of empty and undecided tests, not as a witness."""
    # x0 <= 0.2 and x0 >= 0.6 give the middle 0.4 with s = 0.2; rows touching at 0.4 give s = 0.
    empty = _unit_interval_test(1, inequalities=([[1.0], [-1.0]], [0.2, -0.6]))
    touching = _unit_interval_test(1, inequalities=([[1.0], [-1.0]], [0.4, -0.4]))
    assert empty.decision == "empty" and touching.decision == "undecided"
    for test, residual in ((empty, 0.2), (touching, 0.0)):
        assert test.point is None
        assert test.minimax_point is not None and test.largest_normalized_residual is not None
        np.testing.assert_allclose(test.minimax_point, [0.4], rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(test.largest_normalized_residual, residual, rtol=0.0, atol=1e-9)


def test_linear_program_evidence_reports_the_status_name() -> None:
    """The intersection evidence stores the linear-program status name, not a SciPy integer."""
    planar = (_half_plane([0.4, 0.4], [1.0, 1.0]), _half_plane([0.6, 0.6], [-1.0, -1.0]))
    interior = polyhedral_intersection(planar, np.zeros(2), np.ones(2))
    assert interior.decision == "interior"
    assert interior.solver_status == "optimal"
    # A bounding-box region alone gives no row, so no program runs.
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
    """Linear rows decide which known designs qualify as the retained witness."""
    # The common bounds [1, 2] reject 2.5. Without rows the deepest row 1.5 wins; x <= 1.3
    # rejects it. The equality residual 5e-7 of 1.2 passes the allowance 1e-6 but not 0; the
    # miss then keeps the first pooled row as its diagnostic row.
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
    """The linear-program test proves emptiness and centers its witness with the linear rows."""
    # On [1, 2], x <= 0.5 excludes the box (Farkas certificate), x <= 1.25 leaves [1, 1.25]
    # with the Chebyshev center 1.125, and x = 1.2 leaves one point.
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
    """The score search obeys the linear rows, and its checks report their residuals."""
    options = CommonDesignOptions(check_existing_samples=False, check_with_linear_program=False)
    # The start is the bound midpoint 1.5, which violates x <= 1.1 by 0.4.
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
    # max * x <= -max overflows to +inf on [1, 2]: the solver sees the placeholder +1, and the
    # checks reject both points.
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
    """Linear rows with the wrong column count raise before any search step."""
    with pytest.raises(ValueError, match="one column per design variable"):
        find_common_design(
            _LINEAR_ROW_REGIONS,
            CommonDesignOptions(linear_inequalities=([[1.0, 2.0]], [1.0])),
        )
