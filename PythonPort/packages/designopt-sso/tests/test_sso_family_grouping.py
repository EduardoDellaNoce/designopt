"""Test common-design search and product-family grouping heuristics.

A common design is a witness that lies inside every region of a variant group. Grouping
heuristics cover all variants with verified groups. A search miss is retryable uncertainty; only
a certified result proves that a group is infeasible.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pytest
from numpy.typing import NDArray

from designopt.core.arrays import FloatArray
from designopt.core.geometry import Box
from designopt.sso import AnalyticalRegion, RegionDefinition
from designopt.sso.family import (
    AssignmentScheme,
    CliqueSearchOptions,
    CliqueSelectionMethod,
    CommonDesignOptions,
    CommonDesignResult,
    ConstraintPenaltyPolicy,
    RandomGroupingOptions,
    ScoreGroupingMethod,
    SearchCache,
    SearchOutcome,
    SubproblemResult,
    all_inclusive_bounds,
    box_commonality,
    clique_compatible_groups,
    common_bounds,
    component_cumulative_score,
    exhaustive_score_compatible_groups,
    find_common_design,
    group_boxes,
    group_intervals,
    interval_commonality,
    random_compatible_groups,
    score_compatible_groups,
    validate_component_commonality,
    worst_incompatible_score_groups,
)
from designopt.sso.regions import (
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
        """Classify designs against the box, inclusively."""
        return RegionClassification(*self.bounds.classify(designs))


def interval_score(
    designs: NDArray[np.float64],
    feasible_lower: float,
    feasible_upper: float,
) -> NDArray[np.float64]:
    """Return exact continuous interval membership scores."""

    return np.maximum(feasible_lower - designs[:, 0], designs[:, 0] - feasible_upper)


def analytical_interval_region(
    lower_bounds: NDArray[np.float64],
    upper_bounds: NDArray[np.float64],
    feasible_lower: float,
    feasible_upper: float,
    definition_samples: NDArray[np.float64],
) -> AnalyticalRegion:
    """Build one analytical interval with optional retained inside evidence."""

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


@dataclass(frozen=True, slots=True)
class IntervalRegion:
    """One-dimensional candidate interval inside the common design domain [0, 3]."""

    feasible_lower: float
    feasible_upper: float

    @property
    def bounds(self) -> Box:
        """Return the shared design domain."""
        return Box([0.0], [3.0])

    @property
    def membership_box(self) -> Box:
        """Return the domain, which contains the interval."""
        return self.bounds

    def classify(self, designs: FloatArray) -> RegionClassification:
        """Return exact interval membership and signed boundary score."""
        values = np.asarray(designs, dtype=np.float64)[:, 0]
        score = np.maximum(self.feasible_lower - values, values - self.feasible_upper)
        return RegionClassification(score <= 0.0, score)


class ThresholdRegion:
    """Accept x through .5 within unit bounds and retain a small engineering score."""

    def __init__(self, scale: float) -> None:
        """Set the score scale independently of the physical membership boundary."""
        self.bounds = Box([0.0], [1.0])
        self.membership_box = self.bounds
        self.scale = scale

    def classify(self, samples: np.ndarray) -> RegionClassification:
        """Return physical membership and the signed distance times its scale."""
        inside = (samples[:, 0] >= 0.0) & (samples[:, 0] <= 0.5)
        return RegionClassification(inside, (samples[:, 0] - 0.5) * self.scale)


@dataclass(frozen=True)
class PhysicalInterval:
    """Reject x above .8 independently of the satisfying performance ranking score."""

    @property
    def bounds(self) -> Box:
        """Return the one-dimensional design domain."""
        return Box([0.0], [1.0])

    @property
    def membership_box(self) -> Box:
        """Return the domain, which contains the accepted interval [0, 0.8]."""
        return self.bounds

    def classify(self, designs: FloatArray) -> RegionClassification:
        """Return authoritative physical membership and a satisfying performance score."""
        return RegionClassification(designs[:, 0] <= 0.8, np.full(len(designs), -1.0))


def _propose_invalid(
    objective: Callable[[FloatArray], float],
    initial: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    constraint: Callable[[FloatArray], FloatArray] | None,
    **options: object,
) -> SubproblemResult:
    """Return x=.9 after checking that numerical collaborators receive finite values.

    The deliberately fabricated solver cost cannot qualify the proposal. The family workflow
    must check the raw objective, requirements, and region membership independently.
    """
    proposal = np.full_like(initial, 0.9)
    assert np.isfinite(objective(proposal))
    if constraint is not None:
        assert np.all(np.isfinite(constraint(proposal)))
    return SubproblemResult(proposal, -100.0)


def _return_constraint_point(
    objective: Callable[[FloatArray], float],
    initial: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    constraint: Callable | None,
    **options: object,
) -> SubproblemResult:
    """Return .95 if .5 violates the active constraint."""
    point = np.array([0.5])
    if constraint is not None and np.any(constraint(point) > 0):
        point = np.array([0.95])
    return SubproblemResult(point, objective(point))


def _family_fixture() -> list[BoundingBoxRegion]:
    """Return one low interval and two overlapping high intervals in variant order."""
    domain = Box([0], [1])
    return [
        BoundingBoxRegion(domain, Box([0], [0.2])),
        BoundingBoxRegion(domain, Box([0.6], [1])),
        BoundingBoxRegion(domain, Box([0.7], [1])),
    ]


def _intersection_finder(regions: Sequence[RegionQuery]) -> CommonDesignResult:
    """Certify interval witnesses using their literal effective box intersection."""
    lower = max(region.sampling_box.lower[0] for region in regions)
    upper = min(region.sampling_box.upper[0] for region in regions)
    if lower > upper:
        return CommonDesignResult(False, None, np.inf, 0)
    return CommonDesignResult(True, np.array([(lower + upper) / 2]), -1, 1)


@pytest.fixture
def singleton_witness_problem() -> tuple[tuple[BoundingBoxRegion, ...], Callable]:
    """Supply feasible singleton witnesses while leaving every joint search unresolved.

    All domains contain one half. The controlled finder deliberately misses larger groups,
    which forces clique selection to use its singleton fallback rather than certify infeasibility.
    """
    regions = tuple(BoundingBoxRegion(Box([0.0], [1.0])) for _ in range(3))

    def finder(selected: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Return one half for a singleton and an unresolved search miss for larger groups."""
        if len(selected) == 1:
            return CommonDesignResult(True, np.array([0.5]), -1.0, 1)
        return CommonDesignResult(False, None, np.inf, 1)

    return regions, finder


def test_common_design() -> None:
    """Find a design in the shared interval [0.5, 1.0].

    Both region memberships hold only between the largest lower and smallest upper bounds.
    The search may return any point in that interval.
    """

    regions = [
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([0.5]), np.array([1.5])),
    ]
    result = find_common_design(regions)
    assert result.feasible
    assert result.design is not None
    assert 0.5 <= result.design[0] <= 1.0


def test_empty_and_disjoint_regions_have_no_common_design() -> None:
    """No witness is fabricated for empty or disjoint region inputs."""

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
    """Intersection, enclosure, empty, disjoint, and shared cases are explicit."""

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


def test_regions_without_membership_boxes_need_a_bounded_partner() -> None:
    """An unbounded intersection raises; a bounded partner region lets the search proceed.

    Both analytical regions accept every design, also outside their declared bounds [0, 1], so
    neither has a membership box. Their disjoint proposal boxes prove nothing. Alone, they leave
    the search box unbounded. With the box region [2, 3], the search box is [2, 3], and the
    analytical region accepts the witness 2.5 outside its own declared bounds.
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
    with pytest.raises(ValueError, match="membership_box"):
        find_common_design(unbounded)
    bounded = BoundingBoxRegion(Box([0], [3]), Box([2], [3]))
    result = find_common_design(
        [unbounded[0], bounded],
        CommonDesignOptions(known_designs=[[2.5]], check_score_optimization=False),
    )
    assert result.feasible
    np.testing.assert_allclose(result.design, [2.5], atol=1e-12)
    np.testing.assert_allclose([result.lower_bounds, result.upper_bounds], [[2], [3]], atol=1e-12)


def test_disjoint_fitted_boxes_in_one_domain_are_certified_infeasible() -> None:
    """Fitted boxes [0, 0.2]^3 and [0.6, 1]^3 share the domain [0, 1]^3 but no design."""
    domain = Box(np.zeros(3), np.ones(3))
    regions = [
        BoundingBoxRegion(domain, Box(np.zeros(3), np.full(3, 0.2))),
        BoundingBoxRegion(domain, Box(np.full(3, 0.6), np.ones(3))),
    ]
    result = find_common_design(regions, CommonDesignOptions(rng=np.random.default_rng(0)))
    assert result.certified_infeasible
    assert result.evaluations == 0


def test_hull_facet_tolerance_keeps_a_wedge_tip_box_uncertified() -> None:
    """The hull accepts (-0.05, 0), 50 times its 1e-3 facet tolerance outside its vertex box.

    The thin wedge (0, 0), (1, 0.01), (1, -0.01) has facets through its tip with slope 0.01. A
    point 0.05 before the tip violates them by only 0.0005. The small box around (-0.05, 0) lies
    outside the vertex box, but the two regions share that point, so no certificate is allowed.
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
    """Built-in regions and a small adapter satisfy the shared membership query members."""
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
    """The pooled minimax search stops at the configured termination threshold."""

    regions = (
        analytical_interval_region(np.array([0.0]), np.array([2.0]), 0.0, 1.0, np.array([[0.75]])),
        analytical_interval_region(np.array([0.0]), np.array([2.0]), 0.5, 1.5, np.empty((0, 1))),
    )

    def unexpected_optimizer(*args: object, **kwargs: object) -> SubproblemResult:
        raise AssertionError("score optimization should have been skipped")

    result = find_common_design(
        regions,
        CommonDesignOptions(stop_when_existing_feasible=True, score_optimizer=unexpected_optimizer),
    )
    assert result.feasible
    np.testing.assert_allclose(result.design, [0.75])
    assert result.evaluations == 1


def test_common_design_binds_optimizer_score_and_constraint_options() -> None:
    """Supplied functions receive keyword options and start from the best sample."""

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
        *,
        marker: int,
    ) -> SubproblemResult:
        observed_markers.add(marker)
        np.testing.assert_allclose(initial_design, [0.75])
        np.testing.assert_allclose([lower_bounds, upper_bounds], [[0.0], [2.0]])
        assert constraint is not None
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
    """Disabling score search retains the best infeasible existing sample."""

    regions = (
        analytical_interval_region(np.array([0.0]), np.array([3.0]), 0.0, 0.5, np.array([[0.25]])),
        analytical_interval_region(np.array([0.0]), np.array([3.0]), 2.5, 3.0, np.empty((0, 1))),
    )
    result = find_common_design(regions, CommonDesignOptions(check_score_optimization=False))
    assert not result.feasible
    np.testing.assert_allclose(result.design, [0.25])


def test_existing_designs_obey_score_and_constraints_without_optimization() -> None:
    """An invalid best result so far cannot hide a satisfying known design."""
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


@pytest.mark.parametrize("proposal", [[2.0], [0.9]])
def test_failed_refinement_preserves_feasible_incumbent(proposal: list[float]) -> None:
    """An outside or constraint-violating refinement preserves .5."""
    region = AnalyticalRegion(Box([0], [1]))

    def optimizer(
        objective: Callable,
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable | None,
    ) -> SubproblemResult:
        """Return the controlled unsuccessful refinement."""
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
    """A finite solver placeholder cannot replace the valid x=.5 witness with rejected x=.9."""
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
    """An inactive requirement stays satisfied while a positive-infinity requirement rejects .9."""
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
    """A custom negative score cannot certify x=.9 outside the physically valid interval."""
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
    """An all-rejected score batch remains an unresolved search miss with raw infinite evidence."""
    result = find_common_design(
        [AnalyticalRegion(Box([0], [1]))],
        CommonDesignOptions(
            score_function=lambda x: np.full(len(x), np.inf),
            score_optimizer=None if default_optimizer else _propose_invalid,
            maximum_iterations=1,
            rng=np.random.default_rng(14),
        ),
    )
    assert not result.feasible
    assert result.search_miss
    assert np.isposinf(result.score)


@pytest.mark.parametrize("channel", ["score", "constraint"])
def test_common_design_nan_remains_a_callback_error(channel: str) -> None:
    """NaN is diagnostic and never becomes an inactive or rejected engineering placeholder."""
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


def test_score_optimizer_receives_finite_placeholders_for_engineering_signals() -> None:
    """The solver sees finite values that keep inactive channels satisfied and rejection violated.

    The raw constraint channels are inactive, rejected, and satisfied. The solver receives one
    extra final channel that is positive because a raw channel is positive infinity. A finite
    score keeps its value.
    """
    received: dict[str, object] = {}

    def recorder(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        **options: object,
    ) -> SubproblemResult:
        """Record the solver-facing objective and constraint values at the midpoint."""
        assert constraint is not None
        received["constraint"] = constraint(np.array([0.5]))
        received["objective"] = objective(np.array([0.5]))
        return SubproblemResult(initial, objective(initial))

    find_common_design(
        [AnalyticalRegion(Box([0], [1]))],
        CommonDesignOptions(
            score_function=lambda x: x[:, 0] ** 2,
            constraint_function=lambda x: np.array([-np.inf, np.inf, -3.0]),
            score_optimizer=recorder,
        ),
    )
    residuals = np.asarray(received["constraint"])
    assert np.all(np.isfinite(residuals))
    assert residuals[0] <= 0
    assert residuals[1] > 0
    assert residuals[-1] > 0
    assert received["objective"] == pytest.approx(0.25, abs=1e-12)


@pytest.mark.parametrize("stop", ["row-cap", "cancellation"])
def test_common_design_stops_report_the_effective_generation_limit(stop: str) -> None:
    """A score-row cap or cancellation keeps the generation limit in effect, two, as budget.

    The supplied ``maxiter=2`` replaces ``maximum_iterations=7`` as the generation limit of the
    default differential-evolution search. One scored row has a positive deficit, so stopping
    retains an unresolved search result. Evaluation count records actual row work; it must not
    replace the generation limit.
    """
    scored_rows = []

    def score(points: np.ndarray) -> np.ndarray:
        """Retain admitted row observations and return a positive unresolved score."""
        scored_rows.extend(points.copy())
        return np.ones(len(points))

    result = find_common_design(
        (BoundingBoxRegion(Box([0.0], [1.0])),),
        CommonDesignOptions(
            known_designs=[[0.25], [0.5], [0.75]],
            check_existing_samples=False,
            maximum_iterations=7,
            score_optimizer_options={"maxiter": 2},
            maximum_evaluations=1 if stop == "row-cap" else 3,
            cancellation=(lambda: bool(scored_rows)) if stop == "cancellation" else None,
            score_function=score,
        ),
    )
    assert result.budget == 2
    assert result.evaluations == 1
    assert not result.feasible and not result.certified_infeasible
    assert result.reason == ("maximum-evaluations" if stop == "row-cap" else "cancelled")
    np.testing.assert_allclose(result.design, [0.25], rtol=0, atol=1e-12)


def test_common_design_score_budget_returns_a_search_miss_without_a_certificate() -> None:
    """Default optimization cannot exceed the total controlled score-row allowance."""
    result = find_common_design(
        [BoundingBoxRegion(Box([0], [1]))],
        CommonDesignOptions(
            score_function=lambda points: np.ones(points.shape[0]),
            maximum_evaluations=3,
            rng=np.random.default_rng(7),
        ),
    )
    assert result.evaluations == 3
    assert result.search_miss
    assert not result.certified_infeasible
    assert result.reason == "maximum-evaluations"


def test_common_design_budget_retains_a_verified_feasible_incumbent() -> None:
    """A bounded caller-supplied search preserves its feasible evaluated witness."""

    def optimizer(objective: object, *args: object, **kwargs: object) -> object:
        """Evaluate a feasible point before requesting another score row."""
        objective(np.array([0.75]))
        objective(np.array([0.25]))
        raise AssertionError("bounded objective must stop before the second score")

    result = find_common_design(
        [BoundingBoxRegion(Box([0], [1]))],
        CommonDesignOptions(
            score_function=lambda points: points[:, 0] - 1,
            constraint_function=lambda point: np.array([0.5 - point[0]]),
            score_optimizer=optimizer,
            maximum_evaluations=1,
        ),
    )
    assert result.feasible
    assert result.evaluations == 1
    np.testing.assert_allclose(result.design, [0.75], atol=1e-12)


def test_common_design_cancellation_stops_before_scoring_known_rows() -> None:
    """Cancellation returns an unresolved result even when known rows are supplied."""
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


def test_scaled_constraints_share_the_explicit_penalty_normalization() -> None:
    """Equivalent scaled inequalities converge to feasible points near x=0.5."""
    for scale in (1.0, 1e-5):
        settings = CommonDesignOptions(
            score_function=lambda x: x[:, 0] - 1,
            constraint_function=lambda x, scale=scale: np.array([scale * (0.5 - x[0])]),
            constraint_penalty=ConstraintPenaltyPolicy(normalization=scale),
            maximum_iterations=20,
            rng=np.random.default_rng(13),
        )
        result = find_common_design([AnalyticalRegion(Box([0], [1]))], settings)
        assert result.feasible
        assert result.score == pytest.approx(-0.5, abs=0.002)


@pytest.mark.parametrize("maximum_iterations", [0, -1, True, 2.0])
def test_common_design_options_reject_an_invalid_iteration_limit(
    maximum_iterations: object,
) -> None:
    """The options record rejects a generation limit that is not a positive integer."""
    with pytest.raises(ValueError, match="maximum_iterations"):
        CommonDesignOptions(maximum_iterations=maximum_iterations)  # type: ignore[arg-type]


def test_common_design_search_takes_only_an_options_record() -> None:
    """A mapping is not a search configuration."""
    with pytest.raises(TypeError, match="options"):
        find_common_design(_family_fixture(), {"known_designs": [[0.1]]})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "workflow",
    [
        clique_compatible_groups,
        exhaustive_score_compatible_groups,
        worst_incompatible_score_groups,
        validate_component_commonality,
    ],
)
def test_grouping_common_design_accepts_only_options_or_a_finder(workflow: Callable) -> None:
    """A value that is neither options nor a finder function is rejected before any search."""
    with pytest.raises(TypeError, match="common_design"):
        workflow(_family_fixture(), common_design=3)


def test_interval_commonality_and_grouping() -> None:
    """Share the first two intervals and assign the third interval its own group.

    Their common interval is [0.5, 1.0], from the largest lower and smallest upper bounds.
    The third interval [2.0, 3.0] is disjoint, so at least two groups are necessary.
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
    """Every assigned common interval restricts its original interval."""
    intervals = np.array([[0.0, 2.0], [1.0, 3.0]])
    grouped = group_intervals(intervals)
    assert len(grouped.assignment.groups) == 2
    assert grouped.assignment.groups[0] != grouped.assignment.groups[1]
    np.testing.assert_allclose(grouped.bounds, [[0.0, 2.0], [1.0, 3.0]], atol=1e-12)
    for variant, group in enumerate(grouped.assignment.groups):
        assert grouped.bounds[0, group] >= intervals[0, variant]
        assert grouped.bounds[1, group] <= intervals[1, variant]


def test_interval_grouping_handles_closed_and_degenerate_intervals() -> None:
    """Closed endpoints can share, including a singleton degenerate interval."""

    closed = group_intervals(np.array([[0.0, 1.0], [1.0, 2.0]]))
    assert closed.assignment.groups == (0, 0)
    np.testing.assert_allclose(closed.bounds, [[1.0], [1.0]])
    degenerate = group_intervals(np.array([[2.0], [2.0]]))
    assert degenerate.assignment.groups == (0,)
    np.testing.assert_allclose(degenerate.bounds, [[2.0], [2.0]])


def test_box_commonality_uses_every_component_dimension() -> None:
    """Reject sharing when one coordinate has disjoint intervals.

    The first coordinate intersects at [0.5, 1.0], but the second has [0, 1] and [2, 3].
    A common multidimensional design must satisfy every coordinate simultaneously.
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
    """The box heuristic handles component dimensions together."""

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

    With A = [0, 3] x [2, 3], B = [2, 3] x [0, 1], and C = A, the first coordinate chooses the
    endpoint 2 from B, and the second keeps only A and C. Their intersection is [0, 3] x [2, 3].
    """
    # Each box is (lower vector, upper vector); the stack has shape (2, n_dimensions, n_variants).
    a_box, b_box = ([0.0, 2.0], [3.0, 3.0]), ([2.0, 0.0], [3.0, 1.0])
    boxes = np.stack([np.array(box) for box in (a_box, b_box, a_box)], axis=2)
    grouping = group_boxes(boxes, ((0, 1),))[0]
    assert grouping.assignment.groups == (0, 1, 0)
    np.testing.assert_allclose(grouping.bounds[:, :, 0], [[0.0, 2.0], [3.0, 3.0]])
    np.testing.assert_allclose(grouping.bounds[:, :, 1], [[2.0, 0.0], [3.0, 1.0]])


def test_box_commonality_and_grouping_match_each_component_independently() -> None:
    """Independent interval intersections determine each component's shared bounds."""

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
def test_box_patterns_reject_complex_and_nonbinary_values(entry: object) -> None:
    """Both interval and multidimensional commonality validate raw binary patterns."""
    boxes = np.array([[0, 0], [1, 1]])
    if entry is box_commonality:
        boxes = boxes[:, None, :]
    for pattern in ([[2, 1]], [[np.nan, 1]], [[1 + 0j, 0j]]):
        with pytest.raises(ValueError, match="patterns"):
            entry(boxes, patterns=np.asarray(pattern))


def test_box_commonality_honors_the_public_pattern_limit() -> None:
    """Implicit box and interval pattern generation shares the public guard."""

    intervals = np.vstack((np.zeros(3), np.ones(3)))
    with pytest.raises(OverflowError, match="limit"):
        interval_commonality(intervals, maximum_patterns=6)
    with pytest.raises(OverflowError, match="limit"):
        box_commonality(intervals[:, None, :], maximum_patterns=6)


def test_component_commonality_limits_precede_search() -> None:
    """Exhaustive component subset workflows reject work before search calls."""

    finder_calls = 0

    def finder(*args: object, **kwargs: object) -> CommonDesignResult:
        nonlocal finder_calls
        finder_calls += 1
        raise AssertionError("common-design search called before subset preflight")

    regions = tuple(BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(16))
    with pytest.raises(OverflowError, match="100-item limit"):
        score_compatible_groups(
            regions,
            common_design=finder,
            maximum_patterns=100,
        )
    with pytest.raises(OverflowError, match="100-item limit"):
        validate_component_commonality(
            regions,
            common_design=finder,
            maximum_patterns=100,
        )
    assert finder_calls == 0


def test_product_family_accepts_native_solution_space_regions() -> None:
    """No adapter is needed between solution space and product-family regions."""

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
    """Level-wise validation preserves valid and minimal failed patterns."""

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
    """Search misses are retryable uncertainty rather than subset proofs."""
    region = AnalyticalRegion(Box([0.0], [1.0]))

    def finder(regions: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Return a feasible pair while leaving singleton search unresolved."""
        return CommonDesignResult(
            len(regions) > 1, np.array([0.5]) if len(regions) > 1 else None, 0, 0
        )

    result = validate_component_commonality([region, region], common_design=finder)
    assert any(np.all(pattern) for pattern in result.patterns)


def test_inconclusive_commonality_miss_remains_retryable() -> None:
    """A bounded miss remains retryable when the same finder later succeeds."""
    regions = [AnalyticalRegion(Box([0], [1]))]
    cache = SearchCache()
    state = {"found": False}

    def finder(selected: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Report bounded misses until a feasible witness becomes available."""
        return CommonDesignResult(
            state["found"], np.array([0.5]) if state["found"] else None, -1, 0
        )

    first = validate_component_commonality(regions, common_design=finder, cache=cache)
    assert first.patterns.shape[0] == 0
    state["found"] = True
    second = validate_component_commonality(regions, common_design=finder, cache=cache)
    np.testing.assert_array_equal(second.patterns, [[True]])


def test_commonality_cache_accepts_raw_inactive_scores_for_valid_membership() -> None:
    """A verified witness with an inactive score remains usable in commonality qualification."""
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


@pytest.mark.parametrize(
    "workflow",
    [
        clique_compatible_groups,
        exhaustive_score_compatible_groups,
        worst_incompatible_score_groups,
        validate_component_commonality,
    ],
)
def test_public_cache_obeys_changed_constraint_policy(workflow: Callable) -> None:
    """Changing constraints on unchanged regions invalidates cached witnesses."""
    regions = [AnalyticalRegion(Box([0], [1])), AnalyticalRegion(Box([0], [1]))]
    cache = SearchCache()
    first = CommonDesignOptions(score_optimizer=_return_constraint_point)
    workflow(regions, common_design=first, cache=cache)
    second = CommonDesignOptions(
        score_optimizer=_return_constraint_point,
        constraint_function=lambda x: np.array([0.9 - x[0]]),
    )
    result = workflow(regions, common_design=second, cache=cache)
    designs = np.asarray(result.designs)
    assert designs.size > 0
    assert np.all(designs >= 0.9)


def test_clique_random_and_score_heuristics_return_feasible_covers() -> None:
    """Clique, random, and score grouping return feasible covers of the variants."""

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
    score = score_compatible_groups(regions)
    for result in (clique, random, score):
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


@pytest.mark.parametrize(
    "group",
    [clique_compatible_groups, exhaustive_score_compatible_groups, worst_incompatible_score_groups],
)
def test_empty_regions_do_not_receive_fabricated_feasible_covers(
    group: Callable[..., object],
) -> None:
    """A failed search in an empty analytical region reports unresolved input."""
    region = AnalyticalRegion(Box([0.0], [1.0]), lambda x: np.ones(len(x)))
    with pytest.raises(ValueError, match="common_design"):
        group(
            [region],
            common_design=lambda regions: CommonDesignResult(False, None, np.inf, 0),
        )


@pytest.mark.parametrize(
    "group",
    [
        clique_compatible_groups,
        exhaustive_score_compatible_groups,
        worst_incompatible_score_groups,
        random_compatible_groups,
    ],
)
def test_canonical_group_labels_keep_witnesses_with_their_variants(group: object) -> None:
    """Group discovery order may differ from variant-first canonical label order."""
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
    """Automatic method thresholds cannot be reversed."""

    with pytest.raises(ValueError, match="threshold"):
        CliqueSearchOptions(
            auto_repeat_search_maximum_variants=9,
            auto_depth_level_maximum_variants=8,
        )


def test_clique_auto_thresholds_select_three_method_ranges() -> None:
    """Two thresholds divide variant counts into three automatic method ranges.

    Counts up to two use repeat search; three or four use depth-level search.
    Larger counts use pure backtracking.
    """

    options = CliqueSearchOptions(
        auto_repeat_search_maximum_variants=2, auto_depth_level_maximum_variants=4
    )
    assert options.resolve(2) == CliqueSelectionMethod.REPEAT_SEARCH
    assert options.resolve(3) == CliqueSelectionMethod.DEPTH_LEVEL
    assert options.resolve(5) == CliqueSelectionMethod.PURE_BACKTRACKING


def test_clique_auto_selection_is_exercised_for_every_method() -> None:
    """Automatic thresholds drive the actual clique algorithm, not just resolution."""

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
    """Clique searches route the same common-design configuration as score search."""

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
    """Every explicit method rejects a failed singleton witness search."""

    region = BoxRegion(np.array([2.0]), np.array([3.0]))

    def infeasible_finder(
        selected: tuple[BoxRegion, ...],
    ) -> CommonDesignResult:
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

    All three intervals share [0, 1], so geometry does not prove the triple infeasible.
    The injected finder deliberately returns an unresolved search miss for that triple.
    """

    regions = tuple(BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(3))

    def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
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

    Bit i in each mask admits site i. Site zero covers variants 0, 2, 4, and 5;
    site two covers variants 0, 1, and 3. These two witnesses cover all six variants.
    Variant 4 admits only site zero, while variant 3 admits sites two and three.
    They cannot share one witness, so two groups are necessary.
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


@pytest.mark.parametrize("method", ["pure-backtracking", "depth-level", "repeat-search"])
def test_unresolved_pairs_remain_eligible_for_a_joint_witness(method: str) -> None:
    """A pair search miss cannot exclude a verified three-product common design."""
    regions = [AnalyticalRegion(Box([0], [1])) for _ in range(3)]

    def finder(selected: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Miss pair searches and verify the literal midpoint for other group sizes."""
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
    np.testing.assert_allclose(result.designs[0], [0.5], atol=1e-12)


@pytest.mark.parametrize("method", ["pure-backtracking", "depth-level", "repeat-search"])
@pytest.mark.parametrize(("number_variants", "expected_fallbacks"), [(3, 2), (1, 0)])
def test_clique_fallback_counts_completed_passes_including_cached_queries(
    method: str,
    number_variants: int,
    expected_fallbacks: int,
    singleton_witness_problem: tuple[tuple[BoundingBoxRegion, ...], Callable],
) -> None:
    """Three unresolved variants require two fallback passes; a lone variant requires none.

    Each pass counts once after completing a singleton query while several variants remain.
    Repeating the same public operation with its cache still completes those selection passes.
    """
    available, finder = singleton_witness_problem
    regions = available[:number_variants]
    first = clique_compatible_groups(
        regions, common_design=finder, options=CliqueSearchOptions(method=method)
    )
    assert first.complete
    assert first.assignment.groups == tuple(range(number_variants))
    assert first.diagnostics.singleton_fallbacks == expected_fallbacks
    for index, region in enumerate(regions):
        assert region.classify(first.designs[first.assignment.groups[index]][None, :]).is_inside[0]
    repeated = clique_compatible_groups(
        regions,
        common_design=finder,
        cache=first.cache,
        options=CliqueSearchOptions(method=method),
    )
    assert repeated.complete
    assert repeated.diagnostics.singleton_fallbacks == 2 * expected_fallbacks
    assert repeated.diagnostics.cache_hits > first.diagnostics.cache_hits


@pytest.mark.parametrize("stop", ["query-cap", "cancellation"])
def test_clique_interrupted_at_singleton_admission_does_not_count_fallback(stop: str) -> None:
    """A completed pair proof followed by denied singleton admission produces no fallback count.

    The two admitted intervals [0.2, 0.3] and [0.7, 0.8] are disjoint inside a shared proposal box.
    Their joint search supplies a manual infeasibility certificate. A one-query cap or cancellation
    then stops the first singleton query. A stop before the singleton query cannot count either.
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
        """Certify disjoint intervals; a singleton uses its admitted literal site."""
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
            maximum_common_design_evaluations=1 if stop == "query-cap" else None,
            cancellation=(lambda: joint_completed) if stop == "cancellation" else None,
        ),
    )
    assert joint_completed
    assert not result.complete
    assert result.diagnostics.singleton_fallbacks == 0


def test_clique_search_caps_actual_finder_work_and_reports_unresolved_variants() -> None:
    """A partial cover never fabricates witnesses for work that was not performed."""
    observed: list[int] = []

    def finder(regions: Sequence[RegionQuery]) -> CommonDesignResult:
        """Record actual configured function searches while supplying valid interval evidence."""
        observed.append(len(regions))
        return _intersection_finder(regions)

    result = clique_compatible_groups(
        _family_fixture(),
        common_design=finder,
        options=CliqueSearchOptions(maximum_common_design_evaluations=1),
    )
    assert len(observed) <= 1
    assert not result.complete
    assert set(result.unresolved_variants) == {0, 1, 2}
    assert result.termination_reason == "common-design-budget-exhausted"


def test_clique_cancellation_returns_a_truthful_empty_cover() -> None:
    """Cancellation before any search leaves all supplied variants unresolved."""
    result = clique_compatible_groups(
        _family_fixture(), options=CliqueSearchOptions(cancellation=lambda: True)
    )
    assert not result.complete and not result.assignment.groups
    assert set(result.unresolved_variants) == {0, 1, 2}
    assert result.termination_reason == "cancelled"


def test_random_grouping_empty_input_returns_no_groups_or_designs() -> None:
    """An empty variant set yields an empty assignment and no group designs."""

    empty = random_compatible_groups(())
    assert empty.assignment.groups == ()
    assert empty.designs == ()


def test_random_grouping_samples_small_boxes_in_a_large_domain() -> None:
    """Boxes [0.4, 0.5]^5 and [0.45, 0.55]^5 in the domain [0, 1]^5 form one group.

    Samples from the proposal envelope [0.4, 0.55]^5 hit the shared box [0.45, 0.5]^5 with
    probability (1/3)^5, about 41 of the 10,000 default samples. The domain itself would give
    probability 0.05^5, about 3e-7 per sample.
    """
    domain = Box(np.zeros(5), np.ones(5))
    regions = [
        BoundingBoxRegion(domain, Box(np.full(5, 0.40), np.full(5, 0.50))),
        BoundingBoxRegion(domain, Box(np.full(5, 0.45), np.full(5, 0.55))),
    ]
    result = random_compatible_groups(regions, rng=np.random.default_rng(0))
    assert result.complete
    assert result.assignment.groups == (0, 0)
    assert all(region.classify(result.designs[0][None, :]).is_inside[0] for region in regions)
    np.testing.assert_allclose(result.bounds[0], [np.full(5, 0.45), np.full(5, 0.5)])


def test_random_grouping_forwards_sampler_options() -> None:
    """Custom samplers receive their configured positional options."""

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
    """Controlled equally frequent patterns use scores to select feasible groups."""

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
    """Equal pattern frequency selects the better -0.5 score; larger frequency keeps priority."""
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
        lower: np.ndarray, upper: np.ndarray, count: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Provide asymmetric observed scores, then the remaining interval's midpoint."""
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
    """Unavailable witnesses exhaust the explicitly configured sampling budget."""

    retry_calls = 0

    def infeasible_sampler(
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        number_samples: int,
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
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


def test_random_grouping_reports_a_partial_cover_when_classification_work_is_capped() -> None:
    """Random grouping counts row-region cells before the requested batch."""
    result = random_compatible_groups(
        _family_fixture(),
        options=RandomGroupingOptions(number_samples=2, maximum_classification_cells=5),
    )
    assert not result.complete
    assert result.diagnostics.design_point_evaluations <= 5
    assert set(result.unresolved_variants) == {0, 1, 2}
    assert result.termination_reason == "classification-budget-exhausted"


@pytest.mark.parametrize("batch_kind", ["numeric", "object", "list"])
def test_oversized_sampler_is_rejected_before_region_classification(batch_kind: str) -> None:
    """Reject oversized batches before library conversion or region classification."""

    class UnconvertedValue:
        """Fail if invalid batch objects reach library-owned numeric conversion."""

        def __float__(self) -> float:
            """An oversized batch must be rejected before numeric conversion."""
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

        def classify(self, samples: np.ndarray) -> RegionClassification:
            """An invalid sampler batch must not reach native region classification."""
            pytest.fail("oversized sampler reached region classification")

    with pytest.raises(ValueError, match="number_samples"):
        random_compatible_groups(
            [UnqueriedRegion(1.0)],
            options=RandomGroupingOptions(number_samples=1, maximum_classification_cells=1),
            sampler=lambda lower, upper, count, rng: batch,
        )


def test_score_heuristic_removes_worst_and_forwards_options() -> None:
    """The least-compatible variant is removed and every retry is configured."""

    regions = (
        IntervalRegion(0.0, 1.0),
        IntervalRegion(0.5, 1.5),
        IntervalRegion(2.0, 3.0),
    )
    markers: list[int] = []

    def optimizer(
        objective: Callable[[FloatArray], float],
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        *,
        marker: int,
    ) -> SubproblemResult:
        del initial, constraint
        markers.append(marker)
        candidates = np.array([[0.75], [2.5]])
        candidates = candidates[np.all((candidates >= lower) & (candidates <= upper), axis=1)]
        costs = np.array([objective(candidate) for candidate in candidates])
        index = int(np.argmin(costs))
        return SubproblemResult(candidates[index], float(costs[index]), marker)

    options = CommonDesignOptions(
        check_existing_samples=False,
        score_optimizer=optimizer,
        score_optimizer_options={"marker": 17},
        use_variant_score=False,
    )
    result = worst_incompatible_score_groups(
        regions,
        common_design=options,
    )
    assert result.assignment.groups == (0, 0, 1)
    np.testing.assert_allclose(result.designs, [[0.75], [2.5]])
    assert markers
    assert set(markers) == {17}


def test_reliable_exhaustive_score_search_remains_the_default() -> None:
    """The public interface defaults to the explicitly named built-in Python search."""

    regions = (IntervalRegion(0.0, 1.0), IntervalRegion(0.5, 1.5))
    default = score_compatible_groups(regions, rng=np.random.default_rng(4))
    explicit = score_compatible_groups(
        regions,
        method=ScoreGroupingMethod.EXHAUSTIVE,
        rng=np.random.default_rng(4),
    )
    assert default.assignment == explicit.assignment
    np.testing.assert_allclose(default.designs, explicit.designs)
    assert default.assignment.groups == (0, 0)
    assert len(default.designs) == 1
    assert np.all(np.asarray(default.designs) >= 0.5)
    assert np.all(np.asarray(default.designs) <= 1.0)


def test_score_grouping_exposes_inner_common_design_options() -> None:
    """The improved subset search can configure its common-design checks."""

    regions = (
        BoxRegion(np.array([0.0]), np.array([1.0])),
        BoxRegion(np.array([0.25]), np.array([1.25])),
        BoxRegion(np.array([2.0]), np.array([3.0])),
    )
    result = score_compatible_groups(
        regions,
        common_design=CommonDesignOptions(
            known_designs=np.array([[0.5], [2.5]]),
            check_existing_samples=False,
            check_score_optimization=False,
        ),
    )
    assert result.assignment.groups == (0, 0, 1)
    np.testing.assert_allclose(result.designs, [[0.5], [2.5]])
