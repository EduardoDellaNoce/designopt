"""Test the component solution space optimization (SSO) workflow.

The component workflow keeps one candidate region per component. It samples designs inside all
regions, labels the designs, and trims the regions. Each test controls the samples and deficits.
It checks the returned regions and the result signals, such as the termination reason.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Never

import numpy as np
import pytest

from designopt.core import DesignEvaluation
from designopt.core.arrays import FloatArray
from designopt.core.geometry import Box
from designopt.sso import (
    BoundingBoxRegion,
    CandidateRegion,
    ComponentLayout,
    ComponentOptimizationResult,
    ComponentSsoOptions,
    ComponentTrimResult,
    ConvexHullRegion,
    CornerRemovalRegion,
    CornerTrimmingOptions,
    GeometryWorkPolicy,
    GrowthRateUpdate,
    LeannessPolicy,
    MappingEvaluator,
    PlanarCut,
    PlanarRegion,
    PlanarTrimmingOptions,
    SamplingControls,
    SamplingResult,
    ShapeSamplingControls,
    ShapeType,
    optimize_components,
    postprocess_components,
    sample_individual_feasible,
)
from designopt.sso.batch import (
    sso_stochastic_options,
)
from designopt.sso.models import SsoTerminationReason
from designopt.sso.regions import GeometryUnavailableError
from designopt.sso.regions.base import TrimmingGeometryUnavailableError


def accepted(samples: FloatArray) -> DesignEvaluation:
    """Accept every design through a satisfied performance requirement."""
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def _good(points: np.ndarray) -> DesignEvaluation:
    """Return strictly good, physically feasible labels for every controlled row."""
    return DesignEvaluation(-np.ones((len(points), 1)), -np.ones((len(points), 1)))


def _fixed_candidate_sampler(points: np.ndarray) -> Callable[..., SamplingResult]:
    """Return a candidate sampler that supplies the same controlled rows on every call."""

    def sampler(
        regions: object,
        layout: object,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return the controlled rows and no padding."""
        return SamplingResult(points, np.empty((0, points.shape[1])), count, 1)

    return sampler


class CountingThresholdEvaluator:
    """Record batch sizes and label designs by their first coordinate."""

    def __init__(self, *, all_acceptable: bool = False) -> None:
        """Initialize an evaluator with optional all-acceptable performance."""

        self.all_acceptable = all_acceptable
        self.batch_sizes: list[int] = []

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return performance and physical deficits for one sample batch."""

        self.batch_sizes.append(samples.shape[0])
        performance = (
            np.full(samples.shape[0], -1.0) if self.all_acceptable else samples[:, 0] - 0.5
        )
        physical = samples[:, 0] - 0.5 if self.all_acceptable else np.full(samples.shape[0], -1.0)
        return DesignEvaluation(performance[:, None], physical[:, None])


class FixedComponentSampler:
    """Return repeatable evaluated and padding designs."""

    def __init__(self, *, padding: np.ndarray | None = None) -> None:
        """Store an optional fixed padding array."""

        self.padding = np.empty((0, 2)) if padding is None else padding

    def __call__(
        self,
        regions: Sequence[object],
        layout: ComponentLayout,
        number_samples: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Generate alternating accepted and rejected evaluated rows."""

        del regions, rng, controls
        base = np.array([[0.2, 0.2], [0.8, 0.8]])
        samples = np.resize(base, (number_samples, layout.dimension))
        return SamplingResult(samples, self.padding.copy(), number_samples, 1)


class RecordingComponentTrimmer:
    """Record trimming inputs while preserving all candidate regions."""

    def __init__(self) -> None:
        """Initialize empty call storage."""

        self.calls: list[tuple[np.ndarray, np.ndarray]] = []

    def __call__(
        self,
        samples: object,
        is_viable: object,
        order: object,
        regions: Sequence[object],
        layout: ComponentLayout,
        **kwargs: object,
    ) -> ComponentTrimResult:
        """Record sample and viability arrays and return unchanged regions."""

        del order, layout, kwargs
        points = np.asarray(samples, dtype=float)
        viable = np.asarray(is_viable, dtype=bool)
        self.calls.append((points.copy(), viable.copy()))
        measures = np.asarray(
            [
                region.sampling_box.measure if region.measure is None else float(region.measure)
                for region in regions
            ]
        )
        return ComponentTrimResult(tuple(regions), measures, tuple(None for _ in regions))


class AllBadEvaluator:
    """Reject every supplied sample using a positive performance deficit."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return a strictly positive deficit for every supplied sample."""

        return DesignEvaluation(
            np.ones((samples.shape[0], 1)),
            np.empty((samples.shape[0], 0)),
        )


_UNIT_SQUARE = Box(np.zeros(2), np.ones(2))
_TWO_COMPONENTS = ComponentLayout((np.array([0]), np.array([1])), 2)
_NO_ITERATIONS = ComponentSsoOptions(
    maximum_exploration_iterations=0, maximum_consolidation_iterations=0
)


def test_initial_component_regions_must_stay_in_the_declared_domain() -> None:
    """A supplied region cannot evaluate an undeclared component coordinate."""
    with pytest.raises(ValueError, match="design space"):
        optimize_components(
            lambda x: x,
            (PlanarRegion(Box([2], [3])),),
            Box([0], [1]),
            ComponentLayout((np.array([0]),), 1),
        )


@pytest.mark.parametrize("value", [(0.3, 0.4), [0.3, 0.4], np.array([0.3, 0.4])])
def test_numeric_component_initial_points_use_the_box_contract(value: object) -> None:
    """Equivalent tuple, list, and ndarray point forms initialize the same point geometry."""
    result = optimize_components(
        accepted,
        value,
        _UNIT_SQUARE,
        ComponentLayout((np.array([0, 1]),), 2),
        options=_NO_ITERATIONS,
    )
    np.testing.assert_allclose(
        result.candidate_regions[0].sampling_box.as_array(), [[0.3, 0.4], [0.3, 0.4]], atol=1e-12
    )


def test_point_seed_with_zero_growth_raises_before_sampling() -> None:
    """Zero growth keeps a point seed a point, so exploration cannot start."""
    evaluated: list[int] = []

    def model(designs: FloatArray) -> DesignEvaluation:
        """Record each evaluated batch."""
        evaluated.append(len(designs))
        return accepted(designs)

    with pytest.raises(ValueError, match="zero-width interval"):
        optimize_components(
            model,
            [0.5, 0.5],
            _UNIT_SQUARE,
            ComponentLayout((np.array([0, 1]),), 2),
            options=ComponentSsoOptions(
                maximum_exploration_iterations=2,
                maximum_consolidation_iterations=0,
                growth_rate=0.0,
                adaptive_growth=False,
            ),
        )
    assert evaluated == []


def test_mixed_numeric_and_region_initialization_is_rejected() -> None:
    """A mixed sequence fails at initialization before region evaluation."""
    with pytest.raises(ValueError, match="mixed"):
        optimize_components(
            accepted,
            (BoundingBoxRegion(Box([0], [1])), 0.5),
            Box([0], [1]),
            ComponentLayout((np.array([0]),), 1),
            options=_NO_ITERATIONS,
        )


def test_mixed_factories_initialize_in_declared_component_coordinates() -> None:
    """Distinct factory policies and seeds follow a nontrivial component layout."""
    domain = Box(np.zeros(4), np.ones(4))
    seed = Box(np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.9, 0.8, 0.7, 0.6]))
    layout = ComponentLayout((np.array([2, 0]), np.array([3, 1])), 4)
    options = ComponentSsoOptions(
        maximum_exploration_iterations=0,
        maximum_consolidation_iterations=0,
        candidate_factories=(
            partial(BoundingBoxRegion, trimming_options=PlanarTrimmingOptions(trimming_slack=0.25)),
            partial(
                CornerRemovalRegion, trimming_options=CornerTrimmingOptions(corners_to_test="away")
            ),
        ),
    )
    regions = optimize_components(accepted, seed, domain, layout, options=options).candidate_regions
    np.testing.assert_allclose(regions[0].sampling_box.as_array(), [[0.3, 0.1], [0.7, 0.9]])
    np.testing.assert_allclose(regions[1].sampling_box.as_array(), [[0.4, 0.2], [0.6, 0.8]])
    first_removed, first_payload = regions[0].propose_trimming(
        [[0.4, 0.2], [0.6, 0.8]], 0, [False, True]
    )
    second_removed, second_payload = regions[1].propose_trimming(
        [[0.45, 0.3], [0.55, 0.7]], 0, [False, True]
    )
    assert np.all(first_removed[0])
    np.testing.assert_array_equal(second_removed, [[True], [False]])
    assert first_payload[0].anchor[0] == pytest.approx(0.55, abs=1e-12)
    np.testing.assert_array_equal(second_payload[0].corner_direction, [False, False])


@pytest.mark.parametrize(
    "constructor",
    [
        None,
        BoundingBoxRegion,
        ConvexHullRegion,
        CornerRemovalRegion,
    ],
)
@pytest.mark.parametrize("seed", [Box([0.4, 0.4], [0.6, 0.6]), [0.5, 0.5]])
def test_all_good_component_seeds_expand_and_clip(
    constructor: Callable[..., object] | None, seed: object
) -> None:
    """Default and advertised region factories explore outside box/point seeds."""
    result = optimize_components(
        _good,
        seed,
        Box([0, 0], [1, 1]),
        ComponentLayout(([0, 1],), 2),
        options=ComponentSsoOptions(
            candidate_factories=constructor,
            maximum_exploration_iterations=3,
            maximum_consolidation_iterations=0,
            number_samples=8,
            growth_rate=0.2,
            adaptive_growth=False,
            apply_leanness=LeannessPolicy.NEVER,
            use_shape_samples_exploration=False,
            save_evaluated_samples=True,
        ),
        rng=7,
    )
    region = result.candidate_regions[0]
    assert np.all(region.sampling_box.lower < 0.4)
    assert np.all(region.sampling_box.upper > 0.6)
    assert np.all(region.sampling_box.lower >= 0)
    assert np.all(region.sampling_box.upper <= 1)
    assert any(
        np.any(item.evaluated_samples < 0.4) or np.any(item.evaluated_samples > 0.6)
        for item in result.iterations
    )
    assert not region.classify([[-0.1, 0.5], [1.1, 0.5]]).is_inside.any()


def test_component_optimizer_runs() -> None:
    """The component workflow retains viable rows and excludes a separable reject."""

    domain = Box(np.zeros(2), np.ones(2))
    layout = ComponentLayout((np.array([0]), np.array([1])), 2)

    def threshold(samples: np.ndarray) -> DesignEvaluation:
        """Make the first coordinate's upper half unacceptable."""
        return DesignEvaluation(samples[:, :1] - 0.5, np.empty((len(samples), 0)))

    def candidate_samples(
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return three known fractional x positions inside the current box."""
        del layout, count, rng, controls
        interval = regions[0].sampling_box
        x_values = interval.lower[0] + np.array([0.2, 0.4, 0.9]) * interval.lengths[0]
        points = np.column_stack((x_values, np.full(3, 0.3)))
        return SamplingResult(points, np.empty((0, 2)), 3, 1)

    options = ComponentSsoOptions(
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=1,
        number_samples=3,
        use_padding=False,
        use_shape_samples_exploration=False,
        use_shape_samples_consolidation=False,
        candidate_sampler=candidate_samples,
        save_evaluated_samples=True,
        save_evaluation=True,
        apply_leanness=LeannessPolicy.NEVER,
    )
    result = optimize_components(
        threshold,
        domain,
        domain,
        layout,
        options=options,
        rng=np.random.default_rng(5),
    )
    assert len(result.candidate_regions) == 2
    assert len(result.iterations) == 2
    probes = np.array([[0.2, 0.3], [0.4, 0.3], [0.9, 0.3]])
    membership = np.ones(3, dtype=bool)
    for region, indices in zip(result.candidate_regions, layout.indices, strict=True):
        membership &= region.classify(probes[:, indices]).is_inside
        assert np.all(domain.lower[indices] <= region.sampling_box.lower)
        assert np.all(region.sampling_box.upper <= domain.upper[indices])
    np.testing.assert_array_equal(membership, [True, True, False])
    first_record = result.iterations[0]
    assert first_record.evaluation is not None
    np.testing.assert_allclose(
        first_record.evaluation.performance_deficit[:, 0],
        [-0.3, -0.1, 0.4],
        rtol=0,
        atol=1e-12,
    )


@pytest.fixture(scope="module")
def default_component_run() -> ComponentOptimizationResult:
    """Run the default component options on two independent interval requirements.

    The requirements x0**2 <= 1 and x1**2 <= 0.25 give exact intervals of length 2 and 1.
    One module-scoped run serves the quality and termination tests.
    """
    evaluator = MappingEvaluator(
        lambda designs: np.column_stack((designs[:, 0] ** 2, designs[:, 1] ** 2)),
        performance_upper=np.array([1.0, 0.25]),
    )
    return optimize_components(
        evaluator,
        np.array([0.0, 0.0]),
        Box(np.array([-2.0, -1.0]), np.array([2.0, 1.0])),
        ComponentLayout((np.array([0]), np.array([1])), dimension=2),
        options=ComponentSsoOptions(),
        rng=np.random.default_rng(19),
    )


def test_component_run_with_default_options_approaches_the_exact_product_space(
    default_component_run: ComponentOptimizationResult,
) -> None:
    """The seeded default run keeps component lengths within five percent of 2 and 1."""
    assert default_component_run.final_component_measure is not None
    np.testing.assert_allclose(default_component_run.final_component_measure, [2.0, 1.0], rtol=0.05)


def test_component_run_with_default_options_runs_to_its_iteration_limit(
    default_component_run: ComponentOptimizationResult,
) -> None:
    """Updates keep only the coordinate extrema of earlier evidence, so evidence stays bounded.

    Measure estimates then stay within their sample budget for every iteration. Fixed
    iterations do not stop on purity, so the run ends at its limit. Its status is
    ``consolidation-complete`` when the last consolidation batch met the default purity one,
    and ``iteration-limit`` otherwise.
    """
    last = default_component_run.iterations[-1]
    expected = (
        SsoTerminationReason.CONSOLIDATION_COMPLETE
        if last.purity >= 1.0
        else SsoTerminationReason.ITERATION_LIMIT
    )
    assert default_component_run.termination_reason is expected
    # The default total is 40 iterations.
    assert len(default_component_run.iterations) == 40


@dataclass(frozen=True, slots=True, eq=False)
class _UnmeasurableCornerRegion(CornerRemovalRegion):
    """Corner region whose measure exceeds a work limit once it holds evidence."""

    @property
    def measure(self) -> float | None:
        """Return the pending box measure, or raise a work-limit error for evidence."""
        if self.definition is None:
            return None if self.sampling_bounds is None else self.sampling_bounds.measure
        raise GeometryUnavailableError("measure exceeds the test budget", status="work-limit")


def test_unmeasurable_regions_keep_the_seed_and_report_work_limit() -> None:
    """Every region with evidence reports that its measure exceeds a work limit.

    No trimmed region can then be measured, so the run keeps the initial point regions and
    records the work-limit evidence of every incomplete trim. Consolidation samples these
    point regions, so its rows are the acceptable seed (0, 0). They are witnesses inside the
    returned regions, so ``no-valid-sample`` does not apply (sso-search:SSO-16). The last
    consolidation batch is pure, so the termination priority names
    ``consolidation-complete`` first; the incomplete trims keep ``work-limit`` second, ahead of
    the iteration limit (sso-search:SSO-07).
    """

    evaluator = MappingEvaluator(
        lambda designs: np.column_stack((designs[:, 0] ** 2, designs[:, 1] ** 2)),
        performance_upper=np.array([1.0, 0.25]),
    )
    domain = Box(np.array([-2.0, -1.0]), np.array([2.0, 1.0]))
    layout = ComponentLayout((np.array([0]), np.array([1])), dimension=2)
    options = ComponentSsoOptions(
        candidate_factories=(_UnmeasurableCornerRegion,) * 2,
        number_samples=50,
        maximum_iterations=6,
    )
    result = optimize_components(
        evaluator,
        np.array([0.0, 0.0]),
        domain,
        layout,
        options=options,
        rng=np.random.default_rng(3),
    )
    assert result.termination_reasons == (
        SsoTerminationReason.CONSOLIDATION_COMPLETE,
        SsoTerminationReason.WORK_LIMIT,
    )
    assert result.has_useful_retained_evidence
    assert not result.iterations[-1].trimming_search_complete
    assert "work-limit" in {item.status for item in result.trimming_geometry_evidence}
    assert result.final_component_measure is not None
    np.testing.assert_allclose(result.final_component_measure, [0.0, 0.0], atol=1e-12)


def test_unavailable_hull_refit_leaves_the_trim_incomplete_and_keeps_the_region() -> None:
    """Removing the rejected row (0, 0.2) leaves the thin triangle as the new inside evidence.

    Its normalized refit fails the facet consistency check, so no removal is available.
    The run keeps the zero-growth box hull, of area 3 * 0.5 = 1.5, with all four rows inside.
    """
    rows = np.array([[-1.0, 0.0], [0.0, 0.0001], [1.0, 0.0], [0.0, 0.2]])
    result = optimize_components(
        MappingEvaluator(lambda designs: designs[:, 1:2], performance_upper=np.array([0.1])),
        Box([-1.5, -0.25], [1.5, 0.25]),
        Box([-2.0, -1.5], [2.0, 1.5]),
        ComponentLayout(([0, 1],), 2),
        options=ComponentSsoOptions(
            candidate_factories=partial(ConvexHullRegion, normalize_variables=True),
            candidate_sampler=_fixed_candidate_sampler(rows),
            number_samples=4,
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=0,
            growth_rate=0.0,
            adaptive_growth=False,
            use_padding=False,
            use_shape_samples_exploration=False,
        ),
        rng=np.random.default_rng(1),
    )
    assert result.termination_reason is SsoTerminationReason.GEOMETRY_UNAVAILABLE
    assert result.iterations[-1].trimming_search_complete is False
    assert {item.status for item in result.trimming_geometry_evidence} == {"hull-consistency"}
    region = result.candidate_regions[0]
    assert region.measure == pytest.approx(1.5, rel=1e-12)
    assert np.all(region.classify(rows).is_inside)


def test_growth_that_cannot_refit_a_hull_stops_with_the_supplied_region() -> None:
    """A plain fit of the thin triangle passes the facet consistency check.

    Zero growth refits the same vertices in unit coordinates, where the check fails.
    The run therefore stops before it evaluates a design: it is ``not-run``, and the
    unavailable geometry that stopped it follows in ``termination_reasons``.
    """
    domain = Box([-2.0, -1.5], [2.0, 1.5])
    plain = ConvexHullRegion.fit(domain, [[-1.0, 0.0], [0.0, 0.0001], [1.0, 0.0]], [True] * 3)
    region = replace(plain, normalize_variables=True)
    evaluated: list[int] = []

    def model(designs: FloatArray) -> FloatArray:
        """Record each evaluated batch."""
        evaluated.append(len(designs))
        return designs[:, 1:2]

    result = optimize_components(
        MappingEvaluator(model, performance_upper=np.array([0.8])),
        (region,),
        domain,
        ComponentLayout(([0, 1],), 2),
        options=ComponentSsoOptions(
            number_samples=4,
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=0,
            growth_rate=0.0,
            adaptive_growth=False,
        ),
        rng=np.random.default_rng(1),
    )
    assert result.termination_reasons == (
        SsoTerminationReason.NOT_RUN,
        SsoTerminationReason.GEOMETRY_UNAVAILABLE,
    )
    assert evaluated == []
    assert result.iterations == ()
    assert result.candidate_regions == (region,)


def test_previous_evaluations_are_reused_without_reevaluation() -> None:
    """Combine prior labels for trimming while evaluating only new rows."""

    evaluator = CountingThresholdEvaluator()
    trimmer = RecordingComponentTrimmer()
    options = ComponentSsoOptions(
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=1,
        number_samples=2,
        candidate_sampler=FixedComponentSampler(),
        trimmer=trimmer,
        reuse_previous_samples=True,
        use_shape_samples_exploration=False,
        use_shape_samples_consolidation=False,
        apply_leanness=LeannessPolicy.NEVER,
    )
    result = optimize_components(
        evaluator,
        _UNIT_SQUARE,
        _UNIT_SQUARE,
        _TWO_COMPONENTS,
        options=options,
    )
    assert sum(evaluator.batch_sizes) == 4
    assert trimmer.calls
    assert any(points.shape[0] == 4 for points, _ in trimmer.calls)
    for points, viable in trimmer.calls:
        assert np.all(_UNIT_SQUARE.classify(points)[0])
        np.testing.assert_array_equal(viable, points[:, 0] <= 0.5)
        assert np.count_nonzero(viable) * 2 == len(points)
    assert [item.number_evaluated_samples for item in result.iterations] == [2, 2]


def test_padding_is_bounded_supplemented_and_passed_to_trimming() -> None:
    """Supplement retained padding within the requested hard maximum."""

    trimmer = RecordingComponentTrimmer()
    padding = np.array([[0.1, 0.9], [0.9, 0.1]])
    options = ComponentSsoOptions(
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=0,
        number_samples=2,
        minimum_padding=3,
        maximum_padding=3,
        candidate_sampler=FixedComponentSampler(padding=padding),
        trimmer=trimmer,
        use_shape_samples_exploration=False,
        apply_leanness=LeannessPolicy.NEVER,
    )
    result = optimize_components(
        CountingThresholdEvaluator(),
        _UNIT_SQUARE,
        _UNIT_SQUARE,
        _TWO_COMPONENTS,
        options=options,
        rng=np.random.default_rng(2),
    )
    assert trimmer.calls[0][0].shape[0] == 5
    assert not np.any(trimmer.calls[0][1][-3:])
    assert result.iterations[0].number_padding_samples_generated == 3
    assert result.iterations[0].number_padding_samples_used == 3
    metrics = postprocess_components(result)
    np.testing.assert_array_equal(metrics.generated_padding, [3])
    np.testing.assert_array_equal(metrics.used_padding, [3])
    np.testing.assert_allclose(metrics.padding_ratio, [0.6])


def test_component_adaptive_growth_uses_the_supplied_factor() -> None:
    """The supplied half-factor reduces the next exploration growth rate from 0.1 to 0.05.

    The seed [0.25, 0.75]**2 grows to [0.15, 0.85]**2, so the product measure increases from
    0.25 to 0.49 and the accepted batch adapts the rate. Half of the rows are acceptable.
    """

    adaptation_calls: list[float] = []

    def halve_growth(
        purity: float,
        target: float,
        dimension: int,
        acceptable_fraction: float,
    ) -> float:
        """Return a repeatable growth factor and record the purity."""

        del target, dimension, acceptable_fraction
        adaptation_calls.append(purity)
        return 0.5

    options = ComponentSsoOptions(
        maximum_exploration_iterations=2,
        maximum_consolidation_iterations=0,
        number_samples=2,
        growth_rate=0.1,
        growth_adaptation=halve_growth,
        candidate_sampler=FixedComponentSampler(),
        trimmer=RecordingComponentTrimmer(),
        use_shape_samples_exploration=False,
        apply_leanness=LeannessPolicy.NEVER,
    )
    result = optimize_components(
        CountingThresholdEvaluator(),
        Box([0.25, 0.25], [0.75, 0.75]),
        _UNIT_SQUARE,
        _TWO_COMPONENTS,
        options=options,
    )
    assert adaptation_calls == [pytest.approx(0.5), pytest.approx(0.5)]
    assert result.iterations[0].growth_rate_update is GrowthRateUpdate.ADAPTED
    assert result.iterations[1].growth_rate == pytest.approx(0.05, abs=1e-7)


def _interval_quarter_rows(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    count: int,
    rng: np.random.Generator,
    *,
    controls: SamplingControls,
) -> SamplingResult:
    """Return the rows at 0.2 and 0.8 of each current component interval."""
    del rng, controls
    rows = np.column_stack(
        [region.sampling_box.interpolate(np.array([[0.2], [0.8]]))[:, 0] for region in regions]
    )
    return SamplingResult(np.resize(rows, (count, layout.dimension)), np.empty((0, 2)), count, 1)


def _left_half_acceptable(samples: np.ndarray) -> DesignEvaluation:
    """Accept designs whose first coordinate is at most 0.5."""
    return DesignEvaluation(samples[:, :1] - 0.5, -np.ones((len(samples), 1)))


@pytest.mark.parametrize(
    ("tolerance", "geometry_work", "iterations", "reason"),
    [
        (1e9, GeometryWorkPolicy(), 1, SsoTerminationReason.EXPLORATION_CONVERGED),
        (1e-12, GeometryWorkPolicy(), 3, SsoTerminationReason.ITERATION_LIMIT),
        (
            1e9,
            GeometryWorkPolicy(maximum_cells=1, maximum_combinations=1),
            3,
            SsoTerminationReason.ITERATION_LIMIT,
        ),
    ],
)
def test_component_exploration_converges_only_within_its_geometry_tolerance(
    tolerance: float,
    geometry_work: GeometryWorkPolicy,
    iterations: int,
    reason: SsoTerminationReason,
) -> None:
    """Exploration stops when the region moves less than its tolerance and purity is met.

    Each trim moves the first component boundary, so a near-zero tolerance never converges.
    A one-cell, one-combination geometry work cap leaves the change unavailable, so it cannot
    certify convergence.
    Both of those runs use all three iterations.
    """
    result = optimize_components(
        _left_half_acceptable,
        _UNIT_SQUARE,
        _UNIT_SQUARE,
        _TWO_COMPONENTS,
        options=ComponentSsoOptions(
            maximum_exploration_iterations=3,
            maximum_consolidation_iterations=0,
            fixed_exploration_iterations=False,
            exploration_geometry_tolerance=tolerance,
            geometry_work=geometry_work,
            exploration_purity=0.5,
            number_samples=2,
            candidate_sampler=_interval_quarter_rows,
            use_padding=False,
            use_shape_samples_exploration=False,
            apply_leanness=LeannessPolicy.NEVER,
        ),
    )
    assert len(result.iterations) == iterations
    assert result.termination_reason is reason


@pytest.mark.parametrize(("target", "iterations"), [(0.5, 1), (0.75, 2)])
def test_component_consolidation_converges_only_after_purity_meets_its_target(
    target: float, iterations: int
) -> None:
    """The first sample has purity 0.5; after trimming, the second sample has purity 1.

    A target of 0.5 stops after the first iteration. A target of 0.75 needs the second.
    """
    result = optimize_components(
        _left_half_acceptable,
        _UNIT_SQUARE,
        _UNIT_SQUARE,
        _TWO_COMPONENTS,
        options=ComponentSsoOptions(
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=3,
            fixed_consolidation_iterations=False,
            consolidation_purity=target,
            number_samples=2,
            candidate_sampler=_interval_quarter_rows,
            use_padding=False,
            use_shape_samples_consolidation=False,
            apply_leanness=LeannessPolicy.NEVER,
        ),
    )
    assert len(result.iterations) == iterations
    assert result.termination_reason is SsoTerminationReason.CONSOLIDATION_COMPLETE
    assert result.iterations[-1].purity >= target
    assert all(record.purity < target for record in result.iterations[:-1])


def test_shape_flags_and_final_component_leanness_are_effective() -> None:
    """Include shape points in construction without protecting them in final leanness."""

    trimmer = RecordingComponentTrimmer()

    def shape_sampler(
        regions: Sequence[object],
        layout: ComponentLayout,
        sampling_box: Box,
        shape_type: ShapeType,
        rng: np.random.Generator,
        *,
        controls: ShapeSamplingControls,
    ) -> SamplingResult:
        """Return one repeatable shape-defining design without sampling work."""

        del regions, layout, sampling_box, shape_type, rng, controls
        return SamplingResult(np.array([[0.4, 0.4]]), np.empty((0, 2)), 0, 0)

    options = ComponentSsoOptions(
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=1,
        fixed_consolidation_iterations=False,
        number_samples=2,
        candidate_sampler=FixedComponentSampler(),
        shape_sampler=shape_sampler,
        shape_samples_useful_exploration=True,
        use_shape_samples_consolidation=False,
        trimmer=trimmer,
        apply_leanness=LeannessPolicy.END_ONLY,
    )
    result = optimize_components(
        CountingThresholdEvaluator(all_acceptable=True),
        _UNIT_SQUARE,
        _UNIT_SQUARE,
        _TWO_COMPONENTS,
        options=options,
    )
    assert result.iterations[0].number_shape_samples_used == 1
    assert any(call[0].shape[0] == 3 for call in trimmer.calls)
    for points, viable in trimmer.calls:
        assert np.all(_UNIT_SQUARE.classify(points)[0])
        np.testing.assert_array_equal(viable, points[:, 0] <= 0.5)
    # Final leanness keeps the evaluated useful row and removes the useless row 0.8.
    points = np.array([[0.2, 0.2], [0.8, 0.8]])
    inside = np.ones(points.shape[0], dtype=bool)
    for region, indices in zip(result.candidate_regions, _TWO_COMPONENTS.indices, strict=True):
        inside &= region.classify(points[:, indices]).is_inside  # type: ignore[attr-defined]
    np.testing.assert_array_equal(inside, np.array([True, False]))


def test_minimum_purity_rolls_back_and_factory_is_injected() -> None:
    """Discard low-purity growth and retain the factory's configured seed geometry.

    The rollback reduces the next rate by the default factor 0.2, from 0.1 to 0.02. No batch
    is accepted, so the returned regions keep no evaluated witness, and the run reports
    ``no-valid-sample``.
    """

    class EnvelopeRegion(PlanarRegion):
        """Initialize a starting region with explicit bounds for the rollback test."""

        def initialize_from_box(self, initial_box: Box) -> PlanarRegion:
            """Use a fixed feasible seed envelope around the input point."""

            del initial_box
            return super().initialize_from_box(Box([0.4], [0.6]))

    def low_purity_sampler(
        regions: Sequence[object],
        layout: ComponentLayout,
        number_samples: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return one acceptable design and nine rejected designs."""

        del regions, layout, number_samples, rng, controls
        samples = np.full((10, 2), 0.55)
        samples[0] = 0.45
        return SamplingResult(samples, np.empty((0, 2)), 10, 1)

    trimmer = RecordingComponentTrimmer()
    result = optimize_components(
        CountingThresholdEvaluator(),
        np.full(2, 0.5),
        _UNIT_SQUARE,
        _TWO_COMPONENTS,
        options=ComponentSsoOptions(
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=0,
            number_samples=10,
            minimum_purity_reset=0.2,
            candidate_factories=EnvelopeRegion,
            candidate_sampler=low_purity_sampler,
            trimmer=trimmer,
            use_shape_samples_exploration=False,
            apply_leanness=LeannessPolicy.NEVER,
        ),
    )
    assert result.iterations[0].purity == pytest.approx(0.1, abs=1e-7)
    assert result.iterations[0].growth_rate_update is GrowthRateUpdate.REDUCED_AFTER_ROLLBACK
    assert result.iterations[0].growth_rate_after_rollback == pytest.approx(0.02, rel=1e-12)
    for region in result.candidate_regions:
        np.testing.assert_allclose(region.sampling_box.as_array(), [[0.4], [0.6]], atol=1e-12)
    assert not result.has_useful_retained_evidence
    assert result.termination_reason is SsoTerminationReason.NO_VALID_SAMPLE


@pytest.mark.parametrize("leanness", [LeannessPolicy.ALWAYS, LeannessPolicy.END_ONLY])
def test_final_leanness_after_a_pure_consolidation_sample_keeps_only_the_useful_row(
    leanness: LeannessPolicy,
) -> None:
    """Final leanness uses the evidence of a consolidation sample that needed no main trim.

    Both rows have good performance, so the sample meets the purity 0.5 and the run reports
    ``consolidation-complete``.
    """
    points = np.array([[0.2, 0.2], [0.8, 0.8]])
    domain = Box([0, 0], [1, 1])
    result = optimize_components(
        lambda samples: DesignEvaluation([[-1], [-1]], [[-1], [1]]),
        domain,
        domain,
        ComponentLayout(([0, 1],), 2),
        options=ComponentSsoOptions(
            number_samples=2,
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=1,
            consolidation_purity=0.5,
            adaptive_growth=False,
            apply_leanness=leanness,
            use_shape_samples_consolidation=False,
            candidate_sampler=_fixed_candidate_sampler(points),
        ),
    )
    assert result.termination_reason is SsoTerminationReason.CONSOLIDATION_COMPLETE
    np.testing.assert_array_equal(
        result.candidate_regions[0].classify(points).is_inside, [True, False]
    )


def test_optimizer_retains_region_and_reports_unavailable_boundary_work() -> None:
    """An exploration work cap preserves useful designs and returns explicit incomplete evidence."""
    points = np.array([[0.25, 0.25], [0.25, 0.75], [0.75, 0.5]])

    def evaluator(samples: np.ndarray) -> DesignEvaluation:
        """Retain the two rows left of x=.5 and reject the third row."""
        return DesignEvaluation(samples[:, :1] - 0.5, -np.ones((samples.shape[0], 1)))

    result = optimize_components(
        evaluator,
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        ComponentLayout(([0, 1],), 2),
        options=ComponentSsoOptions(
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=0,
            number_samples=3,
            growth_rate=0,
            adaptive_growth=False,
            exploration_purity=0.6,
            fixed_exploration_iterations=False,
            geometry_work=GeometryWorkPolicy(1, maximum_combinations=1),
            apply_leanness=LeannessPolicy.NEVER,
            use_padding=False,
            use_shape_samples_exploration=False,
            candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                points, np.empty((0, 2)), count, 1
            ),
        ),
    )
    assert result.termination_reason is SsoTerminationReason.ITERATION_LIMIT
    assert result.candidate_regions[0].classify(points[:2]).is_inside.all()
    assert result.final_measure is not None and result.final_measure > 0
    assert any(not item.complete and item.change is None for item in result.final_geometry_evidence)
    assert any(
        not item.complete for record in result.iterations for item in record.geometry_evidence
    )


@pytest.mark.parametrize("policy", [LeannessPolicy.ALWAYS, LeannessPolicy.END_ONLY])
def test_useful_shape_rows_are_intermediate_anchors_only(policy: LeannessPolicy) -> None:
    """A useful artificial .7 shape row cannot protect final leanness geometry."""
    points = np.array([[0.2], [0.8]])
    observed_anchors: list[np.ndarray] = []

    def evaluator(values: np.ndarray) -> DesignEvaluation:
        """Only .2 is useful among the actual evaluated rows."""
        return DesignEvaluation(-np.ones_like(values), values - 0.5)

    def trimmer(
        samples: np.ndarray,
        viable: np.ndarray,
        order: np.ndarray,
        regions: tuple[object, ...],
        layout: ComponentLayout,
        **options: object,
    ) -> ComponentTrimResult:
        """Observe the artificial row as a viable construction anchor."""
        assert viable[np.isclose(samples[:, 0], 0.7)].all()
        assert np.any(np.isclose(samples[:, 0], 0.7))
        observed_anchors.append(samples[viable].copy())
        return ComponentTrimResult(regions, np.array([1.0]), (None,))

    result = optimize_components(
        evaluator,
        Box([0], [1]),
        Box([0], [1]),
        ComponentLayout(([0],), 1),
        options=ComponentSsoOptions(
            number_samples=2,
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=0,
            adaptive_growth=False,
            apply_leanness=policy,
            trimmer=trimmer,
            candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                points, np.empty((0, 1)), count, 1
            ),
            shape_sampler=lambda *args, controls: SamplingResult(
                np.array([[0.7]]), np.empty((0, 1)), 0, 0
            ),
            shape_samples_useful_exploration=True,
        ),
    )
    np.testing.assert_array_equal(
        result.candidate_regions[0].classify([[0.2], [0.7]]).is_inside, [True, False]
    )
    assert observed_anchors
    assert any(np.any(np.isclose(anchors[:, 0], 0.7)) for anchors in observed_anchors)
    assert result.final_measure == pytest.approx(0.5, abs=1e-10)
    assert postprocess_components(result).final_measure == pytest.approx(0.5, abs=1e-10)
    if policy is LeannessPolicy.END_ONLY:
        assert result.iterations[-1].measure_after_trim == pytest.approx(1.0, abs=1e-10)


def test_custom_component_trim_cannot_expand_the_active_candidate() -> None:
    """Preserving the outer domain does not authorize expanded trim geometry."""

    def evaluator(points: np.ndarray) -> DesignEvaluation:
        """Make the upper row unacceptable so consolidation invokes trimming."""
        return DesignEvaluation(points - 0.5, -np.ones_like(points))

    def trimmer(
        samples: np.ndarray,
        viable: np.ndarray,
        order: np.ndarray,
        regions: tuple[object, ...],
        layout: ComponentLayout,
        **options: object,
    ) -> ComponentTrimResult:
        """Return an invalid expansion with the original declared outer domain."""
        return ComponentTrimResult((PlanarRegion(Box([0], [1])),), np.array([1.0]), (None,))

    with pytest.raises(ValueError, match=r"trimmer.*contained"):
        optimize_components(
            evaluator,
            Box([0.4], [0.6]),
            Box([0], [1]),
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(
                number_samples=2,
                maximum_exploration_iterations=0,
                maximum_consolidation_iterations=1,
                use_shape_samples_consolidation=False,
                trimmer=trimmer,
                candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                    np.array([[0.4], [0.6]]), np.empty((0, 1)), count, 1
                ),
            ),
        )


def test_component_consolidation_warns_and_preserves_regions(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An all-rejected consolidation sample logs a warning and keeps the candidate region."""

    domain = Box(np.zeros(1), np.ones(1))
    options = ComponentSsoOptions(
        maximum_exploration_iterations=0,
        maximum_consolidation_iterations=3,
        number_samples=8,
        logging_level="warn",
    )
    with caplog.at_level(logging.WARNING, logger="designopt.sso.component"):
        result = optimize_components(
            AllBadEvaluator(),
            Box([0.2], [0.8]),
            domain,
            ComponentLayout((np.array([0]),), 1),
            options=options,
            rng=np.random.default_rng(0),
        )
    assert any("unsuitable for trimming" in record.getMessage() for record in caplog.records)
    assert len(result.iterations) == 1
    np.testing.assert_allclose(
        result.candidate_regions[0].sampling_box.as_array(), [[0.2], [0.8]], atol=1e-12
    )
    np.testing.assert_array_equal(
        result.candidate_regions[0].classify([[0.1], [0.5], [0.9]]).is_inside,
        [False, True, False],
    )


def test_component_report_includes_padding_proposals_on_purity_shortcut() -> None:
    """Count one primary local proposal and five supplemental full-design rows."""
    domain = Box([0], [1])
    result = optimize_components(
        accepted,
        domain,
        domain,
        ComponentLayout(([0],), 1),
        options=ComponentSsoOptions(
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=1,
            number_samples=1,
            minimum_padding=5,
            maximum_padding=5,
            use_shape_samples_consolidation=False,
            apply_leanness=LeannessPolicy.NEVER,
        ),
        rng=np.random.default_rng(4),
    )
    record = result.iterations[0]
    assert record.sampler_proposals == 6
    assert record.number_padding_samples_generated == 5
    assert record.number_shape_samples_used == 0
    assert record.purity == pytest.approx(1.0)


@pytest.mark.parametrize("mode", ["partial", "configured"])
def test_sampler_exhaustion_ends_the_run_with_work_limit_and_keeps_completed_records(
    mode: str,
) -> None:
    """A sampler that uses its three-proposal cap stops the run, not the caller.

    The first consolidation iteration accepts its one proposal and completes. In the second,
    every proposal lies outside the triangular region, so the sampler stops after the cap of
    three proposals. The run keeps the completed record, and its sampler total also charges
    the three attempted proposals of the stopped iteration. The last evaluated consolidation
    batch was pure, so the termination priority names ``consolidation-complete`` first;
    the sampler work limit that stopped the run follows.
    """
    generated = []

    def inside_then_rejected(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Propose an inside row on the first call and rows beyond the cut afterwards."""
        del rng
        coordinate = 0.1 if not generated else 0.9
        rows = box.interpolate(np.full((count, box.dimension), coordinate))
        generated.append(rows)
        return rows

    domain = Box([0, 0], [1, 1])
    region = PlanarRegion(domain, cuts=(PlanarCut([0.5, 0.5], [-1, -1], [1, 1]),))
    options = dict(
        maximum_exploration_iterations=0,
        maximum_consolidation_iterations=2,
        number_samples=1,
        use_padding=False,
        use_shape_samples_consolidation=False,
        apply_leanness=LeannessPolicy.NEVER,
        maximum_sampler_evaluations=3,
    )
    if mode == "partial":
        config = ComponentSsoOptions(
            **options,
            candidate_sampler=partial(sample_individual_feasible, sampler=inside_then_rejected),
        )
    else:
        config = sso_stochastic_options(
            "component",
            options,
            candidate_space_sampling_options={"sampler": inside_then_rejected},
        )
    result = optimize_components(
        accepted,
        (region,),
        domain,
        ComponentLayout(([0, 1],), 2),
        options=config,
        rng=np.random.default_rng(2),
    )
    assert result.termination_reasons == (
        SsoTerminationReason.CONSOLIDATION_COMPLETE,
        SsoTerminationReason.WORK_LIMIT,
    )
    assert len(result.iterations) == 1
    assert result.iterations[0].sampler_proposals == 1
    assert sum(len(rows) for rows in generated) == 4
    assert result.sampler_proposals == 4
    assert result.model_work.total_rows == 1


def _wrapped_individual_sampler(wrapping: str) -> object:
    """Return the built-in individual sampler, plain or wrapped in a selected way."""
    if wrapping == "plain":
        return sample_individual_feasible
    if wrapping == "partial":
        return partial(sample_individual_feasible, maximum_batches=1000)
    return lambda regions, layout, count, rng, *, controls: sample_individual_feasible(
        regions, layout, count, rng, controls=controls
    )


def _inside_centered_circle(samples: FloatArray) -> DesignEvaluation:
    """Accept designs inside the circle of radius 0.5 around (0.5, 0.5)."""
    radius = np.sum((samples - 0.5) ** 2, axis=1, keepdims=True)
    return DesignEvaluation(radius - 0.25, np.empty((len(samples), 0)))


def test_sampler_wrapping_does_not_change_a_capped_run() -> None:
    """Plain, partial, and lambda forms of one sampler receive the same controls."""
    runs = [
        optimize_components(
            _inside_centered_circle,
            Box([0.3, 0.3], [0.7, 0.7]),
            Box([0, 0], [1, 1]),
            ComponentLayout(([0], [1]), 2),
            options=ComponentSsoOptions(
                maximum_exploration_iterations=3,
                maximum_consolidation_iterations=2,
                number_samples=10,
                maximum_sampler_evaluations=200,
                candidate_sampler=_wrapped_individual_sampler(wrapping),
            ),
            rng=np.random.default_rng(5),
        )
        for wrapping in ("plain", "partial", "lambda")
    ]
    reference = runs[0]
    assert reference.iterations
    for run in runs[1:]:
        assert run.termination_reason is reference.termination_reason
        assert len(run.iterations) == len(reference.iterations)
        assert run.final_measure == pytest.approx(reference.final_measure, rel=1e-12, abs=1e-12)
        assert [record.sampler_proposals for record in run.iterations] == [
            record.sampler_proposals for record in reference.iterations
        ]


@pytest.mark.parametrize("wrapping", ["plain", "partial", "lambda"])
def test_sampler_cap_below_component_minimum_stops_before_sampling(wrapping: str) -> None:
    """Two components need four local rows; a three-proposal cap cannot supply them.

    The run evaluates no batch, so it is ``not-run``, with the work limit second.
    """
    evaluated = []

    def model(samples: FloatArray) -> DesignEvaluation:
        """Record model work, which the cap must prevent."""
        evaluated.append(len(samples))
        return accepted(samples)

    generator = np.random.default_rng(2)
    initial_state = generator.bit_generator.state
    result = optimize_components(
        model,
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        ComponentLayout(([0], [1]), 2),
        options=ComponentSsoOptions(
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=1,
            number_samples=2,
            maximum_sampler_evaluations=3,
            candidate_sampler=_wrapped_individual_sampler(wrapping),
        ),
        rng=generator,
    )
    assert not result.iterations
    assert not evaluated
    assert result.termination_reasons == (
        SsoTerminationReason.NOT_RUN,
        SsoTerminationReason.WORK_LIMIT,
    )
    assert generator.bit_generator.state == initial_state


@pytest.mark.parametrize("use_padding", [True, False])
def test_custom_sampler_receives_the_configured_caps_in_controls(use_padding: bool) -> None:
    """The sampler sees the proposal cap and the padding cap, or zero padding when disabled."""
    received: list[SamplingControls] = []

    def sampler(
        regions: object,
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Record the controls and return controlled feasible rows."""
        del regions, rng
        received.append(controls)
        return SamplingResult(
            np.full((count, layout.dimension), 0.5), np.empty((0, layout.dimension)), count, 1
        )

    optimize_components(
        accepted,
        Box([0], [1]),
        Box([0], [1]),
        ComponentLayout(([0],), 1),
        options=ComponentSsoOptions(
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=1,
            number_samples=2,
            maximum_padding=4,
            use_padding=use_padding,
            maximum_sampler_evaluations=7,
            candidate_sampler=sampler,
            use_shape_samples_consolidation=False,
            apply_leanness=LeannessPolicy.NEVER,
        ),
        rng=np.random.default_rng(3),
    )
    assert received
    assert all(item.maximum_evaluations == 7 for item in received)
    assert all(item.maximum_padding == (4 if use_padding else 0) for item in received)


@pytest.mark.parametrize("stage", ["ordinary", "intermediate", "final"])
@pytest.mark.parametrize(
    "statuses,reason",
    [
        (("arithmetic-unavailable",), SsoTerminationReason.GEOMETRY_UNAVAILABLE),
        (("membership-tolerance",), SsoTerminationReason.GEOMETRY_UNAVAILABLE),
        (("work-limit",), SsoTerminationReason.WORK_LIMIT),
        (("work-limit", "arithmetic-unavailable"), SsoTerminationReason.GEOMETRY_UNAVAILABLE),
        (("work-limit", "membership-tolerance"), SsoTerminationReason.GEOMETRY_UNAVAILABLE),
    ],
)
def test_component_geometry_unavailable_preserves_evidence_and_reports_truthfully(
    stage: str,
    statuses: tuple[str, ...],
    reason: SsoTerminationReason,
) -> None:
    """Unavailable proposals retain safe regions and cannot certify convergence or a work limit.

    No trim can complete, so the run uses every scheduled iteration: 3 + 2, or 1 for the
    final-leanness stage. It then reports the incomplete trims instead of the iteration limit.
    In the final-leanness stage, both rows have good performance, so the consolidation batch is
    pure. The ``SsoTerminationReason`` priority names ``consolidation-complete`` first, then the
    unavailable leanness, then the reached two-row evaluation cap.
    """

    @dataclass(frozen=True, slots=True, eq=False)
    class UnavailableRegion(PlanarRegion):
        """Inject a region that cannot represent a requested trimming proposal."""

        failure_status: str = "arithmetic-unavailable"

        def propose_trimming(
            self,
            samples: object,
            remove_index: int,
            is_keep: object,
        ) -> Never:
            """Report arithmetic unavailability through the region's public exception."""
            del samples, remove_index, is_keep
            if self.failure_status == "arithmetic-unavailable":
                raise TrimmingGeometryUnavailableError("controlled proposal arithmetic")
            raise GeometryUnavailableError(
                "controlled proposal certification", status=self.failure_status
            )

    def sampler(
        regions: object,
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Supply two in-box rows with manually controlled requirement classes."""
        del regions, count, rng, controls
        rows = domain.interpolate(np.array([[0.2] * layout.dimension, [0.8] * layout.dimension]))
        return SamplingResult(rows, np.empty((0, layout.dimension)), 2, 1)

    observed = []

    def model(samples: FloatArray) -> DesignEvaluation:
        """Make the second row physically unusable and optionally performance-bad."""
        observed.append(len(samples))
        return DesignEvaluation(
            np.array([[-1.0], [-1.0 if stage == "final" else 1.0]]),
            np.array([[-1.0], [1.0]]),
        )

    def unchanged(
        samples: object,
        is_viable: object,
        order: object,
        regions: Sequence[PlanarRegion],
        layout: object,
        **kwargs: object,
    ) -> ComponentTrimResult:
        """Retain certified unchanged geometry so only leanness attempts removal."""
        del samples, is_viable, order, layout, kwargs
        return ComponentTrimResult(
            tuple(regions),
            np.ones(len(regions)),
            (None,) * len(regions),
            passes_completed=1,
            search_complete=True,
        )

    lower = np.arange(len(statuses)) * 2.0
    domain = Box(lower, lower + 1.0)
    regions = tuple(
        UnavailableRegion(Box([low], [low + 1.0]), failure_status=status)
        for low, status in zip(lower, statuses, strict=True)
    )
    config = ComponentSsoOptions(
        maximum_exploration_iterations=0 if stage == "final" else 3,
        maximum_consolidation_iterations=1 if stage == "final" else 2,
        fixed_exploration_iterations=False,
        fixed_consolidation_iterations=False,
        exploration_purity=0.5,
        exploration_geometry_tolerance=1.0,
        number_samples=2,
        maximum_function_evaluations=2 if stage == "final" else 100,
        candidate_sampler=sampler,
        use_padding=False,
        use_shape_samples_exploration=False,
        use_shape_samples_consolidation=False,
        apply_leanness={
            "ordinary": LeannessPolicy.NEVER,
            "intermediate": LeannessPolicy.ALWAYS,
            "final": LeannessPolicy.END_ONLY,
        }[stage],
        trimmer=unchanged if stage == "intermediate" else None,
    )
    result = optimize_components(
        model,
        regions,
        domain,
        ComponentLayout(tuple([index] for index in range(len(statuses))), len(statuses)),
        options=config,
        rng=np.random.default_rng(2),
    )
    expected = (
        (
            SsoTerminationReason.CONSOLIDATION_COMPLETE,
            reason,
            SsoTerminationReason.EVALUATION_LIMIT,
        )
        if stage == "final"
        else (reason,)
    )
    assert result.termination_reasons == expected
    assert len(result.iterations) == (1 if stage == "final" else 5)
    assert sum(observed) == 2 * len(result.iterations)
    assert all(record.trimming_search_complete is False for record in result.iterations)
    assert all(record.trimming_geometry_evidence for record in result.iterations)
    assert result.trimming_geometry_evidence
    assert all(
        not item.complete and item.change is None for item in result.trimming_geometry_evidence
    )
    assert {item.status for item in result.trimming_geometry_evidence} == set(statuses)
    for region in result.candidate_regions:
        assert np.all(region.classify(region.bounds.interpolate([[0.2], [0.8]])).is_inside)


@pytest.mark.parametrize(("exploration_iterations", "evaluation_cap"), [(1, None), (1, 2), (2, 2)])
def test_component_unavailable_trim_takes_precedence_over_the_evaluation_limit(
    exploration_iterations: int, evaluation_cap: int | None
) -> None:
    """An unavailable trim proposal leaves the only funded trim incomplete.

    One two-row batch uses a two-row evaluation cap. The cap therefore ends the run at the
    end of a one-iteration schedule, or before a second iteration. The unavailable trim
    takes precedence over the iteration or evaluation limit.
    """

    @dataclass(frozen=True, slots=True, eq=False)
    class UnavailableRegion(PlanarRegion):
        """Inject a region that cannot represent a requested trimming proposal."""

        def propose_trimming(
            self,
            samples: object,
            remove_index: int,
            is_keep: object,
        ) -> Never:
            """Report arithmetic unavailability through the region's public exception."""
            del samples, remove_index, is_keep
            raise GeometryUnavailableError(
                "controlled proposal arithmetic", status="arithmetic-unavailable"
            )

    def deficit(samples: FloatArray) -> DesignEvaluation:
        """Accept designs below 0.5."""
        return DesignEvaluation(samples - 0.5, np.empty((len(samples), 0)))

    result = optimize_components(
        deficit,
        (UnavailableRegion(Box([0.0], [1.0])),),
        Box([0.0], [1.0]),
        ComponentLayout(([0],), 1),
        options=ComponentSsoOptions(
            number_samples=2,
            maximum_exploration_iterations=exploration_iterations,
            maximum_consolidation_iterations=0,
            maximum_function_evaluations=evaluation_cap,
            candidate_sampler=_fixed_candidate_sampler(np.array([[0.2], [0.8]])),
            use_padding=False,
            use_shape_samples_exploration=False,
            use_shape_samples_consolidation=False,
            apply_leanness=LeannessPolicy.NEVER,
        ),
        rng=np.random.default_rng(0),
    )
    assert len(result.iterations) == 1
    assert result.iterations[0].trimming_search_complete is False
    assert result.termination_reason is SsoTerminationReason.GEOMETRY_UNAVAILABLE


@pytest.mark.parametrize("case", ["trim", "rollback", "satisfied-purity"])
def test_component_progress_measure_matches_the_accepted_iteration_state(
    case: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Progress reports the accepted trimmed measure, or the prior measure when no trim occurs.

    The unit interval has measure one. A controlled cut retains [0, 0.4], with measure 0.4.
    Adaptive exploration rolls back low-purity samples.
    Satisfied consolidation purity skips trimming.
    Both cases retain the prior interval instead.
    """
    domain = Box([0.0], [1.0])

    def sampler(
        regions: Sequence[object],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return one retained point and one rejected point inside the input interval."""
        del regions, layout, count, rng, controls
        return SamplingResult(np.array([[0.2], [0.8]]), np.empty((0, 1)), 2, 1)

    def evaluate(points: np.ndarray) -> DesignEvaluation:
        """Return mixed labels for trimming/rollback, or satisfied labels for the no-trim case."""
        deficit = -np.ones((len(points), 1)) if case == "satisfied-purity" else points - 0.5
        return DesignEvaluation(deficit, np.empty((len(points), 0)))

    def trimmer(
        samples: object,
        viable: object,
        order: object,
        regions: Sequence[object],
        layout: ComponentLayout,
        **options: object,
    ) -> ComponentTrimResult:
        """Return a substantial controlled interval reduction with matching geometric measure."""
        del samples, viable, order, regions, layout, options
        return ComponentTrimResult(
            (BoundingBoxRegion(domain, Box([0.0], [0.4])),), np.array([0.4]), (None,)
        )

    with caplog.at_level(logging.INFO, logger="designopt.sso.component"):
        result = optimize_components(
            evaluate,
            domain,
            domain,
            ComponentLayout((np.array([0]),), 1),
            options=ComponentSsoOptions(
                maximum_exploration_iterations=0 if case == "satisfied-purity" else 1,
                maximum_consolidation_iterations=1 if case == "satisfied-purity" else 0,
                number_samples=2,
                growth_rate=0.0,
                adaptive_growth=case == "rollback",
                minimum_purity_reset=0.75 if case == "rollback" else 0.0,
                candidate_factories=BoundingBoxRegion,
                candidate_sampler=sampler,
                trimmer=trimmer,
                use_shape_samples_exploration=False,
                use_shape_samples_consolidation=False,
                apply_leanness=LeannessPolicy.NEVER,
                logging_level="info",
            ),
        )
    measures = [
        float(match.group(1))
        for record in caplog.records
        if record.name == "designopt.sso.component" and record.levelno == logging.INFO
        if (match := re.search(r"\bmeasure=([-+0-9.eE]+)", record.getMessage()))
    ]
    assert measures, "component progress must include its semantic numeric measure"
    expected = 0.4 if case == "trim" else 1.0
    record = result.iterations[0]
    assert record.measure_after_trim == pytest.approx(expected, abs=1e-12)
    assert result.candidate_regions[0].measure == pytest.approx(expected, abs=1e-12)
    # Progress uses six significant digits; allow its documented display precision.
    np.testing.assert_allclose(measures, record.measure_after_trim, rtol=1e-6, atol=1e-6)
