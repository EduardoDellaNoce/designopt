# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the component solution space optimization (SSO) workflow and its result signals."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Never, cast

import numpy as np
import pytest
from numpy.typing import ArrayLike

from designoptpy.core import DesignEvaluation
from designoptpy.core.arrays import BoolArray, FloatArray, IntArray
from designoptpy.core.geometry import Box
from designoptpy.sso import (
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
    TrimmingPasses,
    optimize_components,
    postprocess_components,
    sample_individual_feasible,
    trimming_order,
)
from designoptpy.sso.batch import _build_options
from designoptpy.sso.models import ComponentSamplingStrategy, SsoTerminationReason
from designoptpy.sso.regions import (
    MEASURE_ESTIMATION_SEED,
    GeometryUnavailableError,
    MeasureEstimate,
    MeasureOptions,
)
from designoptpy.sso.regions.base import TrimmingGeometryUnavailableError


def accepted(samples: FloatArray) -> DesignEvaluation:
    """Accept every design through one satisfied performance requirement."""
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def _good(points: FloatArray) -> DesignEvaluation:
    """Label every row good and physically feasible."""
    return DesignEvaluation(-np.ones((len(points), 1)), -np.ones((len(points), 1)))


def _fixed_candidate_sampler(points: FloatArray) -> Callable[..., SamplingResult]:
    """Return a sampler that supplies the same rows, which lie in every candidate, on each call."""

    def sampler(
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return the fixed rows and no padding."""
        return SamplingResult(points, np.empty((0, points.shape[1])), count, 1)

    return sampler


class CountingThresholdEvaluator:
    """Record batch sizes and label designs by their first coordinate."""

    def __init__(self, *, all_acceptable: bool = False) -> None:
        """Initialize empty batch-size records.

        Parameters
        ----------
        all_acceptable : bool
            If True, performance always passes and x0 <= 0.5 decides physical feasibility.
        """

        self.all_acceptable = all_acceptable
        self.batch_sizes: list[int] = []

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Record the batch size and return x0 - 0.5 on the selected channel and -1 on the other."""

        self.batch_sizes.append(samples.shape[0])
        performance = (
            np.full(samples.shape[0], -1.0) if self.all_acceptable else samples[:, 0] - 0.5
        )
        physical = samples[:, 0] - 0.5 if self.all_acceptable else np.full(samples.shape[0], -1.0)
        return DesignEvaluation(performance[:, None], physical[:, None])


class FixedComponentSampler:
    """Return repeatable evaluated and padding designs."""

    def __init__(self, *, padding: FloatArray | None = None) -> None:
        """Store the fixed padding rows; None means no padding."""

        self.padding = np.empty((0, 2)) if padding is None else padding

    def __call__(
        self,
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        number_samples: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return rows that alternate x0 = 0.2 and 0.8, so the threshold labels alternate."""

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
        samples: ArrayLike,
        is_viable: ArrayLike,
        order: ArrayLike,
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        **kwargs: object,
    ) -> ComponentTrimResult:
        """Record the samples and viability mask and return the regions unchanged."""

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

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return a positive performance deficit, which rejects every row."""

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
    """A supplied region outside the declared design space is rejected."""
    with pytest.raises(ValueError, match="design space"):
        optimize_components(
            lambda x: x,
            (PlanarRegion(Box([2], [3])),),
            Box([0], [1]),
            ComponentLayout((np.array([0]),), 1),
        )


@pytest.mark.parametrize("value", [(0.3, 0.4), [0.3, 0.4], np.array([0.3, 0.4])])
def test_numeric_component_initial_points_use_the_box_contract(
    value: tuple[float, float] | list[float] | FloatArray,
) -> None:
    """Tuple, list, and ndarray point seeds initialize the same zero-width box."""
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
    """A point seed with zero growth raises before any design is evaluated."""
    evaluated: list[int] = []

    def model(designs: FloatArray) -> DesignEvaluation:
        """Record each evaluated batch size and accept every design."""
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
    """A seed that mixes numeric values and region objects is rejected."""
    with pytest.raises(ValueError, match="mixed"):
        optimize_components(
            accepted,
            (BoundingBoxRegion(Box([0], [1])), 0.5),
            Box([0], [1]),
            ComponentLayout((np.array([0]),), 1),
            options=_NO_ITERATIONS,
        )


def test_mixed_factories_initialize_in_declared_component_coordinates() -> None:
    """Mixed region factories take seeds and trimming options in layout coordinate order."""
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
    constructor: Callable[..., CandidateRegion] | None, seed: Box | list[float]
) -> None:
    """Every region factory grows box and point seeds and clips the regions to the domain."""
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
    """The workflow keeps viable rows, removes a separable reject, and stores the true deficits."""

    domain = Box(np.zeros(2), np.ones(2))
    layout = ComponentLayout((np.array([0]), np.array([1])), 2)

    def threshold(samples: FloatArray) -> DesignEvaluation:
        """Return the deficit x0 - 0.5, which rejects the upper half of the first coordinate."""
        return DesignEvaluation(samples[:, :1] - 0.5, np.empty((len(samples), 0)))

    def candidate_samples(
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return rows at fractions 0.2, 0.4, and 0.9 of the first-component interval."""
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
    # The deficit x0 - 0.5 accepts 0.2 and 0.4 and rejects 0.9.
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
    """Run the default options once on two independent interval requirements."""
    # x0**2 <= 1 and x1**2 <= 0.25 give exact intervals of length 2 and 1.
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
    """The default run keeps the component lengths within five percent of the exact 2 and 1."""
    assert default_component_run.final_component_measure is not None
    np.testing.assert_allclose(default_component_run.final_component_measure, [2.0, 1.0], rtol=0.05)


def test_component_run_with_default_options_runs_to_its_iteration_limit(
    default_component_run: ComponentOptimizationResult,
) -> None:
    """The default run uses all iterations and reports the termination reason by its priority."""
    last = default_component_run.iterations[-1]
    # Fixed iterations do not stop on purity. A pure last consolidation batch
    # outranks the iteration limit in the SsoTerminationReason priority.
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

    # Component SSO prefers estimate_measure, so both it and measure raise.
    @property
    def measure(self) -> float | None:
        """Return the sampling-box measure before evidence, or raise a work-limit error after it."""
        if self.definition is None:
            return None if self.sampling_bounds is None else self.sampling_bounds.measure
        raise GeometryUnavailableError("measure exceeds the test budget", status="work-limit")

    def estimate_measure(
        self,
        number_samples: int | None = None,
        *,
        seed: int = MEASURE_ESTIMATION_SEED,
        confidence_level: float = 0.95,
        refresh: bool = False,
        evaluation_batch_size: int | None = None,
    ) -> MeasureEstimate:
        """Estimate the measure before evidence, or raise a work-limit error after it."""
        if self.definition is None:
            return CornerRemovalRegion.estimate_measure(
                self,
                number_samples,
                seed=seed,
                confidence_level=confidence_level,
                refresh=refresh,
                evaluation_batch_size=evaluation_batch_size,
            )
        raise GeometryUnavailableError("measure exceeds the test budget", status="work-limit")


def test_unmeasurable_regions_keep_the_seed_and_report_work_limit() -> None:
    """Unmeasurable trims keep the point seeds and report work-limit as the second reason."""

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
    # Consolidation samples the point seeds, so its last batch is pure. The incomplete
    # trims keep work-limit second, ahead of the iteration limit (sso-search:SSO-07).
    assert result.termination_reasons == (
        SsoTerminationReason.CONSOLIDATION_COMPLETE,
        SsoTerminationReason.WORK_LIMIT,
    )
    # The seed rows are witnesses inside the regions, so no-valid-sample does not apply
    # (sso-search:SSO-16).
    assert result.has_useful_retained_evidence
    assert not result.iterations[-1].trimming_search_complete
    assert "work-limit" in {item.status for item in result.trimming_geometry_evidence}
    assert result.final_component_measure is not None
    np.testing.assert_allclose(result.final_component_measure, [0.0, 0.0], atol=1e-12)


def test_unavailable_hull_refit_leaves_the_trim_incomplete_and_keeps_the_region() -> None:
    """An inconsistent normalized hull refit leaves the trim incomplete and keeps the region."""
    # Removing the rejected row (0, 0.2) leaves a thin triangle whose normalized refit
    # fails the facet consistency check.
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
    # The zero-growth box hull has area 3 * 0.5 = 1.5.
    assert region.measure == pytest.approx(1.5, rel=1e-12)
    assert np.all(region.classify(rows).is_inside)


def test_growth_that_cannot_refit_a_hull_stops_with_the_supplied_region() -> None:
    """A failed growth refit stops the run before evaluation and keeps the supplied hull."""
    domain = Box([-2.0, -1.5], [2.0, 1.5])
    plain = ConvexHullRegion.fit(domain, [[-1.0, 0.0], [0.0, 0.0001], [1.0, 0.0]], [True] * 3)
    # The plain fit passes the facet consistency check. Zero growth refits the same
    # vertices in unit coordinates, where the check fails.
    region = replace(plain, normalize_variables=True)
    evaluated: list[int] = []

    def model(designs: FloatArray) -> FloatArray:
        """Record each evaluated batch and return the second coordinate."""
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


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_fast_hull_trial_membership_keeps_the_regions_and_counts_its_shortcuts(seed: int) -> None:
    """Fast hull trial membership keeps the component regions and reports its shortcut trials."""
    # A reduced component_hull_4d benchmark. Its well-scaled 2-D hulls let the shortcuts
    # decide many trials without changing a membership.
    scales = np.array([0.9, 0.8, 0.7, 0.6])
    evaluator = MappingEvaluator(
        lambda designs: np.sum((designs / scales) ** 2, axis=1, keepdims=True),
        performance_upper=np.array([1.0]),
    )
    runs = []
    for fast_trial_membership in (False, True):
        options = ComponentSsoOptions(
            number_samples=16,
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=1,
            fixed_exploration_iterations=True,
            fixed_consolidation_iterations=True,
            growth_rate=0.1,
            apply_leanness=LeannessPolicy.ALWAYS,
            trimming_passes=TrimmingPasses.REDUCED,
            reuse_previous_samples=False,
            candidate_factories=partial(
                ConvexHullRegion, fast_trial_membership=fast_trial_membership
            ),
        )
        runs.append(
            optimize_components(
                evaluator,
                Box(np.full(4, -0.5), np.full(4, 0.5)),
                Box(np.full(4, -1.0), np.full(4, 1.0)),
                ComponentLayout((np.array([0, 1]), np.array([2, 3])), 4),
                options=options,
                rng=seed,
            )
        )
    exact, fast = runs
    for exact_region, fast_region in zip(
        exact.candidate_regions, fast.candidate_regions, strict=True
    ):
        assert isinstance(exact_region, ConvexHullRegion)
        assert isinstance(fast_region, ConvexHullRegion)
        np.testing.assert_array_equal(fast_region.vertices, exact_region.vertices)
        np.testing.assert_array_equal(fast_region.equations, exact_region.equations)
    assert [record.trimming_search_complete for record in fast.iterations] == [
        record.trimming_search_complete for record in exact.iterations
    ]
    assert sum(record.trimming_shortcut_trials for record in exact.iterations) == 0
    assert sum(record.trimming_shortcut_trials for record in fast.iterations) > 0


def test_rank_deficient_hull_trials_are_counted_and_do_not_end_the_run_unavailable() -> None:
    """Rank-deficient hull trials are counted as rejected and do not end the run unavailable."""
    scales = np.array([0.9, 0.8, 0.7, 0.6])

    def ellipsoid_below_plane(designs: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the ellipsoid performance column and the x0 + x2 <= 0.2 feasibility column."""
        performance = np.sum((designs / scales) ** 2, axis=1, keepdims=True)
        feasibility = designs[:, [0]] + designs[:, [2]] - 0.2
        return performance, feasibility

    options = ComponentSsoOptions(
        number_samples=16,
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=1,
        fixed_exploration_iterations=True,
        fixed_consolidation_iterations=True,
        growth_rate=0.1,
        apply_leanness=LeannessPolicy.ALWAYS,
        trimming_passes=TrimmingPasses.REDUCED,
        reuse_previous_samples=False,
        candidate_factories=ConvexHullRegion,
    )
    result = optimize_components(
        MappingEvaluator(
            ellipsoid_below_plane,
            performance_upper=np.array([1.0]),
            physical_upper=np.array([0.0]),
        ),
        Box(np.full(4, -0.5), np.full(4, 0.5)),
        Box(np.full(4, -1.0), np.full(4, 1.0)),
        ComponentLayout((np.array([0, 1]), np.array([2, 3])), 4),
        options=options,
        rng=5,
    )
    # With seed 5, some proposals keep fewer than three inside rows of a hull, so their
    # trials have zero measure.
    assert sum(record.trimming_rank_deficient_trials for record in result.iterations) > 0
    # Final leanness reports its work in its own record.
    final_rejected = (
        0 if result.final_leanness is None else result.final_leanness.rank_deficient_trials
    )
    assert (
        sum(record.leanness_rank_deficient_trials for record in result.iterations) + final_rejected
        > 0
    )
    assert all(record.trimming_search_complete for record in result.iterations)
    assert result.final_leanness is None or result.final_leanness.search_complete
    assert all(record.trimming_geometry_evidence == () for record in result.iterations)
    assert SsoTerminationReason.GEOMETRY_UNAVAILABLE not in result.termination_reasons


@pytest.mark.parametrize("option", ["defer_leanness_updates", "fast_leanness_diagnostics"])
def test_leanness_speed_options_keep_the_membership_of_every_evaluated_row(option: str) -> None:
    """A leanness speed option keeps the evaluated-row membership of the default leanness."""
    scales = np.array([0.9, 0.8, 0.7, 0.6])

    def ellipsoid_below_plane(designs: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the ellipsoid performance column and the x0 + x2 <= 0.2 feasibility column."""
        performance = np.sum((designs / scales) ** 2, axis=1, keepdims=True)
        feasibility = designs[:, [0]] + designs[:, [2]] - 0.2
        return performance, feasibility

    layout = ComponentLayout((np.array([0, 1]), np.array([2, 3])), 4)

    def kept_rows(apply_leanness: LeannessPolicy, enabled: bool) -> BoolArray:
        """Return the product membership of the evaluated rows of one seeded run."""
        options = ComponentSsoOptions(
            number_samples=60,
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=0,
            growth_rate=0.1,
            apply_leanness=apply_leanness,
            save_evaluated_samples=True,
            save_trimming_diagnostics=True,
            **{option: enabled},
        )
        result = optimize_components(
            MappingEvaluator(
                ellipsoid_below_plane,
                performance_upper=np.array([1.0]),
                physical_upper=np.array([0.0]),
            ),
            Box(np.full(4, -0.2), np.full(4, 0.2)),
            Box(np.full(4, -1.0), np.full(4, 1.0)),
            layout,
            options=options,
            rng=3,
        )
        rows = np.vstack(
            [
                record.evaluated_samples
                for record in result.iterations
                if record.evaluated_samples is not None
            ]
        )
        return np.logical_and.reduce(
            [
                region.classify(rows[:, indices]).is_inside
                for region, indices in zip(result.candidate_regions, layout.indices, strict=True)
            ]
        )

    # Both options decide the same cuts, so evaluated rows keep their membership. Only one
    # iteration runs, because later stored regions can differ.
    default = kept_rows(LeannessPolicy.ALWAYS, enabled=False)
    faster = kept_rows(LeannessPolicy.ALWAYS, enabled=True)
    without_leanness = kept_rows(LeannessPolicy.NEVER, enabled=False)
    np.testing.assert_array_equal(faster, default)
    # A run without leanness keeps more rows, which shows that leanness cut.
    assert np.count_nonzero(without_leanness) > np.count_nonzero(default)


def test_previous_evaluations_are_reused_without_reevaluation() -> None:
    """Reused rows keep their prior labels for trimming and are not evaluated again."""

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


@pytest.mark.parametrize(("maximum", "reused"), [(None, [0, 2, 4, 6]), (3, [0, 2, 3, 3])])
def test_reused_sample_cap_keeps_only_the_newest_reused_rows(
    maximum: int | None, reused: list[int]
) -> None:
    """The reuse cap keeps only the newest reused rows and does not change the evaluated rows."""
    evaluator = CountingThresholdEvaluator()
    trimmer = RecordingComponentTrimmer()
    options = ComponentSsoOptions(
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=3,
        number_samples=2,
        candidate_sampler=FixedComponentSampler(),
        trimmer=trimmer,
        reuse_previous_samples=True,
        maximum_reused_samples=maximum,
        use_shape_samples_exploration=False,
        use_shape_samples_consolidation=False,
        apply_leanness=LeannessPolicy.NEVER,
    )
    result = optimize_components(
        evaluator, _UNIT_SQUARE, _UNIT_SQUARE, _TWO_COMPONENTS, options=options
    )
    # No consolidation batch is pure, so each one trims. Reused rows grow 2, 4, 6, and a
    # cap of three keeps the newest three.
    assert [item.number_reused_samples for item in result.iterations] == reused
    assert [points.shape[0] for points, _ in trimmer.calls] == [2 + count for count in reused]
    assert [item.number_evaluated_samples for item in result.iterations] == [2, 2, 2, 2]


def test_padding_is_bounded_supplemented_and_passed_to_trimming() -> None:
    """Padding is supplemented to its bound, passed to trimming as not viable, and counted."""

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
    # Two samples, two supplied padding rows, and one supplement meet the three-row cap.
    assert trimmer.calls[0][0].shape[0] == 5
    assert not np.any(trimmer.calls[0][1][-3:])
    assert result.iterations[0].number_padding_samples_generated == 3
    assert result.iterations[0].number_padding_samples_used == 3
    metrics = postprocess_components(result)
    np.testing.assert_array_equal(metrics.generated_padding, [3])
    np.testing.assert_array_equal(metrics.used_padding, [3])
    np.testing.assert_allclose(metrics.padding_ratio, [0.6])


def test_disabled_padding_draws_no_supplement() -> None:
    """With use_padding False, a padding minimum draws no supplemental rows."""

    def padding_sampler(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        """Fail, because no supplement is expected."""
        raise AssertionError("padding_sampler was called")

    options = ComponentSsoOptions(
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=0,
        number_samples=2,
        minimum_padding=3,
        maximum_padding=3,
        use_padding=False,
        candidate_sampler=FixedComponentSampler(),
        padding_sampler=padding_sampler,
        trimmer=RecordingComponentTrimmer(),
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
    assert result.iterations[0].number_padding_samples_generated == 0


def test_component_adaptive_growth_uses_the_supplied_factor() -> None:
    """Component exploration applies the supplied growth adaptation factor."""

    adaptation_calls: list[float] = []

    def halve_growth(
        purity: float,
        target: float,
        dimension: int,
        acceptable_fraction: float,
    ) -> float:
        """Record the purity and return the factor 0.5."""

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
    # Half of the rows are acceptable. Growth 0.1 times the factor 0.5 gives 0.05.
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
    """Return the rows at fractions 0.2 and 0.8 of each one-dimensional component interval."""
    del rng, controls
    rows = np.column_stack(
        [region.sampling_box.interpolate(np.array([[0.2], [0.8]]))[:, 0] for region in regions]
    )
    return SamplingResult(np.resize(rows, (count, layout.dimension)), np.empty((0, 2)), count, 1)


def _left_half_acceptable(samples: FloatArray) -> DesignEvaluation:
    """Accept designs with x0 <= 0.5 and keep every row physically feasible."""
    return DesignEvaluation(samples[:, :1] - 0.5, -np.ones((len(samples), 1)))


@pytest.mark.parametrize(
    ("tolerance", "geometry_work", "iterations", "reason"),
    [
        (1e9, GeometryWorkPolicy(), 2, SsoTerminationReason.EXPLORATION_CONVERGED),
        (1e-12, GeometryWorkPolicy(), 3, SsoTerminationReason.ITERATION_LIMIT),
        (
            1e9,
            GeometryWorkPolicy(maximum_cells=1, maximum_combinations=1),
            3,
            SsoTerminationReason.GEOMETRY_INCOMPLETE,
        ),
    ],
)
def test_component_exploration_converges_only_within_its_geometry_tolerance(
    tolerance: float,
    geometry_work: GeometryWorkPolicy,
    iterations: int,
    reason: SsoTerminationReason,
) -> None:
    """Exploration converges only on met purity and an available geometry change in tolerance."""
    # Each trim moves the first boundary, so a tiny tolerance or capped geometry work never
    # converges. The numeric seed has no earlier regions, so convergence needs batch two.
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
    """Nonfixed consolidation stops only after the batch purity meets its target."""
    # The first batch has purity 0.5. After trimming, the second has purity 1.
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
    """Shape points guide trimming but do not protect geometry in final leanness."""

    trimmer = RecordingComponentTrimmer()

    def shape_sampler(
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        sampling_box: Box,
        shape_type: ShapeType,
        rng: np.random.Generator,
        *,
        controls: ShapeSamplingControls,
    ) -> SamplingResult:
        """Return the fixed shape row (0.4, 0.4) without sampling work."""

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
    """Low-purity growth rolls back to the factory seed, and the run reports no-valid-sample."""

    class EnvelopeRegion(PlanarRegion):
        """Initialize a starting region with explicit bounds for the rollback test."""

        def initialize_from_box(self, initial_box: Box) -> PlanarRegion:
            """Ignore the input box and initialize the fixed seed interval [0.4, 0.6]."""

            del initial_box
            return super().initialize_from_box(Box([0.4], [0.6]))

    def low_purity_sampler(
        regions: Sequence[CandidateRegion],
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
    # The default rollback factor 0.2 reduces the rate from 0.1 to 0.02.
    assert result.iterations[0].growth_rate_after_rollback == pytest.approx(0.02, rel=1e-12)
    for region in result.candidate_regions:
        np.testing.assert_allclose(region.sampling_box.as_array(), [[0.4], [0.6]], atol=1e-12)
    # No batch is accepted, so the regions keep no evaluated witness.
    assert not result.has_useful_retained_evidence
    assert result.termination_reason is SsoTerminationReason.NO_VALID_SAMPLE


@pytest.mark.parametrize("leanness", [LeannessPolicy.ALWAYS, LeannessPolicy.END_ONLY])
def test_final_leanness_after_a_pure_consolidation_sample_keeps_only_the_useful_row(
    leanness: LeannessPolicy,
) -> None:
    """Final leanness uses the evidence of a pure consolidation batch that skipped the main trim."""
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
    # Both rows are good, so the batch meets purity 0.5. Only the first is physically feasible.
    assert result.termination_reason is SsoTerminationReason.CONSOLIDATION_COMPLETE
    np.testing.assert_array_equal(
        result.candidate_regions[0].classify(points).is_inside, [True, False]
    )


@pytest.mark.parametrize("evaluation_cap", [None, 3])
@pytest.mark.parametrize("fixed_iterations", [False, True])
def test_optimizer_retains_region_and_reports_unavailable_boundary_work(
    evaluation_cap: int | None, fixed_iterations: bool
) -> None:
    """A geometry work cap keeps the region and reports incomplete change, not convergence."""
    points = np.array([[0.25, 0.25], [0.25, 0.75], [0.75, 0.5]])

    def evaluator(samples: FloatArray) -> DesignEvaluation:
        """Return x0 - 0.5, which accepts the two rows left of x0 = 0.5."""
        return DesignEvaluation(samples[:, :1] - 0.5, -np.ones((samples.shape[0], 1)))

    domain = Box([0, 0], [1, 1])
    result = optimize_components(
        evaluator,
        (PlanarRegion(domain).initialize_from_box(domain),),
        domain,
        ComponentLayout(([0, 1],), 2),
        options=ComponentSsoOptions(
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=0,
            maximum_function_evaluations=evaluation_cap,
            number_samples=3,
            growth_rate=0,
            adaptive_growth=False,
            exploration_purity=0.6,
            fixed_exploration_iterations=fixed_iterations,
            save_geometry_change=True,
            geometry_work=GeometryWorkPolicy(1, maximum_combinations=1),
            apply_leanness=LeannessPolicy.NEVER,
            use_padding=False,
            use_shape_samples_exploration=False,
            candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                points, np.empty((0, 2)), count, 1
            ),
        ),
    )
    primary_limit = (
        SsoTerminationReason.ITERATION_LIMIT
        if evaluation_cap is None
        else SsoTerminationReason.EVALUATION_LIMIT
    )
    # Unavailable change follows a reached limit as a secondary reason. With fixed
    # iterations, the comparison is only a diagnostic and cannot change the reason.
    expected = (
        (primary_limit,)
        if fixed_iterations
        else (primary_limit, SsoTerminationReason.GEOMETRY_INCOMPLETE)
    )
    assert result.termination_reasons == expected
    assert result.termination_reason is (
        SsoTerminationReason.GEOMETRY_INCOMPLETE
        if not fixed_iterations and evaluation_cap is None
        else primary_limit
    )
    assert result.candidate_regions[0].classify(points[:2]).is_inside.all()
    assert result.final_measure is not None and result.final_measure > 0
    assert any(not item.complete and item.change is None for item in result.final_geometry_evidence)
    assert any(
        not item.complete for record in result.iterations for item in record.geometry_evidence
    )


@pytest.mark.parametrize("policy", [LeannessPolicy.ALWAYS, LeannessPolicy.END_ONLY])
def test_useful_shape_rows_are_intermediate_anchors_only(policy: LeannessPolicy) -> None:
    """A useful shape row anchors intermediate trimming but cannot protect final geometry."""
    points = np.array([[0.2], [0.8]])
    observed_anchors: list[np.ndarray] = []

    def evaluator(values: FloatArray) -> DesignEvaluation:
        """Label every row good; only rows at most 0.5 are physically feasible."""
        return DesignEvaluation(-np.ones_like(values), values - 0.5)

    def trimmer(
        samples: FloatArray,
        viable: BoolArray,
        order: IntArray,
        regions: tuple[CandidateRegion, ...],
        layout: ComponentLayout,
        **options: object,
    ) -> ComponentTrimResult:
        """Check that the shape row 0.7 is a viable anchor and return the regions unchanged."""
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
    """A custom trim that expands the active candidate is rejected, even inside the design space."""

    def evaluator(points: FloatArray) -> DesignEvaluation:
        """Return points - 0.5, so the upper row is rejected and consolidation trims."""
        return DesignEvaluation(points - 0.5, -np.ones_like(points))

    def trimmer(
        samples: FloatArray,
        viable: BoolArray,
        order: IntArray,
        regions: tuple[CandidateRegion, ...],
        layout: ComponentLayout,
        **options: object,
    ) -> ComponentTrimResult:
        """Return the full declared domain, which expands the active candidate."""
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
    """An all-rejected consolidation batch logs a warning, keeps the region, and stops."""

    domain = Box(np.zeros(1), np.ones(1))
    options = ComponentSsoOptions(
        maximum_exploration_iterations=0,
        maximum_consolidation_iterations=3,
        number_samples=8,
        logging_level="warn",
    )
    with caplog.at_level(logging.WARNING, logger="designoptpy.sso.component"):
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
    """Sampler proposals on a purity shortcut include the supplemental padding rows."""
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
    # One primary proposal plus five padding proposals.
    assert record.sampler_proposals == 6
    assert record.number_padding_samples_generated == 5
    assert record.number_shape_samples_used == 0
    assert record.purity == pytest.approx(1.0)


@pytest.mark.parametrize("mode", ["partial", "configured"])
def test_sampler_exhaustion_ends_the_run_with_work_limit_and_keeps_completed_records(
    mode: str,
) -> None:
    """Sampler exhaustion ends the run with work-limit and keeps completed and attempted work."""
    generated = []

    def inside_then_rejected(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Return rows at fraction 0.1 on the first call and at 0.9, beyond the cut, afterwards."""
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
        config = _build_options(
            ComponentSsoOptions,
            options,
            {"candidate_sampler_options": {"sampler": inside_then_rejected}},
        )
    result = optimize_components(
        accepted,
        (region,),
        domain,
        ComponentLayout(([0, 1],), 2),
        options=config,
        rng=np.random.default_rng(2),
    )
    # The second iteration finds no row inside the cut within three proposals. The last
    # evaluated batch was pure, so consolidation-complete leads and the work limit follows.
    assert result.termination_reasons == (
        SsoTerminationReason.CONSOLIDATION_COMPLETE,
        SsoTerminationReason.WORK_LIMIT,
    )
    assert len(result.iterations) == 1
    assert result.iterations[0].sampler_proposals == 1
    # The total charges one completed proposal and three attempted proposals.
    assert sum(len(rows) for rows in generated) == 4
    assert result.sampler_proposals == 4


def _wrapped_individual_sampler(wrapping: str) -> ComponentSamplingStrategy:
    """Return the built-in individual sampler, plain or wrapped by partial or lambda."""
    if wrapping == "plain":
        return sample_individual_feasible
    if wrapping == "partial":
        # 1000 is already the default, so the partial changes no setting.
        return partial(sample_individual_feasible, maximum_batches=1000)
    return lambda regions, layout, count, rng, *, controls: sample_individual_feasible(
        regions, layout, count, rng, controls=controls
    )


def _inside_centered_circle(samples: FloatArray) -> DesignEvaluation:
    """Accept designs inside the circle of radius 0.5 around (0.5, 0.5)."""
    radius = np.sum((samples - 0.5) ** 2, axis=1, keepdims=True)
    return DesignEvaluation(radius - 0.25, np.empty((len(samples), 0)))


def test_sampler_wrapping_does_not_change_a_capped_run() -> None:
    """Plain, partial, and lambda forms of one sampler give the same capped run."""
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
    """A sampler cap below the component minimum stops the run before any sampling or evaluation."""
    evaluated = []

    def model(samples: FloatArray) -> DesignEvaluation:
        """Record model work, which the cap must prevent."""
        evaluated.append(len(samples))
        return accepted(samples)

    # Two rows of two components need four local proposals, but the cap is three.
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
    """A custom sampler receives the proposal cap and the padding cap, zero when padding is off."""
    received: list[SamplingControls] = []

    def sampler(
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Record the controls and return rows at 0.5."""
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
    """Unavailable trim geometry keeps safe regions and reports its causes, not convergence."""

    @dataclass(frozen=True, slots=True, eq=False)
    class UnavailableRegion(PlanarRegion):
        """Inject a region that cannot represent a requested trimming proposal."""

        failure_status: str = "arithmetic-unavailable"

        def propose_trimming(
            self,
            samples: ArrayLike,
            remove_index: int,
            is_keep: ArrayLike,
        ) -> Never:
            """Raise the geometry-unavailable error of the selected status."""
            del samples, remove_index, is_keep
            if self.failure_status == "arithmetic-unavailable":
                raise TrimmingGeometryUnavailableError("controlled proposal arithmetic")
            raise GeometryUnavailableError(
                "controlled proposal certification", status=self.failure_status
            )

    def sampler(
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return the rows at fractions 0.2 and 0.8 of the domain."""
        del regions, count, rng, controls
        rows = domain.interpolate(np.array([[0.2] * layout.dimension, [0.8] * layout.dimension]))
        return SamplingResult(rows, np.empty((0, layout.dimension)), 2, 1)

    observed = []

    def model(samples: FloatArray) -> DesignEvaluation:
        """Label the second row physically infeasible, and also bad except at the final stage."""
        observed.append(len(samples))
        return DesignEvaluation(
            np.array([[-1.0], [-1.0 if stage == "final" else 1.0]]),
            np.array([[-1.0], [1.0]]),
        )

    def unchanged(
        samples: ArrayLike,
        is_viable: ArrayLike,
        order: ArrayLike,
        regions: Sequence[PlanarRegion],
        layout: ComponentLayout,
        **kwargs: object,
    ) -> ComponentTrimResult:
        """Return the regions unchanged as a complete search, so only leanness removes geometry."""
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
    # No trim can complete, so the run uses every scheduled iteration. In the final stage,
    # the pure batch leads, then the unavailable leanness, then the two-row evaluation cap.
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
    if stage == "final":
        # The final leanness has its own record; the pure batch ran no search of its own.
        assert result.final_leanness is not None
        assert result.final_leanness.search_complete is False
        assert result.final_leanness.trimming_geometry_evidence
        assert all(not record.trimming_geometry_evidence for record in result.iterations)
    else:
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
    """An unavailable trim outranks a reached evaluation or iteration limit."""

    @dataclass(frozen=True, slots=True, eq=False)
    class UnavailableRegion(PlanarRegion):
        """Inject a region that cannot represent a requested trimming proposal."""

        def propose_trimming(
            self,
            samples: ArrayLike,
            remove_index: int,
            is_keep: ArrayLike,
        ) -> Never:
            """Raise an arithmetic-unavailable geometry error."""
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
    # One two-row batch uses the two-row cap, so no second iteration runs.
    assert len(result.iterations) == 1
    assert result.iterations[0].trimming_search_complete is False
    assert result.termination_reason is SsoTerminationReason.GEOMETRY_UNAVAILABLE


@pytest.mark.parametrize("case", ["trim", "rollback", "satisfied-purity"])
def test_component_progress_measure_matches_the_accepted_iteration_state(
    case: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Progress logs the accepted trimmed measure, or the prior one after rollback or no trim."""
    domain = Box([0.0], [1.0])

    def sampler(
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return the retained row 0.2 and the rejected row 0.8."""
        del regions, layout, count, rng, controls
        return SamplingResult(np.array([[0.2], [0.8]]), np.empty((0, 1)), 2, 1)

    def evaluate(points: FloatArray) -> DesignEvaluation:
        """Label every row good for satisfied-purity, else return x0 - 0.5."""
        deficit = -np.ones((len(points), 1)) if case == "satisfied-purity" else points - 0.5
        return DesignEvaluation(deficit, np.empty((len(points), 0)))

    def trimmer(
        samples: ArrayLike,
        viable: ArrayLike,
        order: ArrayLike,
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        **options: object,
    ) -> ComponentTrimResult:
        """Return the interval [0, 0.4] with its measure 0.4."""
        del samples, viable, order, regions, layout, options
        return ComponentTrimResult(
            (BoundingBoxRegion(domain, Box([0.0], [0.4])),), np.array([0.4]), (None,)
        )

    with caplog.at_level(logging.INFO, logger="designoptpy.sso.component"):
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
        if record.name == "designoptpy.sso.component" and record.levelno == logging.INFO
        if (match := re.search(r"\bmeasure=([-+0-9.eE]+)", record.getMessage()))
    ]
    assert measures, "component progress must include its semantic numeric measure"
    # The cut keeps [0, 0.4]. Rollback and satisfied purity keep the prior unit interval.
    expected = 0.4 if case == "trim" else 1.0
    record = result.iterations[0]
    assert record.measure_after_trim == pytest.approx(expected, abs=1e-12)
    assert result.candidate_regions[0].measure == pytest.approx(expected, abs=1e-12)
    # Progress uses six significant digits; allow its documented display precision.
    np.testing.assert_allclose(measures, record.measure_after_trim, rtol=1e-6, atol=1e-6)


def test_custom_geometry_change_controls_component_convergence() -> None:
    """A custom geometry change metric decides convergence, and an invalid value raises."""
    calls: list[tuple[int, int]] = []

    def metric(
        previous: tuple[CandidateRegion, ...], current: tuple[CandidateRegion, ...]
    ) -> float:
        """Record the two region counts and report zero change."""
        calls.append((len(previous), len(current)))
        return 0.0

    settings = dict(
        maximum_exploration_iterations=4,
        maximum_consolidation_iterations=0,
        fixed_exploration_iterations=False,
        exploration_geometry_tolerance=0.0,
        exploration_purity=0.5,
        number_samples=2,
        candidate_sampler=_interval_quarter_rows,
        use_padding=False,
        use_shape_samples_exploration=False,
        apply_leanness=LeannessPolicy.NEVER,
    )
    result = optimize_components(
        _left_half_acceptable,
        _UNIT_SQUARE,
        _UNIT_SQUARE,
        _TWO_COMPONENTS,
        options=ComponentSsoOptions(**settings, geometry_change=metric),
    )
    assert result.termination_reason is SsoTerminationReason.EXPLORATION_CONVERGED
    assert len(result.iterations) == 2
    # The metric runs from the second batch, because a numeric seed defines no earlier regions.
    assert calls == [(2, 2)]
    with pytest.raises(ValueError, match="geometry_change"):
        optimize_components(
            _left_half_acceptable,
            _UNIT_SQUARE,
            _UNIT_SQUARE,
            _TWO_COMPONENTS,
            options=ComponentSsoOptions(
                **settings, geometry_change=lambda previous, current: float("nan")
            ),
        )
    with pytest.raises(TypeError, match="geometry_change"):
        ComponentSsoOptions(geometry_change=0.01)  # type: ignore[arg-type]


def test_a_dropped_proposal_blocks_convergence_and_keeps_iteration_leanness() -> None:
    """A dropped proposal makes the search incomplete, and iteration leanness still runs."""

    @dataclass(frozen=True, slots=True, eq=False)
    class DroppedProposalRegion(PlanarRegion):
        """Planar region whose proposals are always unavailable."""

        def propose_trimming(
            self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
        ) -> tuple[np.ndarray, tuple[PlanarCut, ...]]:
            """Raise an arithmetic-unavailable geometry error."""
            raise GeometryUnavailableError("controlled", status="arithmetic-unavailable")

    lean_calls: list[int] = []

    def counted_order(is_exclude: ArrayLike, score: ArrayLike, **keywords: object) -> np.ndarray:
        """Count one leanness pass and return the default trimming order."""
        lean_calls.append(1)
        return trimming_order(is_exclude, score, **keywords)  # type: ignore[arg-type]

    domain = Box([0.0, 0.0], [1.0, 1.0])
    result = optimize_components(
        _left_half_acceptable,
        (DroppedProposalRegion(domain).initialize_from_box(domain),),
        domain,
        ComponentLayout(([0, 1],), 2),
        options=ComponentSsoOptions(
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=0,
            fixed_exploration_iterations=False,
            exploration_geometry_tolerance=1.0,
            exploration_purity=0.0,
            growth_rate=0.0,
            adaptive_growth=False,
            number_samples=4,
            use_padding=False,
            use_shape_samples_exploration=False,
            apply_leanness=LeannessPolicy.ALWAYS,
            leanness_orderer=counted_order,
        ),
        rng=3,
    )
    # One iteration leanness pass and one final pass.
    assert len(lean_calls) == 2
    assert result.iterations[0].trimming_search_complete is False
    assert SsoTerminationReason.EXPLORATION_CONVERGED not in result.termination_reasons
    assert SsoTerminationReason.GEOMETRY_UNAVAILABLE in result.termination_reasons


def _ball(samples: FloatArray) -> DesignEvaluation:
    """Evaluate the ball requirement ``sum(x**2) <= 0.5`` without physical requirements."""
    return DesignEvaluation(
        np.sum(samples**2, axis=1, keepdims=True) - 0.5, np.empty((len(samples), 0))
    )


def _ball_run(options: ComponentSsoOptions) -> ComponentOptimizationResult:
    """Run component SSO on the 4-D ball with two two-variable components and seed 4."""
    return optimize_components(
        _ball,
        Box([-0.1] * 4, [0.1] * 4),
        Box([-1.0] * 4, [1.0] * 4),
        # Two-variable components get oblique cuts, so their measure estimates depend on the seed.
        ComponentLayout((np.array([0, 1]), np.array([2, 3])), 4),
        options=replace(
            options,
            maximum_exploration_iterations=4,
            maximum_consolidation_iterations=1,
            number_samples=40,
            growth_rate=0.2,
            adaptive_growth=False,
        ),
        rng=4,
    )


def test_component_measure_options_set_the_measure_estimates() -> None:
    """The run measure options set the final estimates, with a separate seed per component."""
    result = _ball_run(
        ComponentSsoOptions(
            measure_options=MeasureOptions(number_samples=2000, seed=7, confidence_level=0.9)
        )
    )
    assert result.final_component_measure is not None
    assert len(result.final_measure_estimates) == 2
    assert any(cast(PlanarRegion, region).cuts for region in result.candidate_regions)
    for component, (estimate, region) in enumerate(
        zip(result.final_measure_estimates, result.candidate_regions, strict=True)
    ):
        assert estimate is not None
        assert estimate.seed == 7 + component
        assert estimate.confidence_level == 0.9
        # A region without cuts equals its envelope, so its estimate draws no sample.
        assert estimate.sample_count == (2000 if cast(PlanarRegion, region).cuts else 0)
        assert result.final_component_measure[component] == estimate.value


def test_default_measure_options_follow_the_component_seed_rule() -> None:
    """Default component measures use the seed ``MEASURE_ESTIMATION_SEED + i`` for component i."""
    result = _ball_run(ComponentSsoOptions())
    assert result.final_component_measure is not None
    regions = cast(tuple[PlanarRegion, ...], result.candidate_regions)
    # The measure property uses the same default count and seed as component 0.
    assert result.final_component_measure[0] == regions[0].measure
    for component, region in enumerate(regions):
        expected = region.estimate_measure(seed=MEASURE_ESTIMATION_SEED + component).value
        assert result.final_component_measure[component] == expected
    # The shared seed gives another value here, so the test detects a shared stream.
    shared = regions[1].estimate_measure(seed=MEASURE_ESTIMATION_SEED).value
    assert result.final_component_measure[1] != shared


def test_component_measure_batch_size_reaches_the_estimates_and_keeps_the_run() -> None:
    """A measure batch size reaches every component estimate and keeps the final measures."""
    one_batch = _ball_run(
        ComponentSsoOptions(measure_options=MeasureOptions(number_samples=2000, seed=7))
    )
    batched = _ball_run(
        ComponentSsoOptions(
            measure_options=MeasureOptions(number_samples=2000, seed=7, evaluation_batch_size=300)
        )
    )
    assert batched.final_component_measure is not None
    # The batches continue one row-major generator stream, so only the recorded batch size
    # differs from the one-batch run.
    np.testing.assert_array_equal(
        batched.final_component_measure, one_batch.final_component_measure
    )
    assert any(cast(PlanarRegion, region).cuts for region in batched.candidate_regions)
    for estimate, reference in zip(
        batched.final_measure_estimates, one_batch.final_measure_estimates, strict=True
    ):
        assert estimate is not None and reference is not None
        assert estimate.evaluation_batch_size == 300
        assert replace(estimate, evaluation_batch_size=None) == reference
    with pytest.raises(ValueError, match="evaluation_batch_size"):
        MeasureOptions(evaluation_batch_size=0)
    with pytest.raises(TypeError, match="evaluation_batch_size"):
        MeasureOptions(evaluation_batch_size=True)


def test_regions_without_estimates_report_no_measure_evidence() -> None:
    """Exact box regions report no Monte Carlo measure evidence."""
    result = _ball_run(ComponentSsoOptions(candidate_factories=BoundingBoxRegion))
    assert result.final_measure_estimates == (None, None)
    assert result.final_component_measure is not None


def _physical_disk(samples: FloatArray) -> DesignEvaluation:
    """Evaluate the disk requirement and the physical feasibility requirement ``x2 <= 0.3``."""
    # Under the default requirement space Omega2, good rows above x2 = 0.3 are not useful,
    # so leanness has rows to remove.
    return DesignEvaluation(np.sum(samples**2, axis=1, keepdims=True) - 0.5, samples[:, 1:2] - 0.3)


def _physical_disk_run(
    options: ComponentSsoOptions,
    *,
    layout: ComponentLayout = _TWO_COMPONENTS,
    rng: int = 0,
) -> ComponentOptimizationResult:
    """Run component SSO on the physical disk fixture from [-0.1, 0.1]**2 in [-1, 1]**2."""
    return optimize_components(
        _physical_disk,
        Box([-0.1, -0.1], [0.1, 0.1]),
        Box([-1.0, -1.0], [1.0, 1.0]),
        layout,
        options=options,
        rng=rng,
    )


def test_end_only_leanness_has_its_own_final_record() -> None:
    """End-only leanness reports its work in a final record; no leanness leaves it unavailable."""
    common = {
        "maximum_exploration_iterations": 2,
        "maximum_consolidation_iterations": 1,
        "number_samples": 30,
    }
    end_only = _physical_disk_run(
        ComponentSsoOptions(**common, apply_leanness=LeannessPolicy.END_ONLY)  # type: ignore[arg-type]
    )
    assert all(record.leanness_combined_updates is None for record in end_only.iterations)
    assert all(record.leanness_per_removal_updates is None for record in end_only.iterations)
    final = end_only.final_leanness
    assert final is not None
    for count in (
        final.shortcut_trials,
        final.rank_deficient_trials,
        final.combined_updates,
        final.per_removal_updates,
        final.combined_update_fallbacks,
        final.candidates_proposed,
        final.candidates_completed,
        final.diagnostics_generated,
    ):
        assert count >= 0
    assert end_only.leanness_combined_updates == final.combined_updates
    assert end_only.leanness_per_removal_updates == final.per_removal_updates
    assert end_only.leanness_combined_update_fallbacks == final.combined_update_fallbacks
    never = _physical_disk_run(
        ComponentSsoOptions(**common, apply_leanness=LeannessPolicy.NEVER)  # type: ignore[arg-type]
    )
    assert never.final_leanness is None
    assert never.leanness_combined_updates is None
    assert never.leanness_per_removal_updates is None
    assert never.leanness_combined_update_fallbacks is None


def test_deferred_leanness_counts_combined_updates() -> None:
    """The leanness update counts follow the update path that the option selects."""
    common = {
        "maximum_exploration_iterations": 3,
        "maximum_consolidation_iterations": 1,
        "number_samples": 30,
        "apply_leanness": LeannessPolicy.ALWAYS,
    }
    deferred = _physical_disk_run(
        ComponentSsoOptions(**common, defer_leanness_updates=True)  # type: ignore[arg-type]
    )
    lean_records = [
        record for record in deferred.iterations if record.leanness_combined_updates is not None
    ]
    assert any(cast(int, record.leanness_combined_updates) >= 1 for record in lean_records)
    # A fallback happens at most once per leanness call.
    assert all(record.leanness_combined_update_fallbacks in (0, 1) for record in lean_records)
    per_removal = _physical_disk_run(
        ComponentSsoOptions(**common, defer_leanness_updates=False)  # type: ignore[arg-type]
    )
    lean_records = [
        record for record in per_removal.iterations if record.leanness_combined_updates is not None
    ]
    assert lean_records
    assert all(record.leanness_combined_updates == 0 for record in lean_records)
    assert any(cast(int, record.leanness_per_removal_updates) > 0 for record in lean_records)


@dataclass(frozen=True, slots=True, eq=False)
class _SingleCutPlanarRegion(PlanarRegion):
    """Planar region whose update is unavailable for more than one new cut."""

    # Leanness cannot combine several cuts here, so the deferred path must fall back to one
    # update per exclusion.
    def apply_trimming(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike,
        information: Sequence[object],
        *,
        trial: bool = False,
    ) -> PlanarRegion:
        """Apply at most one new cut, or raise an arithmetic-unavailable error."""
        if len(information) > 1:
            raise GeometryUnavailableError(
                "the test region applies one cut at a time", status="arithmetic-unavailable"
            )
        return PlanarRegion.apply_trimming(self, samples, is_inside, information, trial=trial)


def test_failed_combined_leanness_update_falls_back() -> None:
    """A failed combined leanness update falls back to per-removal updates with the same result."""

    def good_below_line(samples: FloatArray) -> DesignEvaluation:
        """Return a good performance deficit and the physical deficit ``x2 - 0.3``."""
        return DesignEvaluation(-np.ones((len(samples), 1)), samples[:, 1:2] - 0.3)

    # Every row is good, so only leanness removes the rows above x2 = 0.3. The fallback is
    # the path of defer_leanness_updates=False, so both runs keep the same rows and measures.
    results = [
        optimize_components(
            good_below_line,
            Box([-0.5, -0.5], [0.5, 0.5]),
            Box([-1.0, -1.0], [1.0, 1.0]),
            _TWO_COMPONENTS,
            options=ComponentSsoOptions(
                maximum_exploration_iterations=1,
                maximum_consolidation_iterations=0,
                number_samples=30,
                apply_leanness=LeannessPolicy.ALWAYS,
                defer_leanness_updates=defer,
                candidate_factories=_SingleCutPlanarRegion,
                save_evaluated_samples=True,
                save_candidate_regions_after_trim=True,
            ),
            # With seed 2, the deferred pass collects more than one cut in a component.
            rng=2,
        )
        for defer in (True, False)
    ]
    deferred, per_removal = (result.iterations[0] for result in results)
    assert deferred.leanness_combined_update_fallbacks == 1
    assert per_removal.leanness_combined_update_fallbacks == 0
    np.testing.assert_array_equal(
        deferred.component_measure_after_trim, per_removal.component_measure_after_trim
    )
    assert deferred.evaluated_samples is not None
    assert deferred.candidate_regions_after_trim is not None
    assert per_removal.candidate_regions_after_trim is not None
    for component, indices in enumerate(_TWO_COMPONENTS.indices):
        local = deferred.evaluated_samples[:, indices]
        np.testing.assert_array_equal(
            cast(CandidateRegion, deferred.candidate_regions_after_trim[component])
            .classify(local)
            .is_inside,
            cast(CandidateRegion, per_removal.candidate_regions_after_trim[component])
            .classify(local)
            .is_inside,
        )


def test_leanness_counts_hull_shortcut_trials() -> None:
    """Leanness counts hull shortcut trials only when the hull opts in."""
    layout = ComponentLayout((np.array([0, 1]),), 2)

    def shortcut_count(fast: bool) -> int:
        """Return the leanness shortcut trials of a hull run with fast_trial_membership=fast."""
        result = _physical_disk_run(
            ComponentSsoOptions(
                maximum_exploration_iterations=3,
                maximum_consolidation_iterations=1,
                number_samples=30,
                apply_leanness=LeannessPolicy.ALWAYS,
                candidate_factories=partial(ConvexHullRegion, fast_trial_membership=fast),
            ),
            layout=layout,
        )
        final = 0 if result.final_leanness is None else result.final_leanness.shortcut_trials
        return sum(record.leanness_shortcut_trials for record in result.iterations) + final

    assert shortcut_count(True) > 0
    assert shortcut_count(False) == 0
