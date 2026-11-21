# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the component solution space optimization (SSO) workflow.

The component workflow keeps one candidate region per component. It samples designs inside all
regions, labels the designs, and trims the regions. Each test controls the samples and deficits.
It checks the returned regions and the result signals, such as the termination reason.
"""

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
    """Accept every design through a satisfied performance requirement.

    Parameters
    ----------
    samples : ndarray of float
        Finite real design matrix with one row per sample and one column per coordinate.

    Returns
    -------
    DesignEvaluation
        Evaluation with performance shape (n, 1) filled with -1 and physical shape (n, 0).

    Notes
    -----
    One deficit of -1 satisfies the performance requirement. There are no physical requirement
    columns.
    """
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def _good(points: FloatArray) -> DesignEvaluation:
    """Return strictly good, physically feasible labels for every controlled row.

    Parameters
    ----------
    points : ndarray of float
        Controlled design rows in global coordinate order.

    Returns
    -------
    DesignEvaluation
        Evaluation with one performance and one physical column, both filled with -1 for every
        input row.

    Notes
    -----
    Both requirement groups receive -1, so every row is jointly acceptable and useful.
    """
    return DesignEvaluation(-np.ones((len(points), 1)), -np.ones((len(points), 1)))


def _fixed_candidate_sampler(points: FloatArray) -> Callable[..., SamplingResult]:
    """Return a candidate sampler that supplies the same controlled rows on every call.

    Parameters
    ----------
    points : ndarray of float
        Controlled design rows in global coordinate order.

    Returns
    -------
    callable
        Sampling callback with the controlled row-generation behavior described above.

    Notes
    -----
    The returned closure retains the supplied matrix and ignores changing candidates. Callers
    use it only when those rows lie inside every requested candidate.
    """

    def sampler(
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return the controlled rows and no padding.

        Parameters
        ----------
        regions : Sequence[CandidateRegion]
            Candidate component regions in layout order. Ignored by this controlled callback.
        layout : ComponentLayout
            Component-to-global coordinate mapping and complete design dimension. Ignored by
            this controlled callback.
        count : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.
        controls : SamplingControls
            Typed work and retention controls supplied at the callback boundary. Ignored by this
            controlled callback.

        Returns
        -------
        SamplingResult
            Controlled sample rows, padding rows, proposal count, and batch count. No model
            evaluations occur here.
        """
        return SamplingResult(points, np.empty((0, points.shape[1])), count, 1)

    return sampler


class CountingThresholdEvaluator:
    """Record batch sizes and label designs by their first coordinate."""

    def __init__(self, *, all_acceptable: bool = False) -> None:
        """Initialize an evaluator with optional all-acceptable performance.

        Parameters
        ----------
        all_acceptable : bool
            Whether performance is always satisfied and the threshold instead controls physical
            feasibility. Default: False.

        Returns
        -------
        None
            No return value.
        """

        self.all_acceptable = all_acceptable
        self.batch_sizes: list[int] = []

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return performance and physical deficits for one sample batch.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with one column per channel. With all_acceptable enabled, performance is
            -1 and physical deficit is x0 - 0.5; otherwise the channels exchange these rules.

        Notes
        -----
        The selected channel uses x0 - 0.5; the other channel is -1. Batch-size records count
        actual new model rows.
        """

        self.batch_sizes.append(samples.shape[0])
        performance = (
            np.full(samples.shape[0], -1.0) if self.all_acceptable else samples[:, 0] - 0.5
        )
        physical = samples[:, 0] - 0.5 if self.all_acceptable else np.full(samples.shape[0], -1.0)
        return DesignEvaluation(performance[:, None], physical[:, None])


class FixedComponentSampler:
    """Return repeatable evaluated and padding designs."""

    def __init__(self, *, padding: FloatArray | None = None) -> None:
        """Store an optional fixed padding array.

        Parameters
        ----------
        padding : ndarray of float | None
            Fixed full-design padding rows, or None for an empty two-coordinate padding matrix.
            Default: None.

        Returns
        -------
        None
            No return value.
        """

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
        """Generate alternating accepted and rejected evaluated rows.

        Parameters
        ----------
        regions : Sequence[CandidateRegion]
            Candidate component regions in layout order. Ignored by this controlled callback.
        layout : ComponentLayout
            Component-to-global coordinate mapping and complete design dimension.
        number_samples : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.
        controls : SamplingControls
            Typed work and retention controls supplied at the callback boundary. Ignored by this
            controlled callback.

        Returns
        -------
        SamplingResult
            Controlled sample rows, padding rows, proposal count, and batch count. No model
            evaluations occur here.

        Notes
        -----
        The repeated rows alternate x0 = 0.2 and 0.8. The threshold evaluator therefore assigns
        alternating accepted and rejected labels.
        """

        del regions, rng, controls
        base = np.array([[0.2, 0.2], [0.8, 0.8]])
        samples = np.resize(base, (number_samples, layout.dimension))
        return SamplingResult(samples, self.padding.copy(), number_samples, 1)


class RecordingComponentTrimmer:
    """Record trimming inputs while preserving all candidate regions."""

    def __init__(self) -> None:
        """Initialize empty call storage.

        No explicit arguments.

        Returns
        -------
        None
            No return value.
        """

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
        """Record sample and viability arrays and return unchanged regions.

        Parameters
        ----------
        samples : array-like
            Finite real design matrix with one row per sample and one column per coordinate.
        is_viable : array-like
            Boolean mask of jointly acceptable and useful rows supplied to trimming.
        order : array-like
            Zero-based removal indices, as a vector or a matrix with one removal order per
            column. Ignored by this controlled callback.
        regions : Sequence[CandidateRegion]
            Candidate component regions in layout order.
        layout : ComponentLayout
            Component-to-global coordinate mapping and complete design dimension. Ignored by
            this controlled callback.
        **kwargs : object
            Additional keyword options forwarded by the workflow. Ignored by this controlled
            callback.

        Returns
        -------
        ComponentTrimResult
            Component regions, their measures, and selected cut descriptions, with only the work
            facts explicitly supplied by this callback.

        Notes
        -----
        This callback intentionally reports no search work facts. Missing measures fall back to
        the current sampling-box measure for this controlled no-change result.
        """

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
        """Return a strictly positive deficit for every supplied sample.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance shape (n, 1) filled with +1 and physical shape (n, 0).

        Notes
        -----
        A positive performance deficit rejects every row. No physical requirements are imposed.
        """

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
    """A supplied region cannot evaluate an undeclared component coordinate.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Every initial local domain must be contained in its corresponding global design-space
    coordinates.

    Regression: Prevent supplied component regions from admitting undeclared coordinates.
    """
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
    """Equivalent tuple, list, and ndarray point forms initialize the same point geometry.

    Parameters
    ----------
    value : tuple[float, float] | list[float] | ndarray of float
        Point (0.3, 0.4) represented as a tuple, list, or NumPy vector.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A point seed is a zero-width box with equal lower and upper coordinate vectors.

    Regression: Prevent tuple, list, and ndarray point seeds from initializing different geometry.
    """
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
    """Zero growth keeps a point seed a point, so exploration cannot start.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A point cannot acquire nonzero proposal width when growth is zero.

    Regression: Prevent zero-growth point exploration from sampling or evaluating a degenerate seed.
    """
    evaluated: list[int] = []

    def model(designs: FloatArray) -> DesignEvaluation:
        """Record each evaluated batch.

        Parameters
        ----------
        designs : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with one satisfied performance column (-1) per design row and no physical
            requirement columns.

        Notes
        -----
        A point cannot acquire nonzero proposal width when growth is zero.
        """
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
    """A mixed sequence fails at initialization before region evaluation.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Initialization must interpret the complete seed as either numeric geometry or a sequence of
    regions.

    Regression: Reject ambiguous mixtures of numeric seed values and region objects.
    """
    with pytest.raises(ValueError, match="mixed"):
        optimize_components(
            accepted,
            (BoundingBoxRegion(Box([0], [1])), 0.5),
            Box([0], [1]),
            ComponentLayout((np.array([0]),), 1),
            options=_NO_ITERATIONS,
        )


def test_mixed_factories_initialize_in_declared_component_coordinates() -> None:
    """Distinct factory policies and seeds follow a nontrivial component layout.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each layout index vector orders the local bounds and its region-specific proposal policy.

    Regression: Mixed region factories using sorted or global coordinate order for local seeds.
    """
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
    """Default and advertised region factories explore outside box/point seeds.

    Parameters
    ----------
    constructor : callable or None
        Configured candidate-region factory, or None for the workflow default.
    seed : Box | list[float]
        Initial point or box geometry in the unit-square domain.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Accepted exploration grows point and box seeds while clipping each component envelope to its
    declared domain.

    Regression: Advertised factories staying frozen at the seed or growing beyond the domain.
    """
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
    """The component workflow retains viable rows and excludes a separable reject.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The first-coordinate threshold accepts 0.2 and 0.4 but rejects 0.9 within the unit square.

    Regression: Keep viable rows, remove separable rejection, and retain the true deficits.
    """

    domain = Box(np.zeros(2), np.ones(2))
    layout = ComponentLayout((np.array([0]), np.array([1])), 2)

    def threshold(samples: FloatArray) -> DesignEvaluation:
        """Make the first coordinate's upper half unacceptable.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with one performance column x0 - 0.5 and physical shape (n, 0).

        Notes
        -----
        The first-coordinate threshold accepts 0.2 and 0.4 but rejects 0.9 within the unit
        square.
        """
        return DesignEvaluation(samples[:, :1] - 0.5, np.empty((len(samples), 0)))

    def candidate_samples(
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return three known fractional x positions inside the current box.

        Parameters
        ----------
        regions : Sequence[CandidateRegion]
            Candidate component regions in layout order.
        layout : ComponentLayout
            Component-to-global coordinate mapping and complete design dimension. Ignored by
            this controlled callback.
        count : int
            Requested sample count, a nonnegative integer. Ignored by this controlled callback.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.
        controls : SamplingControls
            Typed work and retention controls supplied at the callback boundary. Ignored by this
            controlled callback.

        Returns
        -------
        SamplingResult
            Controlled sample rows, padding rows, proposal count, and batch count. No model
            evaluations occur here.

        Notes
        -----
        The first-coordinate threshold accepts 0.2 and 0.4 but rejects 0.9 within the unit
        square.
        """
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

    No inputs.

    Returns
    -------
    ComponentOptimizationResult
        Run the default component options on two independent interval requirements.

    Notes
    -----
    The requirements x0**2 <= 1 and x1**2 <= 0.25 give exact intervals of length 2 and 1. One
    module-scoped run serves the quality and termination tests.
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
    """The seeded default run keeps component lengths within five percent of 2 and 1.

    Parameters
    ----------
    default_component_run : ComponentOptimizationResult
        Module-scoped seeded component run for two independent squared-coordinate requirements.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The independent squared-coordinate requirements have exact interval lengths two and one.

    Regression: Default component search substantially underfilling the known feasible product.
    """
    assert default_component_run.final_component_measure is not None
    np.testing.assert_allclose(default_component_run.final_component_measure, [2.0, 1.0], rtol=0.05)


def test_component_run_with_default_options_runs_to_its_iteration_limit(
    default_component_run: ComponentOptimizationResult,
) -> None:
    """Updates keep only the coordinate extrema of earlier evidence, so evidence stays bounded.

    Parameters
    ----------
    default_component_run : ComponentOptimizationResult
        Module-scoped seeded component run for two independent squared-coordinate requirements.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Measure estimates then stay within their sample budget for every iteration. Fixed iterations
    do not stop on purity, so the run ends at its limit. Its status is
    ``consolidation-complete`` when the last consolidation batch met the default purity one, and
    ``iteration-limit`` otherwise, as the ``SsoTerminationReason`` priority states.

    Regression: Bounded default evidence causing early stops or incorrect final status priority.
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
    """Corner region whose measure exceeds a work limit once it holds evidence.

    Component SSO measures a region with ``estimate_measure`` when the region has it, so the
    fixture overrides that method as well as the ``measure`` property.
    """

    @property
    def measure(self) -> float | None:
        """Return the pending box measure, or raise a work-limit error for evidence.

        No explicit arguments.

        Returns
        -------
        float | None
            The pending box measure, or raise a work-limit error for evidence.

        Notes
        -----
        Before evidence, a supplied sampling box can be measured. Evidence deliberately triggers
        a typed work-limit failure.
        """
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
        """Estimate a region without evidence, or raise a work-limit error for evidence.

        Parameters
        ----------
        number_samples : int or None
            Positive sample count, or ``None`` for the default count.
        seed : int
            Seed of the local generator.
        confidence_level : float
            Coverage of the Wilson intervals.
        refresh : bool
            Whether to recompute a stored estimate.
        evaluation_batch_size : int or None
            Positive cap on the rows per batch, or ``None`` for one batch.

        Returns
        -------
        MeasureEstimate
            The estimate of the parent class for a region without evidence.

        Raises
        ------
        GeometryUnavailableError
            Status ``work-limit`` once the region holds evidence.
        """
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
    """Every region with evidence reports that its measure exceeds a work limit.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    No trimmed region can then be measured, so the run keeps the initial point regions and
    records the work-limit evidence of every incomplete trim. Consolidation samples these point
    regions, so its rows are the acceptable seed (0, 0). They are witnesses inside the returned
    regions, so ``no-valid-sample`` does not apply (sso-search:SSO-16). The last consolidation
    batch is pure, so the ``SsoTerminationReason`` priority names ``consolidation-complete``
    first. The incomplete trims keep ``work-limit`` second, ahead of the iteration limit
    (sso-search:SSO-07).

    Regression: Unavailable trim measures replacing the seed or hiding work-limit evidence.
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Its normalized refit fails the facet consistency check, so no removal is available. The run
    keeps the zero-growth box hull, of area 3 * 0.5 = 1.5, with all four rows inside.

    Regression: Prevent an inconsistent normalized hull refit from committing partial geometry.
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Zero growth refits the same vertices in unit coordinates, where the check fails. The run
    therefore stops before it evaluates a design: it is ``not-run``, and the unavailable
    geometry that stopped it follows in ``termination_reasons``.

    Regression: Prevent failed growth refits from evaluating rows or replacing the supplied hull.
    """
    domain = Box([-2.0, -1.5], [2.0, 1.5])
    plain = ConvexHullRegion.fit(domain, [[-1.0, 0.0], [0.0, 0.0001], [1.0, 0.0]], [True] * 3)
    region = replace(plain, normalize_variables=True)
    evaluated: list[int] = []

    def model(designs: FloatArray) -> FloatArray:
        """Record each evaluated batch.

        Parameters
        ----------
        designs : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        ndarray of float
            The second design coordinate as a raw response column of shape (n, 1), if evaluation
            is unexpectedly reached.

        Notes
        -----
        Geometry preparation precedes model work, so failure yields no iteration and retains the
        original candidate.
        """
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
    """Hull shortcuts give the same component regions as the full trials and report their count.

    Parameters
    ----------
    seed : int
        Seed of the run, one of the seeds of the ``component_hull_4d`` benchmark.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The run is a reduced ``component_hull_4d`` benchmark: two 2-D hull components of a 4-D
    ellipsoid requirement, with 16 samples and one iteration per phase. It runs once with the
    default ``fast_trial_membership=False`` and once with True. The well-scaled 2-D hulls let the
    shortcuts decide many trials without changing a membership, so the regions are identical.
    Only the run with the option reports shortcut trials.

    Regression: The fast trial option changes the regions of a well-scaled run, or its trims
    do not report that they used shortcuts.
    """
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
    """Component SSO records rejected rank-deficient hull trials and keeps its searches complete.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The run has two 2-D hull components, 16 samples, and one iteration per phase. The design
    must lie in an ellipsoid and below the plane ``x0 + x2 = 0.2``. The plane is a physical
    feasibility requirement, so leanness removes the rows above it. With seed 5, some trimming
    and leanness proposals keep fewer than three inside rows of a hull, so their trial regions
    have zero measure. Trimming and leanness reject them and count them in the iteration
    records, and every search reports complete.

    Regression: The rejected trials were recorded as ``arithmetic-unavailable``, so this seeded
    run ended ``geometry-unavailable``. A count that is not carried into the iteration records
    also fails the test.
    """
    scales = np.array([0.9, 0.8, 0.7, 0.6])

    def ellipsoid_below_plane(designs: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the ellipsoid performance measure and the plane feasibility measure.

        Parameters
        ----------
        designs : FloatArray, shape (n_samples, 4)
            Full design rows.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Column of ``sum((x / scales)**2)``, good at or below 1, and column of
            ``x0 + x2 - 0.2``, physically feasible at or below 0.
        """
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
    """A leanness speed option keeps the evaluated-row membership of the default leanness.

    Parameters
    ----------
    option : str
        Boolean option of ``ComponentSsoOptions`` that the second run turns on.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two planar components search a 4-D ellipsoid below the plane ``x0 + x2 = 0.2``, which is
    a physical feasibility requirement. Leanness therefore removes the physically infeasible
    rows. With ``defer_leanness_updates``, a planar region applies its leanness cuts once per
    pass. With ``fast_leanness_diagnostics``, the retained leanness cuts are measured on trial
    copies. In both cases the masks decide the same cuts, so each evaluated row has the same
    membership in the returned regions. All runs retain the cut history. The run has one
    iteration: a later iteration can differ, because the stored regions can differ. A run
    without leanness keeps more rows, which shows that leanness cut.

    Regression: A leanness speed option that changes which evaluated rows a region keeps.
    """
    scales = np.array([0.9, 0.8, 0.7, 0.6])

    def ellipsoid_below_plane(designs: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the ellipsoid performance measure and the plane feasibility measure.

        Parameters
        ----------
        designs : FloatArray, shape (n_samples, 4)
            Full design rows.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Column of ``sum((x / scales)**2)``, good at or below 1, and column of
            ``x0 + x2 - 0.2``, physically feasible at or below 0.
        """
        performance = np.sum((designs / scales) ** 2, axis=1, keepdims=True)
        feasibility = designs[:, [0]] + designs[:, [2]] - 0.2
        return performance, feasibility

    layout = ComponentLayout((np.array([0, 1]), np.array([2, 3])), 4)

    def kept_rows(apply_leanness: LeannessPolicy, enabled: bool) -> BoolArray:
        """Run a seeded search and classify its evaluated rows with the returned regions.

        Parameters
        ----------
        apply_leanness : LeannessPolicy
            Leanness policy of the run.
        enabled : bool
            Value of the tested option.

        Returns
        -------
        BoolArray
            Membership of every evaluated row in the returned product.
        """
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

    default = kept_rows(LeannessPolicy.ALWAYS, enabled=False)
    faster = kept_rows(LeannessPolicy.ALWAYS, enabled=True)
    without_leanness = kept_rows(LeannessPolicy.NEVER, enabled=False)
    np.testing.assert_array_equal(faster, default)
    assert np.count_nonzero(without_leanness) > np.count_nonzero(default)


def test_previous_evaluations_are_reused_without_reevaluation() -> None:
    """Combine prior labels for trimming while evaluating only new rows.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Trimming can combine retained evidence with new rows while evaluation counts include only
    newly evaluated designs.

    Regression: Prevent reused samples from consuming model rows again or losing their prior labels.
    """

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
    """Consolidation trims with at most the capped number of reused rows.

    Parameters
    ----------
    maximum : int or None
        ``maximum_reused_samples`` of the run; ``None`` sets no cap.
    reused : list[int]
        Expected reused rows of each iteration record.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each iteration evaluates two rows, and no consolidation batch is pure, so every
    consolidation batch trims. The reused rows accumulate: 2, 4, then 6 rows. A cap of three
    keeps the newest three reused rows before each batch is appended. Every iteration still
    evaluates only its own two rows.

    Regression: A reuse cap that the trimming rows ignore, or that changes the evaluated rows.
    """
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
    assert [item.number_reused_samples for item in result.iterations] == reused
    assert [points.shape[0] for points, _ in trimmer.calls] == [2 + count for count in reused]
    assert [item.number_evaluated_samples for item in result.iterations] == [2, 2, 2, 2]


def test_padding_is_bounded_supplemented_and_passed_to_trimming() -> None:
    """Supplement retained padding within the requested hard maximum.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two supplied rows plus one supplement meet the three-row cap without becoming viable
    anchors.

    Regression: Honor padding bounds, exclusion labels, and postprocessed proposal counts.
    """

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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The seed [0.25, 0.75]**2 grows to [0.15, 0.85]**2, so the product measure increases from
    0.25 to 0.49 and the accepted batch adapts the rate. Half of the rows are acceptable.

    Regression: Prevent component exploration from ignoring a configured growth adaptation callback.
    """

    adaptation_calls: list[float] = []

    def halve_growth(
        purity: float,
        target: float,
        dimension: int,
        acceptable_fraction: float,
    ) -> float:
        """Return a repeatable growth factor and record the purity.

        Parameters
        ----------
        purity : float
            Observed acceptable fraction between zero and one.
        target : float
            Requested acceptable fraction between zero and one, positive in these cases. Ignored
            by this controlled callback.
        dimension : int
            Positive integer number of design coordinates. Ignored by this controlled callback.
        acceptable_fraction : float
            Estimated acceptable fraction of added volume; this controlled adaptation callback
            ignores it. Ignored by this controlled callback.

        Returns
        -------
        float
            Constant multiplier 0.5, which halves the next exploration growth rate.

        Notes
        -----
        The returned factor 0.5 multiplies growth 0.1 to obtain the next rate 0.05.
        """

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
    """Return the rows at 0.2 and 0.8 of each current component interval.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate component regions in layout order.
    layout : ComponentLayout
        Component-to-global coordinate mapping and complete design dimension.
    count : int
        Requested sample count, a nonnegative integer.
    rng : np.random.Generator
        Local NumPy random generator supplied by the caller. Ignored by this controlled
        callback.
    controls : SamplingControls
        Typed work and retention controls supplied at the callback boundary. Ignored by this
        controlled callback.

    Returns
    -------
    SamplingResult
        Controlled sample rows, padding rows, proposal count, and batch count. No model
        evaluations occur here.

    Notes
    -----
    Each local interval contributes its 0.2 and 0.8 fractional coordinates. The helper is used
    with two one-dimensional components only.
    """
    del rng, controls
    rows = np.column_stack(
        [region.sampling_box.interpolate(np.array([[0.2], [0.8]]))[:, 0] for region in regions]
    )
    return SamplingResult(np.resize(rows, (count, layout.dimension)), np.empty((0, 2)), count, 1)


def _left_half_acceptable(samples: FloatArray) -> DesignEvaluation:
    """Accept designs whose first coordinate is at most 0.5.

    Parameters
    ----------
    samples : ndarray of float
        Finite real design matrix with one row per sample and one column per coordinate.

    Returns
    -------
    DesignEvaluation
        Evaluation with one performance column x0 - 0.5 and one physical column filled with -1.

    Notes
    -----
    The margin x0 - 0.5 is nonpositive on the accepted left half. Physical deficit -1 keeps
    every row useful.
    """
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
    """Exploration stops when the region moves less than its tolerance and purity is met.

    Parameters
    ----------
    tolerance : float
        Nonnegative geometry-change threshold for exploration convergence.
    geometry_work : GeometryWorkPolicy
        Limits on the geometric calculations used to certify convergence.
    iterations : int
        Expected number of completed optimization iterations.
    reason : SsoTerminationReason
        Expected operation stop reason in the selected case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each trim moves the first component boundary, so a near-zero tolerance never converges. A
    one-cell, one-combination geometry work cap leaves the change unavailable, so it cannot
    certify convergence. Both of those runs use all three iterations. The numeric seed defines no
    earlier regions, so a large tolerance converges in the second batch, not the first.

    Regression: Purity alone, unavailable geometry change, or an unevaluated numeric seed
    certifying exploration convergence.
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

    Parameters
    ----------
    target : float
        Requested acceptable fraction between zero and one, positive in these cases.
    iterations : int
        Expected number of completed optimization iterations.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A target of 0.5 stops after the first iteration. A target of 0.75 needs the second.

    Regression: Nonfixed consolidation stopping before the configured purity target is reached.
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
    """Include shape points in construction without protecting them in final leanness.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Shape points may guide intermediate trimming; final leanness protects useful evaluated rows
    only.

    Regression: Prevent construction shape points from protecting final unsupported geometry.
    """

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
        """Return one repeatable shape-defining design without sampling work.

        Parameters
        ----------
        regions : Sequence[CandidateRegion]
            Candidate component regions in layout order. Ignored by this controlled callback.
        layout : ComponentLayout
            Component-to-global coordinate mapping and complete design dimension. Ignored by
            this controlled callback.
        sampling_box : Box
            Global proposal box supplied to the shape sampler. Ignored by this controlled
            callback.
        shape_type : ShapeType
            Configured shape policy for construction samples. Ignored by this controlled
            callback.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.
        controls : ShapeSamplingControls
            Typed work and retention controls supplied at the callback boundary. Ignored by this
            controlled callback.

        Returns
        -------
        SamplingResult
            Controlled sample rows, padding rows, proposal count, and batch count. No model
            evaluations occur here.

        Notes
        -----
        Shape points may guide intermediate trimming; final leanness protects useful evaluated
        rows only.
        """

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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The rollback reduces the next rate by the default factor 0.2, from 0.1 to 0.02. No batch is
    accepted, so the returned regions keep no evaluated witness, and the run reports
    ``no-valid-sample``.

    Regression: Low-purity growth replacing factory seed geometry or retaining rejected evidence.
    """

    class EnvelopeRegion(PlanarRegion):
        """Initialize a starting region with explicit bounds for the rollback test."""

        def initialize_from_box(self, initial_box: Box) -> PlanarRegion:
            """Use a fixed feasible seed envelope around the input point.

            Parameters
            ----------
            initial_box : Box
                Validated seed box in the component's local coordinate order. Ignored by this
                controlled callback.

            Returns
            -------
            PlanarRegion
                Use a fixed feasible seed envelope around the input point.

            Notes
            -----
            Rollback restores the seed and reduces the growth rate by the configured rollback
            factor.
            """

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
        """Return one acceptable design and nine rejected designs.

        Parameters
        ----------
        regions : Sequence[CandidateRegion]
            Candidate component regions in layout order. Ignored by this controlled callback.
        layout : ComponentLayout
            Component-to-global coordinate mapping and complete design dimension. Ignored by
            this controlled callback.
        number_samples : int
            Requested sample count, a nonnegative integer. Ignored by this controlled callback.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.
        controls : SamplingControls
            Typed work and retention controls supplied at the callback boundary. Ignored by this
            controlled callback.

        Returns
        -------
        SamplingResult
            Controlled sample rows, padding rows, proposal count, and batch count. No model
            evaluations occur here.

        Notes
        -----
        Rollback restores the seed and reduces the growth rate by the configured rollback
        factor.
        """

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

    Parameters
    ----------
    leanness : LeannessPolicy
        Per-iteration or end-only leanness policy selected by the case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both rows have good performance, so the sample meets the purity 0.5 and the run reports
    ``consolidation-complete``.

    Regression: A purity shortcut discarding the latest evidence needed for final leanness.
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


@pytest.mark.parametrize("evaluation_cap", [None, 3])
@pytest.mark.parametrize("fixed_iterations", [False, True])
def test_optimizer_retains_region_and_reports_unavailable_boundary_work(
    evaluation_cap: int | None, fixed_iterations: bool
) -> None:
    """An exploration work cap preserves useful designs and returns explicit incomplete evidence.

    Parameters
    ----------
    evaluation_cap : int | None
        Optional design-row cap reached by the single three-row batch.
    fixed_iterations : bool
        True requests the comparison only as a diagnostic. False also tests convergence.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An unavailable boundary change cannot satisfy a convergence test, while accepted region
    geometry remains usable. An unavailable convergence comparison remains a secondary reason
    after an evaluation limit. Diagnostic-only comparisons cannot change the stopping reason.

    Regression: Keep useful regions and report unavailable change without certifying convergence.
    """
    points = np.array([[0.25, 0.25], [0.25, 0.75], [0.75, 0.5]])

    def evaluator(samples: FloatArray) -> DesignEvaluation:
        """Retain the two rows left of x=.5 and reject the third row.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with one performance column x0 - 0.5 and one physical column filled with
            -1.

        Notes
        -----
        An unavailable boundary change cannot satisfy a convergence test, while accepted region
        geometry remains usable.
        """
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
    """A useful artificial .7 shape row cannot protect final leanness geometry.

    Parameters
    ----------
    policy : LeannessPolicy
        Per-iteration or end-only leanness policy selected by the case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Final leanness uses evaluated usefulness evidence; construction anchors do not establish
    useful physical designs.

    Regression: Prevent artificial useful shape rows from protecting the final returned region.
    """
    points = np.array([[0.2], [0.8]])
    observed_anchors: list[np.ndarray] = []

    def evaluator(values: FloatArray) -> DesignEvaluation:
        """Only .2 is useful among the actual evaluated rows.

        Parameters
        ----------
        values : ndarray of float
            Controlled numeric values supplied by the selected case.

        Returns
        -------
        DesignEvaluation
            Evaluation whose performance matrix is -1 and physical deficit matrix is values -
            0.5, both with the input shape (n, d).

        Notes
        -----
        Final leanness uses evaluated usefulness evidence; construction anchors do not establish
        useful physical designs.
        """
        return DesignEvaluation(-np.ones_like(values), values - 0.5)

    def trimmer(
        samples: FloatArray,
        viable: BoolArray,
        order: IntArray,
        regions: tuple[CandidateRegion, ...],
        layout: ComponentLayout,
        **options: object,
    ) -> ComponentTrimResult:
        """Observe the artificial row as a viable construction anchor.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.
        viable : ndarray of bool
            Boolean mask of evaluated rows that the selected requirement space protects.
        order : ndarray of int
            Zero-based removal indices, as a vector or a matrix with one removal order per
            column. Ignored by this controlled callback.
        regions : tuple[CandidateRegion, ...]
            Candidate component regions in layout order.
        layout : ComponentLayout
            Component-to-global coordinate mapping and complete design dimension. Ignored by
            this controlled callback.
        **options : object
            Scoped keyword options forwarded by the calling workflow. Ignored by this controlled
            callback.

        Returns
        -------
        ComponentTrimResult
            Component regions, their measures, and selected cut descriptions, with only the work
            facts explicitly supplied by this callback.

        Notes
        -----
        Final leanness uses evaluated usefulness evidence; construction anchors do not establish
        useful physical designs.
        """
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
    """Preserving the outer domain does not authorize expanded trim geometry.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A trimming result must be a subset of the current candidate, not merely of the declared
    design space.

    Regression: Reject custom trims that expand active geometry while keeping the same outer domain.
    """

    def evaluator(points: FloatArray) -> DesignEvaluation:
        """Make the upper row unacceptable so consolidation invokes trimming.

        Parameters
        ----------
        points : ndarray of float
            Controlled design rows in global coordinate order.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance matrix points - 0.5 and physical matrix -1, both with
            the input shape (n, d).

        Notes
        -----
        A trimming result must be a subset of the current candidate, not merely of the declared
        design space.
        """
        return DesignEvaluation(points - 0.5, -np.ones_like(points))

    def trimmer(
        samples: FloatArray,
        viable: BoolArray,
        order: IntArray,
        regions: tuple[CandidateRegion, ...],
        layout: ComponentLayout,
        **options: object,
    ) -> ComponentTrimResult:
        """Return an invalid expansion with the original declared outer domain.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.
            Ignored by this controlled callback.
        viable : ndarray of bool
            Boolean mask of evaluated rows that the selected requirement space protects. Ignored
            by this controlled callback.
        order : ndarray of int
            Zero-based removal indices, as a vector or a matrix with one removal order per
            column. Ignored by this controlled callback.
        regions : tuple[CandidateRegion, ...]
            Candidate component regions in layout order. Ignored by this controlled callback.
        layout : ComponentLayout
            Component-to-global coordinate mapping and complete design dimension. Ignored by
            this controlled callback.
        **options : object
            Scoped keyword options forwarded by the calling workflow. Ignored by this controlled
            callback.

        Returns
        -------
        ComponentTrimResult
            Component regions, their measures, and selected cut descriptions, with only the work
            facts explicitly supplied by this callback.

        Notes
        -----
        A trimming result must be a subset of the current candidate, not merely of the declared
        design space.
        """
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
    """An all-rejected consolidation sample logs a warning and keeps the candidate region.

    Parameters
    ----------
    caplog : pytest.LogCaptureFixture
        Pytest log-capture fixture; its context restores the selected logger level after the
        call.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The workflow warns, retains the existing region, and stops after the unsuitable batch.

    Regression: All-rejected consolidation trimming away the candidate without viable anchors.
    """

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
    """Count one primary local proposal and five supplemental full-design rows.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The reported total includes one primary proposal and five generated padding proposals.

    Regression: Prevent successful purity shortcuts from omitting supplemental sampler work.
    """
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

    Parameters
    ----------
    mode : str
        Sampler binding form: functools.partial or configured batch options.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The first consolidation iteration accepts its one proposal and completes. In the second,
    every proposal lies outside the triangular region, so the sampler stops after the cap of
    three proposals. The run keeps the completed record, and its sampler total also charges the
    three attempted proposals of the stopped iteration. The last evaluated consolidation batch
    was pure, so the ``SsoTerminationReason`` priority names ``consolidation-complete`` first.
    The sampler work limit that stopped the run follows.

    Regression: Sampler exhaustion escaping the optimizer or erasing completed and attempted work.
    """
    generated = []

    def inside_then_rejected(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Propose an inside row on the first call and rows beyond the cut afterwards.

        Parameters
        ----------
        box : Box
            Box that defines the coordinate bounds of the requested samples.
        count : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.

        Returns
        -------
        ndarray of float
            Matrix of shape (count, box.dimension) at fractional position 0.1 on the first call
            and 0.9 on subsequent calls.

        Notes
        -----
        The failed second iteration contributes proposals but no model rows or completed
        iteration record.
        """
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
    assert result.termination_reasons == (
        SsoTerminationReason.CONSOLIDATION_COMPLETE,
        SsoTerminationReason.WORK_LIMIT,
    )
    assert len(result.iterations) == 1
    assert result.iterations[0].sampler_proposals == 1
    assert sum(len(rows) for rows in generated) == 4
    assert result.sampler_proposals == 4


def _wrapped_individual_sampler(wrapping: str) -> ComponentSamplingStrategy:
    """Return the built-in individual sampler, plain or wrapped in a selected way.

    Parameters
    ----------
    wrapping : str
        Sampler binding form: plain, partial, or lambda.

    Returns
    -------
    callable
        The built-in individual sampler, plain or wrapped in a selected way.

    Notes
    -----
    All forms forward the same controls record; only the partial form fixes the already-default
    maximum batch count of 1000.
    """
    if wrapping == "plain":
        return sample_individual_feasible
    if wrapping == "partial":
        return partial(sample_individual_feasible, maximum_batches=1000)
    return lambda regions, layout, count, rng, *, controls: sample_individual_feasible(
        regions, layout, count, rng, controls=controls
    )


def _inside_centered_circle(samples: FloatArray) -> DesignEvaluation:
    """Accept designs inside the circle of radius 0.5 around (0.5, 0.5).

    Parameters
    ----------
    samples : ndarray of float
        Finite real design matrix with one row per sample and one column per coordinate.

    Returns
    -------
    DesignEvaluation
        Evaluation with one performance column sum((samples - 0.5)**2) - 0.25 and physical shape
        (n, 0).

    Notes
    -----
    Squared distance minus 0.25 is nonpositive inside the radius-0.5 disk. No physical
    requirements are imposed.
    """
    radius = np.sum((samples - 0.5) ** 2, axis=1, keepdims=True)
    return DesignEvaluation(radius - 0.25, np.empty((len(samples), 0)))


def test_sampler_wrapping_does_not_change_a_capped_run() -> None:
    """Plain, partial, and lambda forms of one sampler receive the same controls.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Plain, partial, and lambda callbacks must receive the same operation controls and seeded
    inputs.

    Regression: Prevent wrapper identity from changing sampler controls or capped-run results.
    """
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

    Parameters
    ----------
    wrapping : str
        Sampler binding form: plain, partial, or lambda.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The run evaluates no batch, so it is ``not-run``, with the work limit second.

    Regression: Impossible sampler budgets advancing the generator or evaluating model rows.
    """
    evaluated = []

    def model(samples: FloatArray) -> DesignEvaluation:
        """Record model work, which the cap must prevent.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with one satisfied performance column (-1) per design row and no physical
            requirement columns, if an unexpected call occurs.

        Notes
        -----
        Two rows of two components need at least four local proposals, exceeding the
        three-proposal allowance.
        """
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
    """The sampler sees the proposal cap and the padding cap, or zero padding when disabled.

    Parameters
    ----------
    use_padding : bool
        Whether the workflow enables supplemental padding.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The controls record carries the operation proposal cap and resolves disabled padding to
    zero.

    Regression: Custom samplers missing proposal limits or receiving padding when disabled.
    """
    received: list[SamplingControls] = []

    def sampler(
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Record the controls and return controlled feasible rows.

        Parameters
        ----------
        regions : Sequence[CandidateRegion]
            Candidate component regions in layout order. Ignored by this controlled callback.
        layout : ComponentLayout
            Component-to-global coordinate mapping and complete design dimension.
        count : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.
        controls : SamplingControls
            Typed work and retention controls supplied at the callback boundary.

        Returns
        -------
        SamplingResult
            Controlled sample rows, padding rows, proposal count, and batch count. No model
            evaluations occur here.

        Notes
        -----
        The controls record carries the operation proposal cap and resolves disabled padding to
        zero.
        """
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

    Parameters
    ----------
    stage : str
        Operation stage where the controlled failure is injected.
    statuses : tuple[str, ...]
        Distinct controlled geometry-unavailability status values supplied by the case.
    reason : SsoTerminationReason
        Expected operation stop reason in the selected case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    No trim can complete, so the run uses every scheduled iteration: 3 + 2, or 1 for the
    final-leanness stage. It then reports the incomplete trims instead of the iteration limit.
    In the final-leanness stage, both rows have good performance, so the consolidation batch is
    pure. The ``SsoTerminationReason`` priority names ``consolidation-complete`` first, then the
    unavailable leanness, then the reached two-row evaluation cap. The final leanness reports
    its unavailable geometry in ``final_leanness``, not in the iteration record, and the run
    evidence holds it.

    Regression: Unavailable trim geometry being called converged or losing distinct failure causes.
    """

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
            """Report arithmetic unavailability through the region's public exception.

            Parameters
            ----------
            samples : array-like
                Finite real design matrix with one row per sample and one column per coordinate.
                Ignored by this controlled callback.
            remove_index : int
                Zero-based index of the sample row that the proposal should remove. Ignored by
                this controlled callback.
            is_keep : array-like
                Boolean mask of sample rows that the proposed trim should protect. Ignored by
                this controlled callback.

            Returns
            -------
            Never
                No normal return; this controlled failure always raises the exception described
                below.

            Raises
            ------
            GeometryUnavailableError
                Raised when its selected controlled failure path is reached.
            TrimmingGeometryUnavailableError
                Raised when its selected controlled failure path is reached.

            Notes
            -----
            Arithmetic and tolerance failures outrank generic limits; retained useful geometry
            and completion facts remain separate.
            """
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
        """Supply two in-box rows with manually controlled requirement classes.

        Parameters
        ----------
        regions : Sequence[CandidateRegion]
            Candidate component regions in layout order. Ignored by this controlled callback.
        layout : ComponentLayout
            Component-to-global coordinate mapping and complete design dimension.
        count : int
            Requested sample count, a nonnegative integer. Ignored by this controlled callback.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.
        controls : SamplingControls
            Typed work and retention controls supplied at the callback boundary. Ignored by this
            controlled callback.

        Returns
        -------
        SamplingResult
            Controlled sample rows, padding rows, proposal count, and batch count. No model
            evaluations occur here.

        Notes
        -----
        Arithmetic and tolerance failures outrank generic limits; retained useful geometry and
        completion facts remain separate.
        """
        del regions, count, rng, controls
        rows = domain.interpolate(np.array([[0.2] * layout.dimension, [0.8] * layout.dimension]))
        return SamplingResult(rows, np.empty((0, layout.dimension)), 2, 1)

    observed = []

    def model(samples: FloatArray) -> DesignEvaluation:
        """Make the second row physically unusable and optionally performance-bad.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Two-row evaluation with physical column [-1, 1]. Performance is [-1, -1] at final
            leanness and [-1, 1] at the other stages.

        Notes
        -----
        Arithmetic and tolerance failures outrank generic limits; retained useful geometry and
        completion facts remain separate.
        """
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
        """Retain certified unchanged geometry so only leanness attempts removal.

        Parameters
        ----------
        samples : array-like
            Finite real design matrix with one row per sample and one column per coordinate.
            Ignored by this controlled callback.
        is_viable : array-like
            Boolean mask of jointly acceptable and useful rows supplied to trimming. Ignored by
            this controlled callback.
        order : array-like
            Zero-based removal indices, as a vector or a matrix with one removal order per
            column. Ignored by this controlled callback.
        regions : Sequence[PlanarRegion]
            Candidate component regions in layout order.
        layout : ComponentLayout
            Component-to-global coordinate mapping and complete design dimension. Ignored by
            this controlled callback.
        **kwargs : object
            Additional keyword options forwarded by the workflow. Ignored by this controlled
            callback.

        Returns
        -------
        ComponentTrimResult
            Component regions, their measures, and selected cut descriptions, with only the work
            facts explicitly supplied by this callback.

        Notes
        -----
        Arithmetic and tolerance failures outrank generic limits; retained useful geometry and
        completion facts remain separate.
        """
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
    """An unavailable trim proposal leaves the only funded trim incomplete.

    Parameters
    ----------
    exploration_iterations : int
        Requested exploration limit: one or two iterations.
    evaluation_cap : int | None
        Positive total model-row cap, or None when no row cap is requested.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    One two-row batch uses a two-row evaluation cap. The cap therefore ends the run at the end
    of a one-iteration schedule, or before a second iteration. The unavailable trim takes
    precedence over the iteration or evaluation limit.

    Regression: Prevent a reached row or iteration limit from hiding an unavailable trim.
    """

    @dataclass(frozen=True, slots=True, eq=False)
    class UnavailableRegion(PlanarRegion):
        """Inject a region that cannot represent a requested trimming proposal."""

        def propose_trimming(
            self,
            samples: ArrayLike,
            remove_index: int,
            is_keep: ArrayLike,
        ) -> Never:
            """Report arithmetic unavailability through the region's public exception.

            Parameters
            ----------
            samples : array-like
                Finite real design matrix with one row per sample and one column per coordinate.
                Ignored by this controlled callback.
            remove_index : int
                Zero-based index of the sample row that the proposal should remove. Ignored by
                this controlled callback.
            is_keep : array-like
                Boolean mask of sample rows that the proposed trim should protect. Ignored by
                this controlled callback.

            Returns
            -------
            Never
                No normal return; this controlled failure always raises the exception described
                below.

            Raises
            ------
            GeometryUnavailableError
                Always raised when this deliberately failing callback is invoked.

            Notes
            -----
            Specific geometry failure takes precedence even when the same batch exhausts the
            evaluation allowance.
            """
            del samples, remove_index, is_keep
            raise GeometryUnavailableError(
                "controlled proposal arithmetic", status="arithmetic-unavailable"
            )

    def deficit(samples: FloatArray) -> DesignEvaluation:
        """Accept designs below 0.5.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance matrix samples - 0.5 and physical shape (n, 0).

        Notes
        -----
        Specific geometry failure takes precedence even when the same batch exhausts the
        evaluation allowance.
        """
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

    Parameters
    ----------
    case : str
        Accepted-iteration path: trimming, growth rollback, or satisfied consolidation purity.
    caplog : pytest.LogCaptureFixture
        Pytest log-capture fixture; its context restores the selected logger level after the
        call.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The unit interval has measure one. A controlled cut retains [0, 0.4], with measure 0.4.
    Adaptive exploration rolls back low-purity samples. Satisfied consolidation purity skips
    trimming. Both cases retain the prior interval instead.

    Regression: Progress logs reporting proposed geometry after rollback or skipped trimming.
    """
    domain = Box([0.0], [1.0])

    def sampler(
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return one retained point and one rejected point inside the input interval.

        Parameters
        ----------
        regions : Sequence[CandidateRegion]
            Candidate component regions in layout order. Ignored by this controlled callback.
        layout : ComponentLayout
            Component-to-global coordinate mapping and complete design dimension. Ignored by
            this controlled callback.
        count : int
            Requested sample count, a nonnegative integer. Ignored by this controlled callback.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.
        controls : SamplingControls
            Typed work and retention controls supplied at the callback boundary. Ignored by this
            controlled callback.

        Returns
        -------
        SamplingResult
            Controlled sample rows, padding rows, proposal count, and batch count. No model
            evaluations occur here.

        Notes
        -----
        Accepted trim reports 0.4; rollback and satisfied-purity shortcuts retain the prior
        measure one.
        """
        del regions, layout, count, rng, controls
        return SamplingResult(np.array([[0.2], [0.8]]), np.empty((0, 1)), 2, 1)

    def evaluate(points: FloatArray) -> DesignEvaluation:
        """Return mixed labels for trimming/rollback, or satisfied labels for the no-trim case.

        Parameters
        ----------
        points : ndarray of float
            Controlled design rows in global coordinate order.

        Returns
        -------
        DesignEvaluation
            Evaluation with no physical columns. Performance is column -1 for satisfied-purity
            and points - 0.5 for trimming or rollback.

        Notes
        -----
        Accepted trim reports 0.4; rollback and satisfied-purity shortcuts retain the prior
        measure one.
        """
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
        """Return a substantial controlled interval reduction with matching geometric measure.

        Parameters
        ----------
        samples : array-like
            Finite real design matrix with one row per sample and one column per coordinate.
            Ignored by this controlled callback.
        viable : array-like
            Boolean mask of evaluated rows that the selected requirement space protects. Ignored
            by this controlled callback.
        order : array-like
            Zero-based removal indices, as a vector or a matrix with one removal order per
            column. Ignored by this controlled callback.
        regions : Sequence[CandidateRegion]
            Candidate component regions in layout order. Ignored by this controlled callback.
        layout : ComponentLayout
            Component-to-global coordinate mapping and complete design dimension. Ignored by
            this controlled callback.
        **options : object
            Scoped keyword options forwarded by the calling workflow. Ignored by this controlled
            callback.

        Returns
        -------
        ComponentTrimResult
            Component regions, their measures, and selected cut descriptions, with only the work
            facts explicitly supplied by this callback.

        Notes
        -----
        Accepted trim reports 0.4; rollback and satisfied-purity shortcuts retain the prior
        measure one.
        """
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
    expected = 0.4 if case == "trim" else 1.0
    record = result.iterations[0]
    assert record.measure_after_trim == pytest.approx(expected, abs=1e-12)
    assert result.candidate_regions[0].measure == pytest.approx(expected, abs=1e-12)
    # Progress uses six significant digits; allow its documented display precision.
    np.testing.assert_allclose(measures, record.measure_after_trim, rtol=1e-6, atol=1e-6)


def test_custom_geometry_change_controls_component_convergence() -> None:
    """A custom metric replaces the comparison, and an invalid value raises an error.

    No inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The metric runs from the second batch, because a numeric seed defines no earlier regions.

    Regression: Prevents component SSO from lacking the convergence metric of box SSO.
    """
    calls: list[tuple[int, int]] = []

    def metric(
        previous: tuple[CandidateRegion, ...], current: tuple[CandidateRegion, ...]
    ) -> float:
        """Record the two region counts and report no change.

        Parameters
        ----------
        previous, current : tuple of CandidateRegion
            Accepted regions before and after one batch.

        Returns
        -------
        float
            Zero, which is below every tolerance.
        """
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
    """A dropped proposal sets the search incomplete, and iteration leanness still runs.

    No inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The custom leanness order counts the passes: one iteration pass and one final pass.

    Regression: Prevents a dropped proposal from skipping leanness. The regions and the evidence
    stay valid, so only a trim that kept its regions skips it.
    """

    @dataclass(frozen=True, slots=True, eq=False)
    class DroppedProposalRegion(PlanarRegion):
        """Planar region whose proposals are always unavailable."""

        def propose_trimming(
            self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
        ) -> tuple[np.ndarray, tuple[PlanarCut, ...]]:
            """Report unavailable proposal geometry.

            Parameters
            ----------
            samples, remove_index, is_keep
                Proposal inputs; unused.

            Returns
            -------
            tuple
                Never returns.

            Raises
            ------
            GeometryUnavailableError
                Always, with the status ``arithmetic-unavailable``.
            """
            raise GeometryUnavailableError("controlled", status="arithmetic-unavailable")

    lean_calls: list[int] = []

    def counted_order(is_exclude: ArrayLike, score: ArrayLike, **keywords: object) -> np.ndarray:
        """Count one leanness pass and return the default order.

        Parameters
        ----------
        is_exclude, score : array-like
            Inputs of :func:`~designoptpy.sso.trimming_order`.
        **keywords : object
            Keywords of :func:`~designoptpy.sso.trimming_order`.

        Returns
        -------
        numpy.ndarray
            Default order.
        """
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
    assert len(lean_calls) == 2
    assert result.iterations[0].trimming_search_complete is False
    assert SsoTerminationReason.EXPLORATION_CONVERGED not in result.termination_reasons
    assert SsoTerminationReason.GEOMETRY_UNAVAILABLE in result.termination_reasons


def _ball(samples: FloatArray) -> DesignEvaluation:
    """Evaluate the ball requirement ``sum(x**2) <= 0.5`` without physical requirements.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_variables)
        Finite designs, one per row.

    Returns
    -------
    DesignEvaluation
        One performance deficit ``sum(x**2) - 0.5`` per row and an empty physical matrix.
    """
    return DesignEvaluation(
        np.sum(samples**2, axis=1, keepdims=True) - 0.5, np.empty((len(samples), 0))
    )


def _ball_run(options: ComponentSsoOptions) -> ComponentOptimizationResult:
    """Run component SSO on the ball in four variables with two two-variable components.

    A one-variable planar region is an interval equal to its sampling box, so every Monte
    Carlo sample lies inside it, and its estimate does not depend on the seed. Two-variable
    components get oblique cuts, so their estimates depend on the seed.

    Parameters
    ----------
    options : ComponentSsoOptions
        Options of the run.

    Returns
    -------
    ComponentOptimizationResult
        Result of four exploration and one consolidation iteration of 40 samples on
        ``[-1, 1]**4``, from the box ``[-0.1, 0.1]**4``, with the layout ``((0, 1), (2, 3))``
        and seed 4.
    """
    return optimize_components(
        _ball,
        Box([-0.1] * 4, [0.1] * 4),
        Box([-1.0] * 4, [1.0] * 4),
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
    """The measure options of a run set the final estimates, with one seed per component.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Every planar component is measured with ``estimate_measure`` and the run options:
    component ``i`` uses the seed ``7 + i``, the confidence level 0.9, and 2000 samples. A
    region without cuts is exactly its envelope, so its estimate draws no sample. The final
    component measures are the values of these estimates.

    Regressions: the run ignores the measure policy; the components share one measure stream,
    so their estimates are correlated.
    """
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
        assert estimate.sample_count == (2000 if cast(PlanarRegion, region).cuts else 0)
        assert result.final_component_measure[component] == estimate.value


def test_default_measure_options_follow_the_component_seed_rule() -> None:
    """Default measures equal the ``measure`` property for component 0 and seed ``i`` after it.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The default options use the default sample count of each region and the seed
    :data:`~designoptpy.sso.regions.MEASURE_ESTIMATION_SEED` for component 0. The ``measure``
    property uses the same count and seed, so component 0 equals it. Component ``i`` uses the
    seed ``MEASURE_ESTIMATION_SEED + i``, so ``estimate_measure`` with that seed reproduces its
    value.

    The seed of component 1 changes its estimate in this fixture, so the shared seed would
    give another value; the test checks that, so it can detect a shared stream.

    Regression: the default policy differs from the documented property and seed rule, or
    the components share one measure stream.
    """
    result = _ball_run(ComponentSsoOptions())
    assert result.final_component_measure is not None
    regions = cast(tuple[PlanarRegion, ...], result.candidate_regions)
    assert result.final_component_measure[0] == regions[0].measure
    for component, region in enumerate(regions):
        expected = region.estimate_measure(seed=MEASURE_ESTIMATION_SEED + component).value
        assert result.final_component_measure[component] == expected
    shared = regions[1].estimate_measure(seed=MEASURE_ESTIMATION_SEED).value
    assert result.final_component_measure[1] != shared


def test_component_measure_batch_size_reaches_the_estimates_and_keeps_the_run() -> None:
    """A bounded measure batch size reaches every component estimate and keeps the results.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    ``MeasureOptions(evaluation_batch_size=300)`` makes every sampled estimate of 2000 rows
    draw six batches of 300 rows and one batch of 200 rows. The batches continue one
    row-major generator stream, so the run must give the same final measures and estimates
    as the run with one batch; only the recorded batch size differs. The options validate
    the batch size with the rule of ``estimate_measure``.

    Regression: ``MeasureOptions`` has no ``evaluation_batch_size``, or the component
    estimator does not pass it to ``estimate_measure``, so a component run cannot bound
    the memory of its measure estimates.
    """
    one_batch = _ball_run(
        ComponentSsoOptions(measure_options=MeasureOptions(number_samples=2000, seed=7))
    )
    batched = _ball_run(
        ComponentSsoOptions(
            measure_options=MeasureOptions(number_samples=2000, seed=7, evaluation_batch_size=300)
        )
    )
    assert batched.final_component_measure is not None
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
    """Box regions compute their measure exactly, so they report no Monte Carlo evidence.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A :class:`~designoptpy.sso.BoundingBoxRegion` has no ``estimate_measure``. Its measure is
    the exact box measure, so its entry in ``final_measure_estimates`` is ``None``.

    Regression: an exact region reports invented estimator evidence.
    """
    result = _ball_run(ComponentSsoOptions(candidate_factories=BoundingBoxRegion))
    assert result.final_measure_estimates == (None, None)
    assert result.final_component_measure is not None


def _physical_disk(samples: FloatArray) -> DesignEvaluation:
    """Evaluate the disk requirement and the physical feasibility requirement ``x2 <= 0.3``.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    DesignEvaluation
        Performance deficit ``x1**2 + x2**2 - 0.5`` and physical feasibility deficit
        ``x2 - 0.3`` of each row.

    Notes
    -----
    Under the default requirement space ``Omega2``, a row above ``x2 = 0.3`` is good but not
    useful, so leanness has rows to remove once the regions grow past that line.
    """
    return DesignEvaluation(np.sum(samples**2, axis=1, keepdims=True) - 0.5, samples[:, 1:2] - 0.3)


def _physical_disk_run(
    options: ComponentSsoOptions,
    *,
    layout: ComponentLayout = _TWO_COMPONENTS,
    rng: int = 0,
) -> ComponentOptimizationResult:
    """Run component SSO on the physical disk fixture.

    Parameters
    ----------
    options : ComponentSsoOptions
        Options of the run.
    layout : ComponentLayout, default=two one-variable components
        Component layout of the two design variables.
    rng : int, default=0
        Seed of the run.

    Returns
    -------
    ComponentOptimizationResult
        Result of a run on ``[-1, 1]**2`` from the box ``[-0.1, 0.1]**2``.
    """
    return optimize_components(
        _physical_disk,
        Box([-0.1, -0.1], [0.1, 0.1]),
        Box([-1.0, -1.0], [1.0, 1.0]),
        layout,
        options=options,
        rng=rng,
    )


def test_end_only_leanness_has_its_own_final_record() -> None:
    """Final leanness reports its work in its own record, not in the last iteration record.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With ``end-only``, no iteration runs leanness, so every iteration record has no leanness
    update counts. The final leanness runs once and reports its counts in ``final_leanness``,
    and the run totals sum them. With ``never``, no leanness runs at all, so the final record
    and the three totals are unavailable.

    Regression: final leanness work hides in the last iteration record.
    """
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
    """The leanness update counts follow the update path that the option selects.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Planar regions have exact proposal masks. With ``defer_leanness_updates=True``, leanness
    collects their cuts and applies them in one combined update per component after the last
    exclusion, so a record that cut a component counts a combined update. A fallback happens at
    most once per leanness call. With ``False``, leanness applies one update per exclusion and
    component, so it counts per-removal updates and no combined update.

    Regression: the update counts do not follow the update path.
    """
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
    """Planar region whose update is unavailable for more than one new cut.

    Leanness then cannot apply a combined update of several cuts, so the deferred path must
    fall back to one update per exclusion, which applies the first safe cut alone.
    """

    def apply_trimming(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike,
        information: Sequence[object],
        *,
        trial: bool = False,
    ) -> PlanarRegion:
        """Apply at most one new cut, or report unavailable geometry.

        Parameters
        ----------
        samples : array-like
            Local rows of the update.
        is_inside : array-like
            Desired membership of each row.
        information : sequence of object
            New cuts of the update.
        trial : bool, default=False
            Whether the update is a trial copy.

        Returns
        -------
        PlanarRegion
            Updated region of the parent class rule.

        Raises
        ------
        GeometryUnavailableError
            Status ``arithmetic-unavailable`` for more than one new cut.
        """
        if len(information) > 1:
            raise GeometryUnavailableError(
                "the test region applies one cut at a time", status="arithmetic-unavailable"
            )
        return PlanarRegion.apply_trimming(self, samples, is_inside, information, trial=trial)


def test_failed_combined_leanness_update_falls_back() -> None:
    """A failed combined leanness update repeats the exclusions with per-removal updates.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Every row is good, so the trimming search applies no cut, and only leanness removes the
    rows above ``x2 = 0.3``. The region refuses an update of more than one new cut, so the
    deferred combined update fails its check. The pass then repeats the exclusions with one
    update per exclusion and component from the same starting regions. That is the path of
    ``defer_leanness_updates=False``, so both runs keep the same rows and measures.

    Regression: a failed combined update raises or keeps the component unchanged.
    """

    def good_below_line(samples: FloatArray) -> DesignEvaluation:
        """Return a good performance deficit and the physical deficit ``x2 - 0.3``.

        Parameters
        ----------
        samples : FloatArray, shape (n_samples, 2)
            Finite designs, one per row.

        Returns
        -------
        DesignEvaluation
            Performance deficit ``-1`` and physical deficit ``x2 - 0.3`` of each row.
        """
        return DesignEvaluation(-np.ones((len(samples), 1)), samples[:, 1:2] - 0.3)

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
    """Leanness asks the opt-in hull shortcut and counts each trial that it decides.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With ``fast_trial_membership=True``, a hull region answers some trials of leanness from a
    shortcut that skips the hull fits, and each such trial counts in
    ``leanness_shortcut_trials``. Without the option, the region answers no shortcut, so
    every count is zero and leanness builds the full update of every trial, as before.

    Regressions: leanness ignores the opt-in shortcut, or it counts a shortcut that did not
    answer.
    """
    layout = ComponentLayout((np.array([0, 1]),), 2)

    def shortcut_count(fast: bool) -> int:
        """Run the hull fixture and return its total of leanness shortcut trials.

        Parameters
        ----------
        fast : bool
            ``fast_trial_membership`` of the hull factory.

        Returns
        -------
        int
            Sum over the iteration records and the final leanness record.
        """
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
