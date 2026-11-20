# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test metrics that postprocessing derives from box and component SSO traces.

Postprocessing turns iteration records into cumulative counts, normalized measures, and ratios.
Literal trace records give the expected values by hand calculation.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from designoptpy.core import DesignEvaluation
from designoptpy.core.geometry import Box
from designoptpy.sso import (
    BoxSsoOptions,
    ComponentSsoOptions,
    OptimizationPhase,
    box_measure_minimum_length,
    optimize_box,
    postprocess_box,
    postprocess_components,
)
from designoptpy.sso.models import (
    BoxIterationRecord,
    BoxOptimizationResult,
    ComponentIterationRecord,
    ComponentOptimizationResult,
    IterationTimings,
)


def _records(
    record_type: type[BoxIterationRecord] | type[ComponentIterationRecord],
) -> tuple[BoxIterationRecord | ComponentIterationRecord, ...]:
    """Build three measured iterations with unequal counts and phase lengths.

    Parameters
    ----------
    record_type : type
        Box or component iteration-record class used for identical phase data.

    Returns
    -------
    tuple
        Three iteration records: two exploration records and one consolidation record with
        explicit counts, measures, and timings.
    """
    return tuple(
        record_type(
            phase=phase,
            growth_rate=rate,
            number_evaluated_samples=count,
            number_good_designs=good,
            number_physically_feasible_designs=physical,
            number_acceptable_and_useful_designs=joint,
            number_acceptable_designs=good,
            number_useful_designs=physical,
            measure_before_trim=before,
            measure_after_trim=after,
            purity=purity,
            timings=IterationTimings(grow=grow, total=total),
        )
        for phase, rate, count, good, physical, joint, before, after, purity, grow, total in (
            (OptimizationPhase.EXPLORATION, 0.1, 4, 2, 4, 2, 1.5, 0.5, 0.5, 0.1, 1.0),
            (OptimizationPhase.EXPLORATION, 0.2, 6, 3, 5, 2, 3.0, 1.0, 0.5, 0.2, 2.0),
            (OptimizationPhase.CONSOLIDATION, 0.0, 8, 6, 6, 5, 6.0, 2.0, 0.75, 0.3, 3.0),
        )
    )


def _box_trace(*, custom_measure: bool = False) -> BoxOptimizationResult:
    """Build a trace in a 2-by-3 domain, including retained interval sizes.

    Parameters
    ----------
    custom_measure : bool, optional, default=False
        Whether the box trace uses minimum side length instead of geometric volume.

    Returns
    -------
    BoxOptimizationResult
        Three-iteration box trace with its domain, options, final box, and saved interval
        sizes.
    """
    records = tuple(
        replace(record, interval_size_before_trim=before, interval_size_after_trim=after)
        for record, before, after in zip(
            _records(BoxIterationRecord),
            ([1.0, 1.5], [1.5, 2.0], [2.0, 3.0]),
            ([0.5, 1.0], [1.0, 1.0], [1.0, 2.0]),
            strict=True,
        )
    )
    return BoxOptimizationResult(
        initial_design=Box([0.0, 0.0], [0.5, 1.0]),
        design_space=Box([0.0, 0.0], [2.0, 3.0]),
        options=BoxSsoOptions(measure=box_measure_minimum_length if custom_measure else None),
        initial_rng_state={},
        iterations=records,
        candidate_box=Box([0.0, 0.0], [1.0, 2.0]),
    )


def _component_trace() -> ComponentOptimizationResult:
    """Build two unequal-volume components with explicit padding diagnostics.

    No call-time inputs.

    No parameters.

    Returns
    -------
    ComponentOptimizationResult
        Three-iteration component trace with local measures and padding diagnostics.
    """
    records = tuple(
        replace(
            record,
            component_measure_before_trim=before,
            component_measure_after_trim=after,
            number_padding_samples_generated=generated,
            number_padding_samples_used=used,
            number_shape_samples_used=shape,
        )
        for record, before, after, generated, used, shape in zip(
            _records(ComponentIterationRecord),
            ([1.0, 1.5], [1.5, 2.0], [2.0, 3.0]),
            ([0.5, 1.0], [1.0, 1.0], [1.0, 2.0]),
            (3, 4, 0),
            (1, 2, 0),
            (2, 0, 1),
            strict=True,
        )
    )
    return ComponentOptimizationResult(
        initial_design=Box([0.0, 0.0], [0.5, 1.0]),
        design_space=Box([0.0, 0.0], [2.0, 3.0]),
        options=ComponentSsoOptions(),
        initial_rng_state={},
        iterations=records,
        candidate_regions=(),
        component_indices=(np.array([0]), np.array([1])),
    )


@pytest.mark.parametrize("component", [False, True])
def test_trace_phase_counts_and_timings(component: bool) -> None:
    """Metrics align cumulative values and reset ordinals at consolidation.

    Parameters
    ----------
    component : bool
        Whether to exercise the component workflow instead of the box workflow.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents phase changes from corrupting ordinals, cumulative counts, and timings.
    """
    metrics = (
        postprocess_components(_component_trace()) if component else postprocess_box(_box_trace())
    )
    assert (
        metrics.index_exploration_start,
        metrics.index_exploration_end,
        metrics.index_consolidation_start,
        metrics.index_consolidation_end,
    ) == (0, 1, 2, 2)
    np.testing.assert_array_equal(metrics.phase_iteration_number, [1, 2, 1])
    np.testing.assert_array_equal(metrics.cumulative_evaluations, [4, 10, 18])
    np.testing.assert_array_equal(metrics.number_good_designs, [2, 3, 6])
    np.testing.assert_array_equal(metrics.number_physically_feasible_designs, [4, 5, 6])
    np.testing.assert_array_equal(metrics.number_acceptable_designs, [2, 3, 6])
    np.testing.assert_array_equal(metrics.number_useful_designs, [4, 5, 6])
    np.testing.assert_array_equal(metrics.number_acceptable_and_useful_designs, [2, 2, 5])
    assert metrics.is_using_requirement_spaces
    np.testing.assert_allclose(metrics.cumulative_time, [1.0, 3.0, 6.0], atol=1e-12)
    np.testing.assert_allclose(metrics.time_elapsed_grow, [0.1, 0.2, 0.3], atol=1e-12)
    np.testing.assert_allclose(metrics.purity, [0.5, 0.5, 0.75], atol=1e-12)


@pytest.mark.parametrize("component", [False, True])
def test_total_measures_use_nonunit_domain_volume(component: bool) -> None:
    """A volume-six domain normalizes trace measures by six.

    Parameters
    ----------
    component : bool
        Whether to exercise the component workflow instead of the box workflow.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents trace normalization from assuming a unit-volume domain.

    The domain side lengths are two and three. Their product six is the divisor for each
    total geometric measure.
    """
    metrics = (
        postprocess_components(_component_trace()) if component else postprocess_box(_box_trace())
    )
    np.testing.assert_allclose(metrics.normalized_measure_before_trim, [0.25, 0.5, 1.0], atol=1e-12)
    np.testing.assert_allclose(metrics.normalized_measure, [1 / 12, 1 / 6, 1 / 3], atol=1e-12)
    np.testing.assert_allclose(
        metrics.ratio_measure_change_before_trim, [np.nan, 2.0, 2.0], atol=1e-12
    )
    np.testing.assert_allclose(
        metrics.ratio_measure_change_after_trim, [np.nan, 2.0, 2.0], atol=1e-12
    )


def test_box_normalization_uses_the_configured_measure() -> None:
    """A minimum-length domain measure of two differs from its volume of six.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents custom box measures from being normalized by geometric volume.

    Minimum side length is min(2, 3) = 2, so it gives a different normalization denominator
    from volume six.
    """
    metrics = postprocess_box(_box_trace(custom_measure=True))
    np.testing.assert_allclose(metrics.normalized_measure_before_trim, [0.75, 1.5, 3.0], atol=1e-12)
    np.testing.assert_allclose(metrics.normalized_measure, [0.25, 0.5, 1.0], atol=1e-12)


def test_box_interval_normalization_and_ratios() -> None:
    """Each interval uses its own domain length and previous iteration.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents interval diagnostics from using the wrong axis width or prior iteration.
    """
    metrics = postprocess_box(_box_trace())
    np.testing.assert_allclose(
        metrics.normalized_interval_size_before_trim,
        [[0.5, 0.5], [0.75, 2 / 3], [1.0, 1.0]],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        metrics.normalized_interval_size_after_trim,
        [[0.25, 1 / 3], [0.5, 1 / 3], [0.5, 2 / 3]],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        metrics.ratio_interval_size_change_after_trim,
        [[np.nan, np.nan], [2.0, 1.0], [1.0, 2.0]],
        atol=1e-12,
    )


def test_component_normalization_and_padding() -> None:
    """Component volumes two and three normalize independently of total volume.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents component metrics from mixing local measures and padding counters.
    """
    metrics = postprocess_components(_component_trace())
    np.testing.assert_allclose(
        metrics.normalized_component_measure_before_trim,
        [[0.5, 0.5], [0.75, 2 / 3], [1.0, 1.0]],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        metrics.normalized_component_measure_after_trim,
        [[0.25, 1 / 3], [0.5, 1 / 3], [0.5, 2 / 3]],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        metrics.ratio_component_measure_change_after_trim,
        [[np.nan, np.nan], [2.0, 1.0], [1.0, 2.0]],
        atol=1e-12,
    )
    np.testing.assert_array_equal(metrics.generated_padding, [3, 4, 0])
    np.testing.assert_array_equal(metrics.used_padding, [1, 2, 0])
    np.testing.assert_array_equal(metrics.shape_samples, [2, 0, 1])
    np.testing.assert_allclose(metrics.padding_ratio, [0.2, 0.25, 0.0], atol=1e-12)


@pytest.mark.parametrize("component", [False, True])
def test_empty_trace_preserves_absent_phases_and_matrix_width(component: bool) -> None:
    """Empty traces retain zero rows, geometry width, and unavailable indices.

    Parameters
    ----------
    component : bool
        Whether to exercise the component workflow instead of the box workflow.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents empty traces from inventing phase indices or losing matrix widths.
    """
    if component:
        metrics = postprocess_components(replace(_component_trace(), iterations=()))
        assert metrics.component_measure_after_trim.shape == (0, 2)
    else:
        metrics = postprocess_box(replace(_box_trace(), iterations=()))
        assert metrics.interval_size_after_trim.shape == (0, 2)
    assert metrics.normalized_measure.size == 0
    assert metrics.index_exploration_start is None
    assert metrics.index_consolidation_end is None
    assert not metrics.is_using_requirement_spaces


@pytest.mark.parametrize("component", [False, True])
def test_zero_measure_preserves_undefined_normalization_and_ratio(component: bool) -> None:
    """Zero domain measures and initial 0/0 remain unavailable as NaN.

    Parameters
    ----------
    component : bool
        Whether to exercise the component workflow instead of the box workflow.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents undefined zero-domain ratios from becoming finite normalization values.

    Division by a zero domain measure and the first 0/0 change ratio are undefined. NaN
    preserves that unavailable result.
    """
    trace = _component_trace() if component else _box_trace()
    record = replace(
        trace.iterations[0],
        phase=OptimizationPhase.CONSOLIDATION,
        measure_before_trim=0.0,
        measure_after_trim=0.0,
    )
    trace = replace(trace, iterations=(record,), design_space=Box([0.0, 0.0], [0.0, 3.0]))
    metrics = postprocess_components(trace) if component else postprocess_box(trace)
    assert np.isnan(metrics.normalized_measure).all()
    assert np.isnan(metrics.normalized_measure_before_trim).all()
    assert np.isnan(metrics.ratio_measure_change_after_trim[0])
    assert metrics.index_exploration_start is None
    assert metrics.index_consolidation_start == 0


def test_optimizer_trace_can_be_postprocessed() -> None:
    """One real run keeps the optimizer-to-metrics integration covered.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents optimizer traces from becoming incompatible with postprocessing.
    """

    def evaluator(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Accept every supplied sample in the test domain.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        tuple
            Negative unit performance-deficit column and an empty physical-deficit matrix,
            aligned with the supplied rows.
        """
        return -np.ones((len(samples), 1)), np.empty((len(samples), 0))

    result = optimize_box(
        evaluator,
        Box([0.4], [0.6]),
        Box([0.0], [1.0]),
        options=BoxSsoOptions(
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=1,
            number_samples=4,
        ),
        rng=7,
    )
    metrics = postprocess_box(result)
    np.testing.assert_array_equal(metrics.cumulative_evaluations, [4, 8])
    assert not metrics.is_using_requirement_spaces


def test_non_finite_domain_measure_keeps_the_completed_run() -> None:
    """A design-space measure above the float64 range makes the normalization unavailable.

    No inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a summary failure from discarding a completed search.
    """
    result = optimize_box(
        lambda x: DesignEvaluation(-np.ones((len(x), 1)), np.empty((len(x), 0))),
        Box([0.4, 0.4], [0.6, 0.6]),
        Box([0.0, 0.0], [1.0, 1.0]),
        options=BoxSsoOptions(
            maximum_exploration_iterations=1, maximum_consolidation_iterations=0, number_samples=2
        ),
        rng=1,
    )
    huge = Box([0.0, 0.0], [1e200, 1e200])
    metrics = postprocess_box(replace(result, design_space=huge))
    assert metrics.normalized_measure is None
    assert metrics.normalized_measure_before_trim is None
    assert metrics.measure_after_trim.size == 1


_RATIO_SERIES: tuple[tuple[list[float], list[float]], ...] = (
    ([2.0, 4.0, 4.0], [np.nan, 2.0, 1.0]),
    ([0.0, 3.0, 6.0], [np.nan, np.nan, 2.0]),
    ([5.0, 0.0, 1.0], [np.nan, 0.0, np.nan]),
    ([1.0, np.inf], [np.nan, np.nan]),
    ([1.0, np.nan, 2.0], [np.nan, np.nan, np.nan]),
)
"""Measure series and their change ratios; NaN marks an undefined ratio."""


@pytest.mark.parametrize(("series", "expected"), _RATIO_SERIES)
def test_change_ratios_are_unavailable_after_a_zero_or_nonfinite_predecessor(
    series: list[float], expected: list[float]
) -> None:
    """A change ratio is NaN after a zero or nonfinite predecessor or for a nonfinite quotient.

    Parameters
    ----------
    series : list of float
        Measures of consecutive iterations.
    expected : list of float
        Expected ratio of each iteration to its predecessor.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The first iteration has no predecessor, so its ratio is NaN. In ``[5, 0, 1]`` the second
    ratio ``0 / 5 = 0`` is a measured value, and the third has the predecessor 0. ``inf / 1``
    and ``nan / 1`` are not finite, and a NaN predecessor gives no reference. The same rule
    applies to every column of the box interval sizes and of the component measures: the
    matrix ``[[1, 0], [2, 0], [2, 1]]`` gives ``[[nan, nan], [2, nan], [1, nan]]``.

    Regression: ``+inf`` reads as a measured hundredfold growth in ratio plots.
    """
    box_trace = _box_trace()
    component_trace = _component_trace()
    matrix = np.array([[1.0, 0.0], [2.0, 0.0], [2.0, 1.0]])
    expected_matrix = [[np.nan, np.nan], [2.0, np.nan], [1.0, np.nan]]
    box_records = tuple(
        replace(record, measure_before_trim=value, interval_size_before_trim=row)
        for record, value, row in zip(box_trace.iterations, series, matrix, strict=False)
    )
    component_records = tuple(
        replace(record, measure_after_trim=value, component_measure_after_trim=row)
        for record, value, row in zip(component_trace.iterations, series, matrix, strict=False)
    )
    box_metrics = postprocess_box(replace(box_trace, iterations=box_records))
    component_metrics = postprocess_components(
        replace(component_trace, iterations=component_records)
    )
    np.testing.assert_array_equal(box_metrics.ratio_measure_change_before_trim, expected)
    np.testing.assert_array_equal(component_metrics.ratio_measure_change_after_trim, expected)
    rows = len(series)
    np.testing.assert_array_equal(
        box_metrics.ratio_interval_size_change_before_trim, expected_matrix[:rows]
    )
    np.testing.assert_array_equal(
        component_metrics.ratio_component_measure_change_after_trim, expected_matrix[:rows]
    )
