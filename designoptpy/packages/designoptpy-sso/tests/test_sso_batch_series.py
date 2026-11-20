# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the figure-free comparison series of batch results.

The series functions return, for each selected case, the measure before trimming, the sample
purity, and the cumulative evaluations that the batch plotters draw, with finite-value masks
and an availability status. Hand-built metric records give the expected values directly.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from designoptpy.sso import (
    BatchCase,
    BatchSeriesStatus,
    BoxRunMetrics,
    ComponentRunMetrics,
    OptimizationPhase,
    batch_box_metric_series,
    batch_component_metric_series,
)


def _full_metrics() -> BoxRunMetrics:
    """Build two iterations with finite measure, purity, and cumulative evaluations.

    No inputs.

    Returns
    -------
    BoxRunMetrics
        Measure ``[1.0, 1.5]``, purity ``[0.5, 0.8]``, and cumulative evaluations ``[4, 9]``.
    """
    return BoxRunMetrics(
        phase=(OptimizationPhase.EXPLORATION, OptimizationPhase.CONSOLIDATION),
        evaluations=np.array([4, 5]),
        cumulative_evaluations=np.array([4, 9]),
        purity=np.array([0.5, 0.8]),
        measure_before_trim=np.array([1.0, 1.5]),
        measure_after_trim=np.array([0.9, 1.4]),
        normalized_measure=np.array([0.45, 0.7]),
        growth_rate=np.array([0.1, 0.05]),
        cumulative_time=np.array([0.1, 0.2]),
    )


def _empty_metrics() -> BoxRunMetrics:
    """Build metrics of a run that retained no iteration.

    No inputs.

    Returns
    -------
    BoxRunMetrics
        Metrics with zero rows in every series.
    """
    empty_float = np.array([], dtype=float)
    empty_int = np.array([], dtype=np.int64)
    return BoxRunMetrics(
        phase=(),
        evaluations=empty_int,
        cumulative_evaluations=empty_int,
        purity=empty_float,
        measure_before_trim=empty_float,
        measure_after_trim=empty_float,
        normalized_measure=empty_float,
        growth_rate=empty_float,
        cumulative_time=empty_float,
    )


def _four_cases() -> tuple[tuple[BatchCase, ...], tuple[BoxRunMetrics, ...]]:
    """Build the cases ``full``, ``gap``, ``empty``, and ``missing`` with their metrics.

    No inputs.

    Returns
    -------
    tuple of (tuple[BatchCase, ...], tuple[BoxRunMetrics, ...])
        ``gap`` has the purity ``[nan, 0.8]``, ``empty`` has zero rows, and ``missing`` has
        the measure ``[nan, nan]``; every other series equals that of ``full``.
    """
    full = _full_metrics()
    cases = tuple(BatchCase(name, "", {}) for name in ("full", "gap", "empty", "missing"))
    metrics = (
        full,
        replace(full, purity=np.array([np.nan, 0.8])),
        _empty_metrics(),
        replace(full, measure_before_trim=np.array([np.nan, np.nan])),
    )
    return cases, metrics


def test_series_mark_missing_rows_and_unretained_histories() -> None:
    """A NaN keeps its position and a false mask, and an empty history is unavailable.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    ``gap`` keeps one row with finite values of all three series, so it is available.
    ``missing`` has rows but no finite measure, so it is processed but unavailable. ``empty``
    retained no row. No value is replaced by zero. The reference vector
    ``G042-box-metric-series.json`` uses the same four cases.

    Regression: Missing evidence read as zero, or an error for an unretained history.
    """
    cases, metrics = _four_cases()
    result = batch_box_metric_series(cases, metrics)
    full, gap, empty, missing = result.series
    assert [series.status for series in result.series] == [
        BatchSeriesStatus.AVAILABLE,
        BatchSeriesStatus.AVAILABLE,
        BatchSeriesStatus.UNAVAILABLE,
        BatchSeriesStatus.PROCESSED_UNAVAILABLE,
    ]
    np.testing.assert_array_equal(full.measure, [1.0, 1.5])
    np.testing.assert_array_equal(full.evaluations, [4.0, 9.0])
    np.testing.assert_array_equal(gap.availability.purity, [False, True])
    assert np.isnan(gap.purity[0])
    assert empty.measure.size == empty.purity.size == empty.evaluations.size == 0
    np.testing.assert_array_equal(missing.availability.measure, [False, False])
    assert np.all(np.isnan(missing.measure))
    assert result.normalization is None
    assert result.box_series is None
    assert all(series.run_status is None for series in result.series)


def test_component_series_use_the_selected_box_measure() -> None:
    """The box measure stage and an explicit box measure select the divisor of every measure.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The component and the box both sample a measure of 20; the box returns a measure of 5
    after final leanness. Dividing by the sampled box measure gives 1, by the returned measure
    4, and by an explicit measure of 10 gives 2. The box series takes the same divisor. The
    reference vector ``G042-component-metric-series-normalization.json`` uses the same runs.

    Regression: A wrong denominator, or a final measure inferred from the sampled history.
    """
    sampled = {
        "phase": (OptimizationPhase.EXPLORATION,),
        "evaluations": np.array([2]),
        "cumulative_evaluations": np.array([2]),
        "purity": np.array([0.5]),
        "measure_before_trim": np.array([20.0]),
        "measure_after_trim": np.array([5.0]),
        "normalized_measure": np.array([0.2]),
        "growth_rate": np.array([0.1]),
        "cumulative_time": np.array([0.0]),
    }
    component = ComponentRunMetrics(**sampled)
    box = BoxRunMetrics(**sampled, final_measure=5.0)
    cases = (BatchCase("base", "", {}),)
    for keywords, expected in (
        ({}, 20.0),
        ({"box_measure_stage": "final_returned"}, 5.0),
        ({"box_measure_comparison": 10.0}, 10.0),
    ):
        result = batch_component_metric_series(cases, (component,), box_result=box, **keywords)
        assert result.normalization == expected
        np.testing.assert_allclose(result.series[0].measure, [20.0 / expected], rtol=1e-12)
        assert result.box_series is not None
        assert result.box_series.id == "box"
        np.testing.assert_allclose(result.box_series.measure, [20.0 / expected], rtol=1e-12)


def test_case_selection_keeps_case_order_and_rejects_unknown_ids() -> None:
    """``case_ids`` selects exact IDs in case order and rejects unknown or empty selections.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The request order ``("b", "a")`` does not reorder the cases. An unknown ID, an empty
    selection, and a bare string, which would select its characters, are input errors.

    Regression: Request-order reordering, or a silent unknown ID.
    """
    cases = tuple(BatchCase(name, "", {}) for name in ("a", "b", "c"))
    metrics = (_full_metrics(),) * len(cases)
    selected = batch_box_metric_series(cases, metrics, case_ids=("b", "a"))
    assert [series.id for series in selected.series] == ["a", "b"]
    with pytest.raises(ValueError, match="unknown case_ids: z"):
        batch_box_metric_series(cases, metrics, case_ids=("z",))
    with pytest.raises(ValueError, match="at least one case"):
        batch_box_metric_series(cases, metrics, case_ids=())
    with pytest.raises(TypeError, match="not a string"):
        batch_box_metric_series(cases, metrics, case_ids="a")
