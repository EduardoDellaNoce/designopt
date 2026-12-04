# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the figure-free comparison series of batch results."""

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
    """Build two iterations with finite measure, purity, and cumulative evaluations."""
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
    """Build the metrics of a run that retained no iteration."""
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
    """Build the cases full, gap (one NaN purity), empty (no rows), and missing (NaN measure)."""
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
    """A NaN keeps its position with a false mask, and an empty history is unavailable."""
    # gap keeps one fully finite row, so it is available. missing has rows but no finite
    # measure, so it is processed but unavailable. No value is replaced by zero.
    # The reference vector G042-box-metric-series.json uses the same four cases.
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
    """The box measure stage or an explicit box measure selects the divisor of every measure."""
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
    # Both runs sample a measure of 20; the box returns 5 after final leanness.
    # The reference vector G042-component-metric-series-normalization.json uses the same runs.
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
    """Case IDs select cases in case order; unknown, empty, or string selections fail."""
    cases = tuple(BatchCase(name, "", {}) for name in ("a", "b", "c"))
    metrics = (_full_metrics(),) * len(cases)
    selected = batch_box_metric_series(cases, metrics, case_ids=("b", "a"))
    assert [series.id for series in selected.series] == ["a", "b"]
    with pytest.raises(ValueError, match="unknown case_ids: z"):
        batch_box_metric_series(cases, metrics, case_ids=("z",))
    with pytest.raises(ValueError, match="at least one case"):
        batch_box_metric_series(cases, metrics, case_ids=())
    # A bare string would select its characters.
    with pytest.raises(TypeError, match="not a string"):
        batch_box_metric_series(cases, metrics, case_ids="a")
