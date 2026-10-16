"""Test batch metric comparison plots and their file exports.

Comparison plots draw each case's metric history. Sensitivity plots draw a final metric against
one numeric option that changes between cases. Exports write files below the requested folder
only.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from designopt.sso import (
    BatchCase,
    BoxRunMetrics,
    ComponentRunMetrics,
    OptimizationPhase,
    plot_batch_box_metrics,
    plot_batch_component_metrics,
    plot_sso_comparison_box_component_metrics,
)


@pytest.fixture(autouse=True)
def _close_new_figures() -> Iterator[None]:
    """Close the figures that a test creates, also when an assertion fails."""
    previous = set(plt.get_fignums())
    try:
        yield
    finally:
        for number in set(plt.get_fignums()) - previous:
            plt.close(number)


def _sampled_metrics(final_measure: float | None = None) -> dict[str, Any]:
    """Build one sampled geometry with a distinct optional returned measure."""
    return dict(
        phase=(OptimizationPhase.EXPLORATION,),
        evaluations=np.array([2]),
        cumulative_evaluations=np.array([2]),
        purity=np.array([0.5]),
        measure_before_trim=np.array([20.0]),
        measure_after_trim=np.array([5.0]),
        normalized_measure=np.array([0.2]),
        growth_rate=np.array([0.1]),
        cumulative_time=np.array([0.0]),
        final_measure=final_measure,
    )


def _metric_fixture() -> tuple[tuple[BatchCase, ...], BoxRunMetrics, ComponentRunMetrics]:
    """Provide unequal controlled batch histories for coordinate assertions."""

    phase = (OptimizationPhase.EXPLORATION, OptimizationPhase.CONSOLIDATION)
    integer = np.array([4, 5], dtype=int)
    floating = np.array([0.5, 0.8])
    box = BoxRunMetrics(
        phase=phase,
        evaluations=integer,
        cumulative_evaluations=np.array([4, 9]),
        purity=floating,
        measure_before_trim=np.array([1.0, 1.5]),
        measure_after_trim=np.array([0.9, 1.4]),
        normalized_measure=np.array([0.45, 0.7]),
        growth_rate=np.array([0.1, 0.05]),
        cumulative_time=np.array([0.1, 0.2]),
    )
    component = ComponentRunMetrics(
        phase=phase,
        evaluations=integer,
        cumulative_evaluations=np.array([4, 9]),
        purity=floating,
        measure_before_trim=np.array([1.2, 1.7]),
        measure_after_trim=np.array([1.0, 1.6]),
        normalized_measure=np.array([0.5, 0.8]),
        growth_rate=np.array([0.1, 0.05]),
        cumulative_time=np.array([0.1, 0.2]),
        generated_padding=np.array([2, 2]),
        used_padding=np.array([1, 2]),
        padding_ratio=np.array([0.2, 2 / 7]),
        shape_samples=np.array([1, 0]),
        component_measure_before_trim=np.array([[0.6, 0.6], [0.8, 0.9]]),
        component_measure_after_trim=np.array([[0.5, 0.5], [0.75, 0.85]]),
    )
    cases = (
        BatchCase("base", "base", {"growth": 0.1}),
        BatchCase("variant", "base", {"growth": 0.2}),
    )

    return cases, box, component


def _assert_plot_series(figures: object, x: object, y: object) -> None:
    """Require a public line containing the independently expected coordinates."""
    expected_x, expected_y = np.asarray(x), np.asarray(y)
    assert any(
        np.asarray(line.get_xdata()).shape == expected_x.shape
        and np.asarray(line.get_ydata()).shape == expected_y.shape
        and np.allclose(line.get_xdata(), expected_x, atol=1e-12)
        and np.allclose(line.get_ydata(), expected_y, atol=1e-12)
        for figure in figures
        for axes in figure.axes
        for line in axes.lines
    )


def test_batch_metric_plots_cover_comparisons_and_sensitivities() -> None:
    """Box comparison and growth sensitivity plots consume unequal metric values."""
    cases, box, _ = _metric_fixture()
    variant = replace(box, measure_before_trim=np.array([2.0, 3.0]))
    figures = plot_batch_box_metrics(cases, (box, variant))
    _assert_plot_series(figures, [4, 9], [1.0, 1.5])
    _assert_plot_series(figures, [4, 9], [2.0, 3.0])
    _assert_plot_series(figures, [0.1, 0.2], [1.5, 3.0])
    _assert_plot_series(figures, [0.5, 0.8], [1.0, 1.5])
    _assert_plot_series(figures, [0.5, 0.8], [2.0, 3.0])


def test_component_batch_comparison_and_sensitivity_values() -> None:
    """Component plots normalize both unequal runs against the sampled box."""
    cases, box, component = _metric_fixture()
    variant = replace(component, measure_before_trim=np.array([2.4, 3.4]))
    figures = plot_batch_component_metrics(cases, (component, variant), box_result=box)
    _assert_plot_series(figures, [4, 9], [0.8, 17 / 15])
    _assert_plot_series(figures, [0.1, 0.2], [17 / 15, 34 / 15])
    _assert_plot_series(figures, [0.5, 0.8], [0.8, 17 / 15])
    _assert_plot_series(figures, [0.5, 0.8], [1.6, 34 / 15])


def test_box_component_comparison_retains_each_history() -> None:
    """Cross-family comparison retains raw and box-normalized measures."""
    _, box, component = _metric_fixture()
    figures = plot_sso_comparison_box_component_metrics((box,), (component,))
    _assert_plot_series(figures, [1, 2], [1.0, 1.5])
    _assert_plot_series(figures, [1, 2], [1.2, 1.7])
    _assert_plot_series(figures, [1, 2], [0.45, 0.7])
    _assert_plot_series(figures, [1, 2], [0.5, 0.8])
    _assert_plot_series(figures, [0.5, 0.8], [0.45, 0.7])
    _assert_plot_series(figures, [0.5, 0.8], [0.5, 0.8])


def test_heterogeneous_options_select_all_and_individual_numeric_sensitivity() -> None:
    """Unrelated extra fields appear in all-case sensitivity but exclude individual comparisons.

    The all-case sensitivity uses the three cases with a numeric gain. The individual
    comparison uses only the cases that differ from the reference in gain alone.
    """
    cases = (
        BatchCase("base", "", {"gain": 1}),
        BatchCase("change", "base", {"gain": 2}),
        BatchCase("extra", "base", {"gain": 3, "other": 7}),
        BatchCase("missing", "base", {"other": 9}),
    )
    figures = plot_batch_box_metrics(cases, (BoxRunMetrics(**_sampled_metrics()),) * len(cases))
    lines = [line for figure in figures for axes in figure.axes for line in axes.lines]
    assert any(
        np.allclose(line.get_xdata(), [1, 2, 3], atol=1e-12)
        and np.allclose(line.get_ydata(), [20, 20, 20], atol=1e-12)
        for line in lines
        if np.shape(line.get_xdata()) == (3,)
    )
    assert any(
        np.allclose(line.get_xdata(), [1, 2], atol=1e-12)
        and np.allclose(line.get_ydata(), [20, 20], atol=1e-12)
        for line in lines
        if np.shape(line.get_xdata()) == (2,)
    )


def test_final_measure_is_an_explicit_denominator() -> None:
    """A returned measure of 5 differs from the last sampled measure of 20."""
    cases = (BatchCase("base", "", {}),)
    box = BoxRunMetrics(**_sampled_metrics(final_measure=5.0))
    component = ComponentRunMetrics(**_sampled_metrics())
    final = plot_batch_component_metrics(
        cases, (component,), box_result=box, box_measure_stage="final_returned"
    )
    sampled = plot_batch_component_metrics(cases, (component,), box_result=box)
    final_y = [line.get_ydata() for figure in final for axes in figure.axes for line in axes.lines]
    sampled_y = [
        line.get_ydata() for figure in sampled for axes in figure.axes for line in axes.lines
    ]
    assert any(np.allclose(y, [4.0], atol=1e-12) for y in final_y if np.shape(y) == (1,))
    assert any(np.allclose(y, [1.0], atol=1e-12) for y in sampled_y if np.shape(y) == (1,))


def test_unavailable_final_measure_is_not_inferred_from_last_history() -> None:
    """Requested final normalization fails explicitly without returned evidence."""
    cases = (BatchCase("base", "", {}),)
    with pytest.raises(ValueError, match="unavailable"):
        plot_batch_component_metrics(
            cases,
            (ComponentRunMetrics(**_sampled_metrics()),),
            box_result=BoxRunMetrics(**_sampled_metrics()),
            box_measure_stage="final_returned",
        )


@pytest.mark.parametrize(
    "plotter,record",
    [
        (plot_batch_box_metrics, BoxRunMetrics),
        (plot_batch_component_metrics, ComponentRunMetrics),
    ],
)
def test_all_exports_stay_in_original_root_including_parent_fixture(
    tmp_path: Path,
    plotter: Callable[..., tuple[Figure, ...]],
    record: type[BoxRunMetrics] | type[ComponentRunMetrics],
) -> None:
    """Unsafe logical IDs cannot create files beside the requested directory.

    The requested root does not exist yet. The export creates it and its nested folders,
    including the option-sensitivity exports.
    """
    parent = tmp_path / "parent"
    parent.mkdir()
    root = parent / "requested"
    cases = (
        BatchCase("../escaped", "../escaped", {"../gain": 1}),
        BatchCase("../../other", "../escaped", {"../gain": 2}),
    )
    values = record(**_sampled_metrics())
    plotter(cases, (values, values), save_folder=root)
    outputs = list(parent.rglob("*.png"))
    assert outputs
    assert all(path.resolve().is_relative_to(root.resolve()) for path in outputs)
    assert any("Sensitivity" in part for path in outputs for part in path.parts)
    assert not (parent / "escaped").exists()
    assert not (tmp_path / "other").exists()


def _two_iteration_metrics(
    record: type[BoxRunMetrics] | type[ComponentRunMetrics],
) -> BoxRunMetrics:
    """Build two iterations with analytically specified metric histories."""
    return record(
        phase=(OptimizationPhase.EXPLORATION, OptimizationPhase.CONSOLIDATION),
        evaluations=np.array([2, 2]),
        cumulative_evaluations=np.array([2, 4]),
        purity=np.array([0.5, 1.0]),
        measure_before_trim=np.array([1.0, 2.0]),
        measure_after_trim=np.array([0.8, 1.5]),
        normalized_measure=np.array([0.4, 0.75]),
        growth_rate=np.array([0.1, 0.05]),
        cumulative_time=np.array([0.01, 0.02]),
    )


@pytest.mark.parametrize(
    "plotter,record",
    [(plot_batch_box_metrics, BoxRunMetrics), (plot_batch_component_metrics, ComponentRunMetrics)],
)
def test_batch_later_render_failure_closes_previous_owned_figures(
    plotter: Callable[..., tuple[Figure, ...]],
    record: type[BoxRunMetrics] | type[ComponentRunMetrics],
) -> None:
    """A later collated render failure also closes successful individual call figures."""
    sentinel, axis = plt.subplots()
    before = set(plt.get_fignums())
    with pytest.raises(ValueError):
        plotter(
            (BatchCase("a", "", {}),),
            (_two_iteration_metrics(record),),
            collated_options={"linewidth": "invalid"},
        )
    assert set(plt.get_fignums()) == before
    axis.plot([0, 1], [1, 0])
    assert plt.fignum_exists(sentinel.number)
