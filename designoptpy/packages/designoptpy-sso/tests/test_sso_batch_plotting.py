# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test batch metric comparison plots, sensitivity plots, and their file exports."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import replace
from decimal import Context, Inexact, localcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure
from matplotlib.text import Text
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.sso import (
    BatchCase,
    BoxRunMetrics,
    BoxSsoOptions,
    ComponentRunMetrics,
    OptimizationPhase,
)
from designoptpy.sso.batch_plotting import (
    _count_hidden,
    _label_color,
    _outline,
    plot_batch_box_metrics,
    plot_batch_component_metrics,
    plot_sso_comparison_box_component_metrics,
)


def test_run_name_color_accepts_rgb_tuples_and_reaches_text_contrast() -> None:
    """A run style with RGB tuple colors gives a run-name color, and a light color is darkened."""
    assert _label_color({"color": (0.0, 0.0, 0.0)}) == "#000000"
    assert _label_color({"color": "#8888ee"}) == "#6363ad"


def _sampled_metrics(
    final_measure: float | None = None,
) -> dict[str, tuple[OptimizationPhase, ...] | FloatArray | IntArray | float | None]:
    """Build one sampled history whose last measure, 20, differs from the returned measure."""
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
    """Provide two cases with growth 0.1 and 0.2 and unequal box and component histories."""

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


def _assert_plot_series(figures: tuple[Figure, ...], x: ArrayLike, y: ArrayLike) -> None:
    """Require one drawn line with the expected coordinates, within 1e-12."""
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
    """Box comparison and growth sensitivity plots draw each run's own metric values."""
    cases, box, _ = _metric_fixture()
    variant = replace(box, measure_before_trim=np.array([2.0, 3.0]))
    figures = plot_batch_box_metrics(cases, (box, variant))
    _assert_plot_series(figures, [4, 9], [1.0, 1.5])
    _assert_plot_series(figures, [4, 9], [2.0, 3.0])
    _assert_plot_series(figures, [4, 9], [0.5, 0.8])
    _assert_plot_series(figures, [0.1, 0.2], [1.5, 3.0])


def test_component_batch_comparison_and_sensitivity_values() -> None:
    """Component batch plots normalize unequal runs by the last sampled box measure."""
    cases, box, component = _metric_fixture()
    # The component measures divide by the last sampled box measure, 1.5.
    variant = replace(component, measure_before_trim=np.array([2.4, 3.4]))
    figures = plot_batch_component_metrics(cases, (component, variant), box_result=box)
    _assert_plot_series(figures, [4, 9], [0.8, 17 / 15])
    _assert_plot_series(figures, [4, 9], [1.6, 34 / 15])
    _assert_plot_series(figures, [0.1, 0.2], [17 / 15, 34 / 15])


def test_box_component_comparison_retains_each_history() -> None:
    """The box-versus-component comparison keeps each family's raw and normalized history."""
    _, box, component = _metric_fixture()
    figures = plot_sso_comparison_box_component_metrics((box,), (component,))
    _assert_plot_series(figures, [1, 2], [1.0, 1.5])
    _assert_plot_series(figures, [1, 2], [1.2, 1.7])
    _assert_plot_series(figures, [1, 2], [0.45, 0.7])
    _assert_plot_series(figures, [1, 2], [0.5, 0.8])
    _assert_plot_series(figures, [0.5, 0.8], [0.45, 0.7])
    _assert_plot_series(figures, [0.5, 0.8], [0.5, 0.8])


def test_heterogeneous_options_select_all_and_individual_numeric_sensitivity() -> None:
    """Extra option fields keep a run in all-case sensitivity but out of the one-option view."""
    cases = (
        BatchCase("base", "", {"gain": 1}),
        BatchCase("change", "base", {"gain": 2}),
        BatchCase("extra", "base", {"gain": 3, "other": 7}),
        BatchCase("missing", "base", {"other": 9}),
    )
    figures = plot_batch_box_metrics(
        cases,
        (BoxRunMetrics(**_sampled_metrics()),) * len(cases),
        plot_families=("comparison", "sensitivity"),
    )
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


def test_cross_run_views_alone_open_no_pyplot_figure() -> None:
    """Cross-run views alone return figures and register no pyplot figure."""
    cases, box, _ = _metric_fixture()
    before = set(plt.get_fignums())
    figures = plot_batch_box_metrics(cases, (box, box), plot_families=("comparison", "sensitivity"))
    assert figures
    assert set(plt.get_fignums()) == before


def test_batch_without_a_single_reference_still_plots() -> None:
    """A batch with no reference case, or with two, still draws its cross-run views."""
    _, box, _ = _metric_fixture()
    without = (BatchCase("a", "", {}), BatchCase("b", "", {}))
    two = (BatchCase("a", "a", {}), BatchCase("b", "b", {}))
    for cases in (without, two):
        figures = plot_batch_box_metrics(
            cases, (box, box), plot_families=("comparison", "sensitivity")
        )
        _assert_plot_series(figures, [4, 9], [1.0, 1.5])


def test_final_measure_is_an_explicit_denominator() -> None:
    """The final returned box measure, not the last sampled measure, can be the denominator."""
    cases = (BatchCase("base", "", {}),)
    box = BoxRunMetrics(**_sampled_metrics(final_measure=5.0))
    component = ComponentRunMetrics(**_sampled_metrics())
    # The returned measure 5 gives 20 / 5 = 4; the sampled measure 20 gives 1.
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
    """Final-measure normalization fails when the box returned no final measure."""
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
    """Unsafe case IDs and option names cannot write files outside the export folder."""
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
    """Build one exploration and one consolidation iteration with distinct metric series."""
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
    """A failed collated render closes the batch figures and keeps the caller's figures."""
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


def _caption_text(figure: Figure) -> str:
    """Return the caption below the axes of a batch figure."""
    return figure.get_supxlabel()


def test_clipped_growth_rate_is_marked_in_the_sensitivity_view() -> None:
    """The sensitivity view marks a clipped growth rate and only a clipped one."""
    _, box, _ = _metric_fixture()
    # "high" requests 0.3 but its first exploration growth rate, after clipping, is 0.2.
    clipped = replace(box, growth_rate=np.array([0.2, 0.05]))
    cases = (
        BatchCase("base", "base", {"growth_rate": 0.1}),
        BatchCase("high", "base", {"growth_rate": 0.3}),
    )
    figures = plot_batch_box_metrics(
        cases, (box, clipped), plot_families=("comparison", "sensitivity")
    )
    assert any("clipped rate 0.2" in _caption_text(figure) for figure in figures)
    honest = replace(box, growth_rate=np.array([0.3, 0.05]))
    figures = plot_batch_box_metrics(
        cases, (box, honest), plot_families=("comparison", "sensitivity")
    )
    assert not any("clipped" in _caption_text(figure) for figure in figures)


def test_run_under_the_reference_diamond_is_counted_with_its_fill() -> None:
    """A run under the reference diamond gets a count that names it, with its value and fill."""
    figure, axes = plt.subplots(3, figsize=(4.0, 3.0))
    try:
        for axis, limits in zip(axes, ((0.0, 400.0), (0.0, 10000.0), (0.0, 1.05)), strict=True):
            axis.set_xlim(0.0, 0.3)
            axis.set_ylim(*limits)
        # Reference: growth 0.2, purity 1 (filled). The other run lies 0.02 below it in purity,
        # about one point on these axes: inside the diamond.
        shown = tuple(np.array([value]) for value in (0.2, 221.0, 8000.0, 1.0))
        context = tuple(np.array([value]) for value in (0.2, 306.0, 8000.0, 0.98))
        diamond = _outline({"marker": "D", "markersize": 6.0}, 1.2)
        ring = _outline({"marker": "o", "markersize": 4.5}, 1.0)
        counted, fills = _count_hidden(axes, shown, context, ([diamond], [ring]), "S001")
        assert counted
        assert fills == {"open"}
        assert [text.get_text() for text in axes[0].texts] == []
        assert [text.get_text() for text in axes[1].texts] == ["+1 hidden under S001 (1 open)"]
        assert [text.get_text() for text in axes[2].texts] == [
            "+1 hidden under S001: 0.980 (1 open)"
        ]
    finally:
        plt.close(figure)


def test_start_peak_stays_visible_above_an_axis_break() -> None:
    """A start peak far above the settled history stays visible above an axis break."""
    count = 12
    measure = np.ones(count)
    measure[0] = 30.0
    # The run starts at 30, overshoots to 50, and then stays at 1.
    measure[1] = 50.0
    box = BoxRunMetrics(
        phase=(OptimizationPhase.EXPLORATION,) * count,
        evaluations=np.full(count, 2),
        cumulative_evaluations=np.arange(2, 2 * count + 1, 2),
        purity=np.full(count, 1.0),
        measure_before_trim=measure,
        measure_after_trim=measure,
        normalized_measure=measure / 100.0,
        growth_rate=np.full(count, 0.1),
        cumulative_time=np.linspace(0.1, 1.2, count),
    )
    measure_view = plot_sso_comparison_box_component_metrics((box,), ())[0]
    peak_panel, history = measure_view.axes
    assert history.get_ylim()[1] < 30.0
    low, high = peak_panel.get_ylim()
    assert low <= 30.0
    assert high >= 50.0
    assert "largest 50.0" in _caption_text(measure_view)


def test_axis_break_caption_rounds_a_peak_near_one_thousand_without_e_notation() -> None:
    """The axis-break caption writes a peak that rounds to 1000 without e notation."""
    count = 12
    measure = np.ones(count)
    measure[0] = 30.0
    # Three significant digits round 999.7 to 1000, which the g format writes as 1.00e+03.
    measure[1] = 999.7
    box = BoxRunMetrics(
        phase=(OptimizationPhase.EXPLORATION,) * count,
        evaluations=np.full(count, 2),
        cumulative_evaluations=np.arange(2, 2 * count + 1, 2),
        purity=np.full(count, 1.0),
        measure_before_trim=measure,
        measure_after_trim=measure,
        normalized_measure=measure / 1000.0,
        growth_rate=np.full(count, 0.1),
        cumulative_time=np.linspace(0.1, 1.2, count),
    )
    measure_view = plot_sso_comparison_box_component_metrics((box,), ())[0]
    assert "largest 1000" in _caption_text(measure_view)
    assert "e+03" not in _caption_text(measure_view)


def test_comparison_final_view_names_every_run() -> None:
    """The box-versus-component final-value view has one named row per run."""
    _, box, component = _metric_fixture()
    figures = plot_sso_comparison_box_component_metrics((box,), (component, component))
    assert len(figures) == 9
    labels = [label.get_text() for label in figures[-1].axes[0].get_yticklabels()]
    assert labels == ["box 1", "component 1", "component 2"]


def test_infinite_total_evaluations_keep_the_comparison_views_drawable() -> None:
    """An infinite total evaluation count leaves the comparison evaluation axes finite."""
    _, box, component = _metric_fixture()
    # Only finite counts set the axes: the final-value axis ends at 1.12 times 9 evaluations.
    unavailable = replace(box, cumulative_evaluations=np.array([4.0, np.inf]))
    figures = plot_sso_comparison_box_component_metrics((unavailable,), (component,))
    assert len(figures) == 9
    np.testing.assert_allclose(figures[-1].axes[2].get_xlim(), (0.0, 1.12 * 9.0))
    assert figures[-2].axes[-1].get_xlabel() == "total evaluations"
    alone = plot_sso_comparison_box_component_metrics((unavailable,), ())
    np.testing.assert_allclose(alone[-1].axes[2].get_xlim(), (0.0, 1.0))


@pytest.mark.parametrize(
    ("measures", "power"),
    [
        ((1e-309,), -309),
        ((1e-320,), -320),
        ((5e-324,), -324),
        ((1e308,), 308),
        ((5e-324, 1e-320), -320),
        ((1.01e-4, 1.04e-4), -4),
    ],
)
def test_extreme_final_measure_keeps_the_comparison_views_drawable(
    measures: tuple[float, ...], power: int
) -> None:
    """Extreme final measures are drawn exactly in units of their power of ten, inside the axis."""
    _, box, _component = _metric_fixture()
    shape = np.shape(box.normalized_measure)
    runs = tuple(replace(box, normalized_measure=np.full(shape, value)) for value in measures)
    # A coarse caller decimal context must neither round nor trap the shift.
    with localcontext(Context(prec=2, traps=[Inexact])):
        final = plot_sso_comparison_box_component_metrics(runs, ())[-1]
    final.canvas.draw()
    axis = final.axes[0]
    assert f"10^{{{power}}}" in axis.get_xlabel()
    low, high = axis.get_xlim()
    points = [point for line in axis.lines for point in line.get_xdata()]
    assert len(set(points)) == len(measures)
    assert all(low < point < high for point in points)
    assert all(low < text.xy[0] < high for text in axis.texts)
    assert 0.01 < high - low < 100.0 and np.all(np.isfinite(axis.get_xticks()))
    labels = [label.get_text().lower() for label in axis.get_xticklabels()]
    assert labels and not any("inf" in label or "nan" in label for label in labels)


def test_subnormal_measure_histories_keep_both_runs_inside_labeled_log_axes() -> None:
    """The lower log margin must stay positive even for the smallest positive float."""
    _, box, _ = _metric_fixture()
    measures = (5e-324, 1e-320)
    runs = tuple(replace(box, normalized_measure=np.full(box.purity.size, v)) for v in measures)
    figures = plot_sso_comparison_box_component_metrics(runs, ())
    histories = [
        axis
        for figure in figures
        for axis in figure.axes
        if axis.get_ylabel().startswith("normalized measure")
    ]
    assert histories
    for axis in histories:
        axis.figure.canvas.draw()
        assert axis.get_yscale() == "log" and "10^{-320}" in axis.get_ylabel()
        low, high = axis.get_ylim()
        first, last = axis.dataLim.intervaly
        assert 0 < low < first < last < high < np.inf
        np.testing.assert_array_equal(np.array([first, last]) * 1e-320, measures)
        assert len([label for label in axis.get_yticklabels() if label.get_text()]) >= 2


def test_comparison_of_runs_without_iterations_has_no_figures() -> None:
    """Runs without an iteration give no comparison figure and no warning, after validation."""
    _, box, _ = _metric_fixture()
    empty = replace(
        box,
        phase=(),
        evaluations=np.array([], dtype=int),
        cumulative_evaluations=np.array([], dtype=int),
        purity=np.array([]),
        measure_before_trim=np.array([]),
        measure_after_trim=np.array([]),
        normalized_measure=np.array([]),
        growth_rate=np.array([]),
        cumulative_time=np.array([]),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert plot_sso_comparison_box_component_metrics((empty,), ()) == ()
    assert caught == []
    with pytest.raises(ValueError, match="must match run count"):
        plot_sso_comparison_box_component_metrics((empty,), (), box_labels=("a", "b"))


def test_views_without_information_are_not_drawn(tmp_path: Path) -> None:
    """A cost view of equal costs and a sensitivity view without an isolated run are omitted."""
    _, box, _ = _metric_fixture()
    cases = (
        BatchCase("base", "", {"gain": 1}),
        # Both runs have 9 evaluations, and "mixed" changes "gain" together with "other".
        BatchCase("mixed", "base", {"gain": 2, "other": 7}),
    )
    plot_batch_box_metrics(
        cases, (box, box), save_folder=tmp_path, plot_families=("comparison", "sensitivity")
    )
    saved = {path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*.png")}
    assert "PerformanceComparisonFinal.png" in saved
    assert "PerformanceComparison-Cost.png" not in saved
    assert not any(name.startswith("OptionSensitivity/") for name in saved)


def test_many_runs_of_both_methods_get_separate_method_panels() -> None:
    """With more than four runs, box and component histories are drawn in separate panels."""
    _, box, component = _metric_fixture()
    measure_view = plot_sso_comparison_box_component_metrics((box,) * 3, (component,) * 2)[0]
    box_axes, component_axes = measure_view.axes
    # Three box runs and two component runs make five histories.
    # The labeled lines are the runs; the grey band of the other method is unlabeled.
    box_values = {
        tuple(np.asarray(line.get_ydata(), dtype=float).tolist())
        for line in box_axes.lines
        if not str(line.get_label()).startswith("_")
    }
    component_values = {
        tuple(np.asarray(line.get_ydata(), dtype=float).tolist())
        for line in component_axes.lines
        if not str(line.get_label()).startswith("_")
    }
    assert (1.0, 1.5) in box_values and (1.2, 1.7) not in box_values
    assert (1.2, 1.7) in component_values and (1.0, 1.5) not in component_values


def test_one_column_comparison_views_print_at_column_width() -> None:
    """One-column views are 3.4 in wide with text of 8 pt or more; other widths fail."""
    _, box, component = _metric_fixture()
    # One column of a two-column paper is about 3.4 inches wide.
    figures = plot_sso_comparison_box_component_metrics((box,), (component,), column="single")
    for figure in figures:
        assert figure.get_figwidth() == pytest.approx(3.4)
        tick_label = figure.axes[0].yaxis.get_major_ticks()[0].label1
        assert tick_label.get_fontsize() == pytest.approx(8.0)
    # The full-width figure grows with the rows, so 50 row names keep the 10-point tick size.
    many = tuple(BatchCase(f"run_{index}", "", {"gain": index}) for index in range(50))
    # The dot chart, one row per run, is the last figure of the comparison family.
    wide = plot_batch_box_metrics(
        many, (BoxRunMetrics(**_sampled_metrics()),) * len(many), plot_families=("comparison",)
    )[-1]
    assert {label.get_fontsize() for label in wide.axes[0].get_yticklabels()} == {10.0}
    large = plot_batch_box_metrics(
        many,
        (BoxRunMetrics(**_sampled_metrics()),) * len(many),
        plot_families=("comparison", "sensitivity"),
        column="single",
    )
    sizes = [
        text.get_fontsize()
        for figure in large
        for text in figure.findobj(Text)
        if text.get_visible() and text.get_text().strip()
    ]
    assert min(sizes) >= 8.0 - 1e-9
    with pytest.raises(ValueError, match="column"):
        plot_sso_comparison_box_component_metrics(
            (box,),
            (component,),
            column="half",  # type: ignore[arg-type]
        )


def _saved_names(folder: Path) -> set[str]:
    """Return the PNG files saved below a folder as relative POSIX paths."""
    return {path.relative_to(folder).as_posix() for path in folder.rglob("*.png")}


def test_plot_families_select_the_drawn_views(tmp_path: Path) -> None:
    """Only the selected figure families are drawn, and an unknown family is an error."""
    cases, box, _ = _metric_fixture()
    before = set(plt.get_fignums())
    plot_batch_box_metrics(
        cases, (box, box), plot_families=("comparison",), save_folder=tmp_path / "comparison"
    )
    assert _saved_names(tmp_path / "comparison") == {
        "PerformanceComparison-Evaluations.png",
        "PerformanceComparisonFinal.png",
    }
    assert set(plt.get_fignums()) == before
    plot_batch_box_metrics(
        cases, (box, box), plot_families=("sensitivity",), save_folder=tmp_path / "sensitivity"
    )
    assert _saved_names(tmp_path / "sensitivity") == {
        "OptionSensitivity/growth/base/Sensitivity.png"
    }
    assert plot_batch_box_metrics(cases, (box, box), plot_families=()) == ()
    with pytest.raises(ValueError, match="plot family must be one of 'individual'"):
        plot_batch_box_metrics(cases, (box, box), plot_families=("3d",))


def test_runs_without_history_are_left_out_and_named() -> None:
    """A run without retained history draws nothing and is named in the caption."""
    _, box, _ = _metric_fixture()
    empty_float = np.array([], dtype=float)
    empty_int = np.array([], dtype=np.int64)
    empty = BoxRunMetrics(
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
    cases = (BatchCase("full", "", {}), BatchCase("empty", "", {}))
    figures = plot_batch_box_metrics(cases, (box, empty), plot_families=("comparison",))
    final = figures[-1]
    assert [label.get_text() for label in final.axes[0].get_yticklabels()] == ["full"]
    labels = [
        str(line.get_label()) for figure in figures for axes in figure.axes for line in axes.lines
    ]
    assert not any("empty" in label for label in labels)
    assert "omitted (no retained history): empty" in _caption_text(final)


def test_sensitivity_axis_names_the_value_source() -> None:
    """The sensitivity axis says whether it shows declared or executed option values."""
    _, box, _ = _metric_fixture()
    cases = (
        # growth_rate is avoided, because the fixture metrics would mark it as clipped.
        BatchCase("base", "base", {"minimum_purity_reset": 0.1}),
        BatchCase("variant", "base", {"minimum_purity_reset": 0.2}),
    )
    (declared,) = plot_batch_box_metrics(cases, (box, box), plot_families=("sensitivity",))
    assert declared.axes[-1].get_xlabel().endswith("(declared)")
    executed_options = [
        BoxSsoOptions(minimum_purity_reset=0.1),
        BoxSsoOptions(minimum_purity_reset=0.2),
    ]
    (executed,) = plot_batch_box_metrics(
        cases, (box, box), plot_families=("sensitivity",), executed_options=executed_options
    )
    assert executed.axes[-1].get_xlabel().endswith("(executed)")


def test_unavailable_total_evaluations_keep_the_batch_views_drawable() -> None:
    """Nonfinite total evaluations draw nothing and leave the evaluation axes finite."""
    cases, box, _ = _metric_fixture()
    for value in (np.inf, np.nan):
        unavailable = replace(box, cumulative_evaluations=np.array([value, value]))
        for metrics, final_high, sensitivity_high in (
            ((box, unavailable), 1.1 * 9.0, 1.15 * 9.0),
            ((unavailable, unavailable), 1.0, 1.15),
        ):
            final = plot_batch_box_metrics(cases, metrics, plot_families=("comparison",))[-1]
            np.testing.assert_allclose(final.axes[2].get_xlim(), (0.0, final_high))
            (sensitivity,) = plot_batch_box_metrics(cases, metrics, plot_families=("sensitivity",))
            np.testing.assert_allclose(sensitivity.axes[1].get_ylim(), (0.0, sensitivity_high))


def test_runs_with_equal_cost_and_measure_are_both_non_dominated() -> None:
    """Two runs with equal total evaluations and last measure are both non-dominated."""
    _, box, _ = _metric_fixture()
    # a and b tie exactly, so neither dominates the other; both dominate the five others.
    # With more than six runs, each non-dominated run gets a "<ID> (non-dominated)" entry.
    best = replace(box, measure_before_trim=np.array([1.0, 2.0]))
    dominated = replace(box, cumulative_evaluations=np.array([4, 12]))
    names = ("a", "b", "c", "d", "e", "f", "g")
    cases = tuple(BatchCase(name, "", {}) for name in names)
    figures = plot_batch_box_metrics(
        cases, (best, best, *(dominated,) * 5), plot_families=("comparison",)
    )
    texts = {
        text.get_text() for figure in figures for legend in figure.legends for text in legend.texts
    }
    assert {"a (non-dominated)", "b (non-dominated)"} <= texts
    assert not any(f"{name} (non-dominated)" in texts for name in names[2:])


def test_one_tolerance_decides_the_line_and_the_mark_of_a_clipped_growth_rate() -> None:
    """One tolerance decides both the clipping mark and the line of a near-clipped rate."""
    _, box, _ = _metric_fixture()
    # The relative gap 1e-7 lies between 1e-9 and 1e-5, so two tolerances would disagree.
    near = replace(box, growth_rate=np.array([0.3 * (1.0 - 1e-7), 0.05]))
    cases = (
        BatchCase("base", "base", {"growth_rate": 0.1}),
        BatchCase("high", "base", {"growth_rate": 0.3}),
    )
    (figure,) = plot_batch_box_metrics(cases, (box, near), plot_families=("sensitivity",))
    assert "clipped rate" in _caption_text(figure)
    assert figure.axes[-1].get_xlabel().endswith("(declared, before clipping)")


def test_end_labels_keep_case_ids_that_contain_parentheses() -> None:
    """Comparison end labels keep full case IDs that contain parentheses or role suffixes."""
    _, box, _ = _metric_fixture()
    for reference_id, other_id in (
        ("base (fast)", "variant (slow)"),
        ("base (non-dominated)", "variant (reference)"),
        ("base (reference)", "variant (non-dominated)"),
    ):
        cases = (
            BatchCase(reference_id, reference_id, {"growth": 0.1}),
            BatchCase(other_id, reference_id, {"growth": 0.2}),
        )
        figures = plot_batch_box_metrics(cases, (box, box), plot_families=("comparison",))
        texts = {
            text.get_text() for figure in figures for axes in figure.axes for text in axes.texts
        }
        # The degree sign marks a last purity below 1; the fixture ends at 0.8.
        assert {reference_id + r"$^{\circ}$", other_id + r"$^{\circ}$"} <= texts


def test_cost_view_names_the_ringed_run_when_its_ring_encloses_a_dominated_run() -> None:
    """A ring that encloses a dominated marker adds "(non-dominated)" to the ringed name."""
    _, box, _ = _metric_fixture()

    def run(last: float, cost: int) -> BoxRunMetrics:
        return replace(
            box,
            measure_before_trim=np.array([1.0, last]),
            cumulative_evaluations=np.array([4, cost]),
        )

    cases = tuple(BatchCase(name, "", {}) for name in ("a", "b", "c"))
    # Run b lies just below run a at the same cost, inside the ring of a; run c is far away.
    figures = plot_batch_box_metrics(
        cases, (run(2.0, 10), run(1.995, 10), run(1.0, 20)), plot_families=("comparison",)
    )
    texts = " ".join(
        text.get_text() for figure in figures for axis in figure.axes for text in axis.texts
    )
    assert "a (non-dominated)" in texts
    assert "b (non-dominated)" not in texts
    assert "c (non-dominated)" not in texts


def test_cost_view_names_keep_clear_of_the_front_rings() -> None:
    """A name beside non-dominated runs keeps at least 2 points from each of their rings."""
    _, box, _ = _metric_fixture()

    def run(last: float, cost: int) -> BoxRunMetrics:
        return replace(
            box,
            measure_before_trim=np.array([1.0, last]),
            cumulative_evaluations=np.array([4, cost]),
        )

    cases = tuple(BatchCase(name, "", {}) for name in ("a", "b", "c"))
    # First, run a alone is non-dominated and ringed. Second, runs a and b are both ringed and
    # share one label, although their centers differ.
    scenarios = (
        ((box, run(1.2, 12), run(1.0, 15)), "a"),
        ((run(1.5, 9), run(1.505, 10), run(1.0, 100)), "ab"),
    )
    for runs, ringed in scenarios:
        figures = plot_batch_box_metrics(cases, runs, plot_families=("comparison",))
        rings = [
            (axis, line)
            for figure in figures
            for axis in figure.axes
            for line in axis.lines
            if axis.get_ylabel() == "last measure $V$"
            and line.get_marker() == "o"
            and line.get_markerfacecolor() == "none"
            and line.get_linestyle() == "None"
        ]
        assert len(rings) == 1
        axis, ring = rings[0]
        figure = axis.get_figure(root=True)
        assert figure is not None
        scale = figure.dpi / 72.0
        radius = 0.5 * (ring.get_markersize() + ring.get_markeredgewidth()) * scale
        centers = axis.transData.transform(np.column_stack(ring.get_data()))
        (name,) = [text for text in axis.texts if text.get_text()[0] in ringed]
        extent = Text.get_window_extent(name)
        for center in centers:
            # Distance from the ring center to the nearest point of the text box.
            nearest = np.clip(center, [extent.x0, extent.y0], [extent.x1, extent.y1])
            assert float(np.hypot(*(nearest - center))) >= radius + 2.0 * scale


def test_batch_comparison_views_count_the_records_and_runs_that_they_omit() -> None:
    """A NaN value adds an omission note; a complete batch has none."""
    cases, box, _ = _metric_fixture()
    complete = plot_batch_box_metrics(cases, (box, box), plot_families=("comparison",))
    assert not any("shown:" in _caption_text(figure) for figure in complete)
    missing = replace(box, purity=np.array([0.5, np.nan]))
    history, final = plot_batch_box_metrics(cases, (box, missing), plot_families=("comparison",))
    assert "records shown: 3; omitted from at least one panel as nonfinite: 1" in " ".join(
        _caption_text(history).split()
    )
    assert "runs shown: 1; omitted from at least one panel as nonfinite: 1" in " ".join(
        _caption_text(final).split()
    )


def test_box_component_views_count_a_missing_measure_but_no_consolidation_growth_rate() -> None:
    """A NaN measure is an omitted record; consolidation records no growth rate by definition."""
    _, box, _ = _metric_fixture()
    missing = replace(
        box, measure_before_trim=np.array([1.0, np.nan]), growth_rate=np.array([0.1, np.nan])
    )
    measure_view, _, growth_view, *_ = plot_sso_comparison_box_component_metrics((box, missing), ())
    assert "records shown: 3; omitted as nonfinite: 1" in " ".join(
        _caption_text(measure_view).split()
    )
    assert "shown:" not in _caption_text(growth_view)


def test_fixed_tick_texts_write_whole_numbers_without_decimals() -> None:
    """Tested-option and box-bound ticks write "0.05, 0.10, 1" and "0, 0.5, 1" (#36)."""
    from designoptpy.sso.batch_plotting import _tick_texts
    from designoptpy.sso.box_plotting import _distinct_tick_texts

    assert _tick_texts(np.array([0.05, 0.1, 1.0])) == ["0.05", "0.10", "1"]
    assert _tick_texts(np.array([-1.0, -0.5, -0.0])) == ["-1", "-0.5", "0"]
    assert _distinct_tick_texts(np.array([0.0, 0.5, 1.0])) == ["0", "0.5", "1"]
