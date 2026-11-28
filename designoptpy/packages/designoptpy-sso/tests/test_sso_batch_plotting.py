# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test batch metric comparison plots and their file exports.

Comparison plots draw each case's metric history. Sensitivity plots draw a final metric against
one numeric option that changes between cases. Exports write files below the requested folder
only.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import replace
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
    plot_batch_box_metrics,
    plot_batch_component_metrics,
    plot_sso_comparison_box_component_metrics,
)


def _sampled_metrics(
    final_measure: float | None = None,
) -> dict[str, tuple[OptimizationPhase, ...] | FloatArray | IntArray | float | None]:
    """Build one sampled geometry with a distinct optional returned measure.

    Parameters
    ----------
    final_measure : float | None
        Returned final geometric measure, or None when final geometry evidence is unavailable.
        Default: None.

    Returns
    -------
    dict
        One sampled geometry with a distinct optional returned measure.

    Notes
    -----
    The last sampled measure is 20, distinct from the optional returned final measure. This
    separates normalization stages.
    """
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
    """Provide unequal controlled batch histories for coordinate assertions.

    No inputs.

    Returns
    -------
    tuple[tuple[BatchCase, ...], BoxRunMetrics, ComponentRunMetrics]
        Two named batch cases with growth options 0.1 and 0.2, followed by distinct
        two-iteration box and component metric records.

    Notes
    -----
    Unequal box/component histories and growth options give independently calculable comparison
    and sensitivity coordinates.
    """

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
    """Require a public line containing the independently expected coordinates.

    Parameters
    ----------
    figures : tuple[Figure, ...]
        Figures whose public line data will be inspected.
    x : array-like
        Expected horizontal coordinates of one publicly plotted line.
    y : array-like
        Expected vertical coordinates of that same line.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both coordinate shapes must match before the 1e-12 absolute-tolerance comparison. Any public
    line may supply the expected series.
    """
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
    """Box comparison and growth sensitivity plots consume unequal metric values.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Comparison lines retain each run's measure and purity over the evaluations; sensitivity
    lines pair numeric options with final sampled measures.

    Regression: Keep distinct box histories and correct sensitivity coordinates.
    """
    cases, box, _ = _metric_fixture()
    variant = replace(box, measure_before_trim=np.array([2.0, 3.0]))
    figures = plot_batch_box_metrics(cases, (box, variant))
    _assert_plot_series(figures, [4, 9], [1.0, 1.5])
    _assert_plot_series(figures, [4, 9], [2.0, 3.0])
    _assert_plot_series(figures, [4, 9], [0.5, 0.8])
    _assert_plot_series(figures, [0.1, 0.2], [1.5, 3.0])


def test_component_batch_comparison_and_sensitivity_values() -> None:
    """Component plots normalize both unequal runs against the sampled box.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Component measures divide by the last sampled box measure 1.5 in this controlled fixture.

    Regression: Preserve component batch normalization and unequal sensitivity values.
    """
    cases, box, component = _metric_fixture()
    variant = replace(component, measure_before_trim=np.array([2.4, 3.4]))
    figures = plot_batch_component_metrics(cases, (component, variant), box_result=box)
    _assert_plot_series(figures, [4, 9], [0.8, 17 / 15])
    _assert_plot_series(figures, [4, 9], [1.6, 34 / 15])
    _assert_plot_series(figures, [0.1, 0.2], [17 / 15, 34 / 15])


def test_box_component_comparison_retains_each_history() -> None:
    """Cross-family comparison retains raw and box-normalized measures.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each optimizer family keeps its own measure and purity series on the selected horizontal
    axis.

    Regression: Prevent cross-family plots from mixing raw and normalized metric histories.
    """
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The all-case sensitivity uses the three cases with a numeric gain. The individual comparison
    uses only the cases that differ from the reference in gain alone. The single-run views do
    not take part in the selection, so the test skips them.

    Regression: Prevent unrelated option fields from entering individual-option comparisons.
    """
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
    """Without the single-run views, a batch plot returns only unmanaged figures.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each single-run view set adds about ten pyplot figures, so a large batch shown without
    saving would fill the pyplot figure list. ``plot_families=("comparison", "sensitivity")``
    must still return the cross-run figures, and pyplot must register none of them.

    Regression: Prevent the cross-run-only mode from opening pyplot figures or returning
    nothing.
    """
    cases, box, _ = _metric_fixture()
    before = set(plt.get_fignums())
    figures = plot_batch_box_metrics(cases, (box, box), plot_families=("comparison", "sensitivity"))
    assert figures
    assert set(plt.get_fignums()) == before


def test_batch_without_a_single_reference_still_plots() -> None:
    """A batch with no reference case, or with two, draws its cross-run views.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The final-value view draws a dotted line for a box run or for exactly one reference run.
    Without either, it must still draw the runs.

    Regression: Prevent a crash of the final-value view when no reference line exists.
    """
    _, box, _ = _metric_fixture()
    without = (BatchCase("a", "", {}), BatchCase("b", "", {}))
    two = (BatchCase("a", "a", {}), BatchCase("b", "b", {}))
    for cases in (without, two):
        figures = plot_batch_box_metrics(
            cases, (box, box), plot_families=("comparison", "sensitivity")
        )
        _assert_plot_series(figures, [4, 9], [1.0, 1.5])


def test_final_measure_is_an_explicit_denominator() -> None:
    """A returned measure of 5 differs from the last sampled measure of 20.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The returned measure 5 and sampled measure 20 produce distinct ratios for the same component
    history.

    Regression: Prevent requested final normalization from using the last sampled measure.
    """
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
    """Requested final normalization fails explicitly without returned evidence.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Sample history does not certify the geometry of the final returned region.

    Regression: Reject final normalization when no returned final measure exists.
    """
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

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.
    plotter : callable
        Public plotting function selected for this case's geometry or metric family.
    record : type[BoxRunMetrics] | type[ComponentRunMetrics]
        Box or component metric record class used to construct the controlled history.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The requested root does not exist yet. The export creates it and its nested folders,
    including the option-sensitivity exports.

    Regression: Batch identifiers and option names escaping the requested export directory.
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
    """Build two iterations with analytically specified metric histories.

    Parameters
    ----------
    record : type[BoxRunMetrics] | type[ComponentRunMetrics]
        Box or component metric record class used to construct the controlled history.

    Returns
    -------
    BoxRunMetrics
        Two iterations with analytically specified metric histories.

    Notes
    -----
    The first iteration explores and the second consolidates. Distinct series make rendering and
    cleanup paths observable.
    """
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
    """A later collated render failure also closes successful individual call figures.

    Parameters
    ----------
    plotter : callable
        Public plotting function selected for this case's geometry or metric family.
    record : type[BoxRunMetrics] | type[ComponentRunMetrics]
        Box or component metric record class used to construct the controlled history.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Failure cleanup must cover all figures created by the batch while preserving preexisting
    figures.

    Regression: Close earlier batch figures after later failure while preserving caller figures.
    """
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
    """Return the caption below the axes of a batch figure.

    Parameters
    ----------
    figure : Figure
        Figure drawn by a batch plotting function.

    Returns
    -------
    str
        Caption text, or an empty string without a caption.
    """
    return figure.get_supxlabel()


def test_clipped_growth_rate_is_marked_in_the_sensitivity_view() -> None:
    """A requested growth rate that the optimizer clipped is named in the sensitivity view.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The run "high" requests 0.3 but records 0.2 as its first exploration growth rate, the
    executed rate after clipping. Without the mark, the runs beyond the clip value form an
    unexplained plateau. A run that executes its requested rate gets no mark.

    Regression: Prevent clipped growth rates from showing as an unexplained plateau, and
    prevent a clipping mark for runs that were not clipped.
    """
    _, box, _ = _metric_fixture()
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


def test_start_peak_stays_visible_above_an_axis_break() -> None:
    """A start peak far above the settled history is shown in a panel above an axis break.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The run starts at 30, overshoots to 50 in its second iteration, and then stays near 1.
    The history axis ends below 30 so that the settled history stays readable; the peak
    panel above the break must still contain both peaks, and the caption gives the largest
    value.

    Regression: Prevent a limited history axis from hiding a value.
    """
    count = 12
    measure = np.ones(count)
    measure[0] = 30.0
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
    """The axis-break caption writes a peak that rounds to 1000 as a whole number.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The run of :func:`test_start_peak_stays_visible_above_an_axis_break` overshoots to 999.7
    instead of 50. Three significant digits round 999.7 to 1000, which the ``g`` format
    writes as ``1.00e+03``. The caption must read "largest 1000".

    Regression: e notation for ``999.5 <= |v| < 1000``, which the old whole-number test of the
    caption number missed, because it tested the value before rounding (decision P20.1).
    """
    count = 12
    measure = np.ones(count)
    measure[0] = 30.0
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
    """The box-versus-component comparison ends with one named row per run.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The history views end in one crowded point per run; the final-value view lists the box
    runs first and then the component runs, with their default labels.

    Regression: Prevent the final-value view from losing a run or its name.
    """
    _, box, component = _metric_fixture()
    figures = plot_sso_comparison_box_component_metrics((box,), (component, component))
    assert len(figures) == 9
    labels = [label.get_text() for label in figures[-1].axes[0].get_yticklabels()]
    assert labels == ["box 1", "component 1", "component 2"]


def test_infinite_total_evaluations_keep_the_comparison_views_drawable() -> None:
    """An infinite total evaluation count leaves the comparison count axes finite.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The box run of :func:`_metric_fixture` ends at an infinite cumulative evaluation count,
    beside the component run with 9 evaluations. Only finite counts set the evaluation axes:
    the ``ComparisonFinal`` axis ends at 1.12 times 9, and the
    ``EvaluationsPurityNormalizedMeasure`` axis counts in units, not in thousands. Without a
    finite total, the ``ComparisonFinal`` axis keeps the range 0 to 1.

    Regression: ``ValueError("Axis limits cannot be NaN or Inf")`` from ``ComparisonFinal``
    for an infinite total beside a finite one, and a "(thousands)" unit that an infinite
    count selects.
    """
    _, box, component = _metric_fixture()
    unavailable = replace(box, cumulative_evaluations=np.array([4.0, np.inf]))
    figures = plot_sso_comparison_box_component_metrics((unavailable,), (component,))
    assert len(figures) == 9
    np.testing.assert_allclose(figures[-1].axes[2].get_xlim(), (0.0, 1.12 * 9.0))
    assert figures[-2].axes[-1].get_xlabel() == "total evaluations"
    alone = plot_sso_comparison_box_component_metrics((unavailable,), ())
    np.testing.assert_allclose(alone[-1].axes[2].get_xlim(), (0.0, 1.0))


def test_comparison_of_runs_without_iterations_has_no_figures() -> None:
    """Runs without a retained iteration give no comparison view, after validation.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The box run of :func:`_metric_fixture` loses its nine per-iteration series, so no run
    has an iteration to draw. The comparison then returns no figure and no warning. A
    second box label for one run is still rejected, because validation comes first.
    ``warnings.catch_warnings`` restores the warning filters after the check.

    Regression: eight empty figures and an "identical low and high xlims" warning for runs
    without evidence, or validation skipped for such runs (decision P20.2).
    """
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
    """A cost view of equal costs and a sensitivity view without an isolated run are omitted.

    Parameters
    ----------
    tmp_path : Path
        Temporary export root from pytest.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both runs have 9 evaluations, so the cost plane would hold one column of points; the
    final-value view shows the same ranking. The second run changes ``gain`` together with
    ``other``, so no run shows the effect of ``gain`` alone.

    Regression: Prevent figures that look like results but cannot carry one.
    """
    _, box, _ = _metric_fixture()
    cases = (
        BatchCase("base", "", {"gain": 1}),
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
    """Box and component runs are drawn in separate panels once more than four runs exist.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Three box runs and two component runs make five histories. The measure view then draws
    the box histories in its upper panel and the component histories in its lower one, so
    no axes holds runs of both methods; each panel shows the other method only as an unlabeled
    grey range band.

    Regression: Prevent many crossing histories of both methods from sharing one panel.
    """
    _, box, component = _metric_fixture()
    measure_view = plot_sso_comparison_box_component_metrics((box,) * 3, (component,) * 2)[0]
    box_axes, component_axes = measure_view.axes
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
    """One-column comparison views are 3.4 inches wide with 9-point text; other widths fail.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    One column of a two-column paper is about 3.4 inches wide. A one-column view is drawn
    at that width, so its 9-point tick labels print at 9 points. An unknown print width is
    rejected.

    A batch of 50 runs gives row names that the full width draws at 6.6 points; at one
    column no text may fall below 7 points.

    Regression: Prevent a one-column view from keeping the full width, which shrinks its
    text below the paper text when it is printed in one column, from drawing the row names
    of a large batch below 7 points, and prevent an unknown width from being ignored.
    """
    _, box, component = _metric_fixture()
    figures = plot_sso_comparison_box_component_metrics((box,), (component,), column="single")
    for figure in figures:
        assert figure.get_figwidth() == pytest.approx(3.4)
        tick_label = figure.axes[0].yaxis.get_major_ticks()[0].label1
        assert tick_label.get_fontsize() == pytest.approx(9.0)
    many = tuple(BatchCase(f"run_{index}", "", {"gain": index}) for index in range(50))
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
    assert min(sizes) >= 7.0 - 1e-9
    with pytest.raises(ValueError, match="column"):
        plot_sso_comparison_box_component_metrics(
            (box,),
            (component,),
            column="half",  # type: ignore[arg-type]
        )


def _saved_names(folder: Path) -> set[str]:
    """Return the saved PNG files below a folder as relative POSIX paths.

    Parameters
    ----------
    folder : Path
        Export root of one batch plot call.

    Returns
    -------
    set[str]
        Relative paths such as ``"PerformanceComparisonFinal.png"``.
    """
    return {path.relative_to(folder).as_posix() for path in folder.rglob("*.png")}


def test_plot_families_select_the_drawn_views(tmp_path: Path) -> None:
    """Only the selected figure families are drawn, and an unknown family is an error.

    Parameters
    ----------
    tmp_path : Path
        Temporary export root from pytest.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both runs have 9 evaluations, so the comparison family holds the evaluation and the
    final-value views. The variant changes ``growth`` alone, so the sensitivity family holds
    one view. The single-run views are pyplot figures, so a selection without them opens none.

    Regression: A family that is drawn when it is not selected.
    """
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
    """A run without retained history draws nothing and is named in the caption.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The run ``empty`` retained no iteration, so its series is unavailable. The comparison
    views draw the run ``full`` alone: the final-value view has one row, and no legend entry
    or row names ``empty``. The caption names the left-out run.

    Regression: A ``ValueError`` for a run that kept no history, or a silent omission.
    """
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
    """The sensitivity axis says whether it shows declared or executed option values.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    ``minimum_purity_reset`` is a field of the box options record, so executed options hold
    it, and the axis ends with "(executed)". Without executed options and with precomputed
    metrics, which hold no options, the values are the declared ones. The option
    ``growth_rate`` is avoided, because the fixture metrics would mark it as clipped.

    Regression: An axis that hides which values it shows.
    """
    _, box, _ = _metric_fixture()
    cases = (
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
    """Nonfinite total evaluations draw nothing and leave finite evaluation axes.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The series functions mark an infinite or NaN cumulative evaluation count as unavailable,
    so the plots must draw the run without that count. With one finite run (9 evaluations),
    the total-evaluation axes of the final-value and sensitivity views end at 1.1 and 1.15
    times 9. Without a finite total, they keep their default ranges, 0 to 1 and 0 to 1.15.

    Regression: ``ValueError("Axis limits cannot be NaN or Inf")`` from the final-value or
    sensitivity view for a run whose evaluation count is unavailable.
    """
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
    """Two runs with equal total evaluations and equal last measure are both non-dominated.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A run is dominated when another run has at least its last measure for no more
    evaluations, one of them strictly. The runs ``a`` and ``b`` tie exactly, so neither
    dominates the other, and both dominate the five other runs. With more than six runs, the
    evaluation view keeps an item color and a legend entry "<ID> (non-dominated)" for each
    non-dominated run.

    Regression: Only the first of two exactly tied runs is shown as non-dominated.
    """
    _, box, _ = _metric_fixture()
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
    """A started rate close to, but not at, the requested rate loses its line and gets a mark.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The run ``high`` requests the growth rate 0.3 and starts at ``0.3 * (1 - 1e-7)``. This
    relative difference lies between the two tolerances used before (``1e-9`` for the
    clipping marks, ``1e-5`` for the line). One tolerance now decides both: the caption
    marks the clipped start, and the axis label says "before clipping", which the line rule
    sets when no line joins a clipped run.

    Regression: A run that is marked as clipped but keeps its line, so the label and the
    caption disagree.
    """
    _, box, _ = _metric_fixture()
    near = replace(box, growth_rate=np.array([0.3 * (1.0 - 1e-7), 0.05]))
    cases = (
        BatchCase("base", "base", {"growth_rate": 0.1}),
        BatchCase("high", "base", {"growth_rate": 0.3}),
    )
    (figure,) = plot_batch_box_metrics(cases, (box, near), plot_families=("sensitivity",))
    assert "clipped rate" in _caption_text(figure)
    assert figure.axes[-1].get_xlabel().endswith("(declared, before clipping)")


def test_end_labels_keep_case_ids_that_contain_parentheses() -> None:
    """The end labels of the comparison views name each run by its full case ID.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The case IDs contain ``" ("``, and some end in a role suffix themselves, such as
    ``variant (reference)`` for a run that is not the reference. The legend labels add the role
    suffix ``" (reference)"`` to the reference run. Each end label is the full case ID followed
    by the degree sign, because the last sample purity of :func:`_metric_fixture` is 0.8,
    below 1.

    Regression: The end labels cut a case ID at its first ``" ("``, or removed a role suffix
    that belongs to the case ID, so they read ``base`` and ``variant``.
    """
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
        assert {reference_id + r"$^{\circ}$", other_id + r"$^{\circ}$"} <= texts
