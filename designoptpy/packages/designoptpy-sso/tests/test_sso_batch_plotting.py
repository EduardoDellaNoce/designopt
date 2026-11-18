# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test batch metric comparison plots and their file exports.

Comparison plots draw each case's metric history. Sensitivity plots draw a final metric against
one numeric option that changes between cases. Exports write files below the requested folder
only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.sso import BatchCase, BoxRunMetrics, ComponentRunMetrics, OptimizationPhase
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
        include_run_views=False,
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
    saving would fill the pyplot figure list. ``include_run_views=False`` must still return
    the cross-run figures, and pyplot must register none of them.

    Regression: Prevent the cross-run-only mode from opening pyplot figures or returning
    nothing.
    """
    cases, box, _ = _metric_fixture()
    before = set(plt.get_fignums())
    figures = plot_batch_box_metrics(cases, (box, box), include_run_views=False)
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
        figures = plot_batch_box_metrics(cases, (box, box), include_run_views=False)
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
