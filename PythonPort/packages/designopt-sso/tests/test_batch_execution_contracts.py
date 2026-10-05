"""Test batch exports and differences between sampled and returned geometry measures.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

from designopt.sso import (
    BatchCase,
    Box,
    BoxRunMetrics,
    ComponentOptimizationResult,
    ComponentRunMetrics,
    ComponentSsoOptions,
    DesignEvaluation,
    OptimizationPhase,
    PlanarRegion,
    plot_batch_box_metrics,
    plot_batch_component_metrics,
    plot_component_evolution,
)
from designopt.sso.batch import batch_sso_stochastic_analysis
from designopt.sso.batch_plotting import _sensitivity_figures
from designopt.sso.models import ComponentIterationRecord


@pytest.fixture(autouse=True)
def restore_owned_figures() -> Iterator[None]:
    """Close only figures created by this controlled operation.

    This test fixture controls figure state around each test. Its cleanup after the test is
    teardown.
    """
    previous = set(plt.get_fignums())
    try:
        yield
    finally:
        for number in set(plt.get_fignums()) - previous:
            plt.close(number)


def metrics(final_measure: float | None = None) -> dict[str, Any]:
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


def test_invalid_later_case_options_fail_before_factory_with_case_identity() -> None:
    """Validate all options and identify the invalid case before model evaluation."""

    class ControlledEvaluator:
        """Provide the required model interface without allowing expensive execution."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Fail if invalid options reach model work."""
            raise AssertionError(f"unexpected model rows {len(samples)}")

    def unexpected_factory(case: BatchCase) -> ControlledEvaluator:
        """Fail if later invalid options allow any case construction."""
        raise AssertionError(f"unexpected factory for {case.id}")

    cases = (
        BatchCase("case-good", "", {"maximum_iterations": 0}),
        BatchCase("case-bad", "", {"number_samples": 0}),
    )
    with pytest.raises(ValueError, match=r"(?s)number_samples.*case-bad"):
        batch_sso_stochastic_analysis(
            cases,
            ControlledEvaluator(),
            [0.5],
            [0],
            [1],
            evaluator_factory=unexpected_factory,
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
    """Unsafe logical IDs cannot create files beside the requested directory."""
    parent = tmp_path / "parent"
    parent.mkdir()
    root = parent / "requested"
    cases = (
        BatchCase("../escaped", "../escaped", {"../gain": 1}),
        BatchCase("../../other", "../escaped", {"../gain": 2}),
    )
    values = record(**metrics())
    plotter(cases, (values, values), save_folder=root)
    outputs = list(parent.rglob("*.png"))
    assert outputs
    assert all(path.resolve().is_relative_to(root.resolve()) for path in outputs)
    assert not (parent / "escaped").exists()
    assert not (tmp_path / "other").exists()


def test_final_measure_is_an_explicit_denominator() -> None:
    """A returned measure of 5 differs from the last sampled measure of 20."""
    cases = (BatchCase("base", "", {}),)
    box = BoxRunMetrics(**metrics(final_measure=5.0))
    component = ComponentRunMetrics(**metrics())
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
            (ComponentRunMetrics(**metrics()),),
            box_result=BoxRunMetrics(**metrics()),
            box_measure_stage="final_returned",
        )


def evolution_result() -> ComponentOptimizationResult:
    """Build retained one-dimensional geometry with only an independent label mask."""
    region = PlanarRegion(Box([0], [1])).generated([[0.2], [0.8]])
    record = ComponentIterationRecord(
        phase=OptimizationPhase.CONSOLIDATION,
        growth_rate=None,
        number_evaluated_samples=2,
        number_good_designs=1,
        number_physically_feasible_designs=2,
        number_acceptable_and_useful_designs=1,
        number_acceptable_designs=1,
        number_useful_designs=2,
        measure_before_trim=1,
        measure_after_trim=0.6,
        purity=0.5,
        evaluated_samples=np.array([[0.2], [0.8]]),
        is_acceptable=np.array([True, False]),
        candidate_regions_before_trim=(region,),
        candidate_regions_after_trim=(region,),
    )
    return ComponentOptimizationResult(
        initial_design=Box([0.2], [0.8]),
        design_space=Box([0], [1]),
        options=ComponentSsoOptions(),
        initial_rng_state={},
        iterations=(record,),
        candidate_regions=(region,),
        component_indices=(np.array([0]),),
    )


def test_evolution_exports_each_iteration_from_an_extension_free_basename(tmp_path: Path) -> None:
    """Read each requested format at its iteration path after hidden rendering.

    The export boundary adds the selected suffix once to the iteration basename.
    A caller-owned figure remains usable when exported figures are closed.
    """
    caller, caller_axes = plt.subplots()
    caller_line = caller_axes.plot([0, 1], [2, 3])[0]

    def hide_figure(figure: Figure) -> None:
        """Keep the exported figure hidden through formatting and saving."""
        figure.set_visible(False)

    figures = plot_component_evolution(
        evolution_result(),
        save_folder=tmp_path,
        save_options={"formats": ("png", "svg")},
        figure_formatter=hide_figure,
        close_after_saving=True,
    )
    image = plt.imread(tmp_path / "Component0" / "Iteration0.png")
    assert image.size > 0
    assert "<svg" in (tmp_path / "Component0" / "Iteration0.svg").read_text(encoding="utf-8")
    assert all(not figure.get_visible() for figure in figures)
    assert all(not plt.fignum_exists(figure.number) for figure in figures)
    assert plt.fignum_exists(caller.number)
    np.testing.assert_allclose(caller_line.get_ydata(), [2, 3], atol=1e-12)


def test_evolution_consumes_independent_acceptable_mask() -> None:
    """Retained samples and their independent mask display both literal coordinates."""
    result = evolution_result()
    figures = plot_component_evolution(
        result, acceptable_points_color="#13579b", unacceptable_points_color="#eca864"
    )
    offsets = [
        np.asarray(artist.get_offsets())
        for figure in figures
        for axes in figure.axes
        for artist in axes.collections
        if hasattr(artist, "get_offsets")
    ]
    coordinates = np.concatenate([values[:, 0] for values in offsets if values.size])
    np.testing.assert_allclose(np.sort(coordinates), [0.2, 0.8], atol=1e-12)
    classified: dict[float, np.ndarray] = {}
    for figure in figures:
        for axes in figure.axes:
            for artist in axes.collections:
                if hasattr(artist, "get_offsets") and artist.get_offsets().size:
                    colors = artist.get_facecolors()
                    for index, point in enumerate(artist.get_offsets()):
                        classified[float(point[0])] = colors[0 if len(colors) == 1 else index]
    np.testing.assert_allclose(classified[0.2], to_rgba("#13579b"), atol=1e-12)
    np.testing.assert_allclose(classified[0.8], to_rgba("#eca864"), atol=1e-12)


def test_evolution_missing_evidence_fails_before_figures() -> None:
    """The default policy never creates partial graphics from missing requested evidence."""
    result = evolution_result()
    result = replace(result, iterations=(replace(result.iterations[0], is_acceptable=None),))
    previous = set(plt.get_fignums())
    with pytest.raises(ValueError, match="missing retained evidence"):
        plot_component_evolution(result)
    assert set(plt.get_fignums()) == previous


def test_evolution_partial_policy_reports_missing_evidence() -> None:
    """An explicit partial request warns and renders the available candidate geometry."""
    result = evolution_result()
    result = replace(result, iterations=(replace(result.iterations[0], evaluated_samples=None),))
    with pytest.warns(UserWarning, match="missing retained evidence"):
        figures = plot_component_evolution(result, missing_evidence_policy="partial")
    assert any(axes.has_data() for figure in figures for axes in figure.axes)
    intervals = [
        line.get_xdata() for figure in figures for axes in figure.axes for line in axes.lines
    ]
    assert any(
        np.shape(values) == (2,) and np.allclose(values, [0.2, 0.8], atol=1e-12)
        for values in intervals
    )


def test_evolution_renderer_failure_closes_owned_figures_and_preserves_caller() -> None:
    """A caller-supplied formatter failure releases new resources while caller graphics remain
    usable.
    """
    caller, axes = plt.subplots()
    axes.plot([0, 1], [2, 3])
    previous = set(plt.get_fignums())

    def failed_formatter(figure: Figure) -> None:
        """Fail after rendering to exercise exception cleanup."""
        del figure
        raise RuntimeError("controlled formatter failure")

    with pytest.raises(RuntimeError, match="controlled formatter failure"):
        plot_component_evolution(evolution_result(), figure_formatter=failed_formatter)
    assert set(plt.get_fignums()) == previous
    assert plt.fignum_exists(caller.number)
    np.testing.assert_allclose(axes.lines[0].get_ydata(), [2, 3], atol=1e-12)


def test_heterogeneous_options_select_all_and_individual_numeric_sensitivity() -> None:
    """Unrelated extra fields appear in all-case sensitivity but exclude individual comparisons."""
    cases = (
        BatchCase("base", "", {"gain": 1}),
        BatchCase("change", "base", {"gain": 2}),
        BatchCase("extra", "base", {"gain": 3, "other": 7}),
        BatchCase("missing", "base", {"other": 9}),
    )
    data = BoxRunMetrics(**metrics())
    figures = _sensitivity_figures(
        cases,
        (data,) * len(cases),
        measure=lambda item: float(item.measure_before_trim[-1]),
        measure_label="measure",
        save_folder=None,
        close_after_saving=False,
        save_options={},
        all_options={},
        individual_options={},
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
