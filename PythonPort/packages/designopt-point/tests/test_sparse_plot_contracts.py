"""Check plotted origins, merits, and iteration coordinates from histories that omit intermediate
iterations.

Literal records retain distinct iteration numbers and actual starting points.
Curve evaluation must use the saved objective and constraint-penalty settings at the recorded
origin.
Unbounded coordinates use finite display spans. Population transitions use explicit starting
populations.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Iterator
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.quiver import Quiver

from designopt.point.plotting import (
    AnimationController,
    PlotResult,
    ProgressStyleOptions,
    plot_objective_value_progress_2d,
    plot_point_gradient_progress,
    plot_point_line_search_progress,
    plot_point_optimization_results,
    plot_population_progress,
    plot_results,
)
from designopt.point.problem import OptimizationProblem
from designopt.point.results import (
    EvaluationCounts,
    GradientIteration,
    LineSearchIteration,
    LineSearchResult,
    OptimizationResult,
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
)


@pytest.fixture(autouse=True)
def owned_figures() -> Iterator[None]:
    """Release only figures created by the current test.

    This pytest fixture supplies test setup and cleanup.
    Its cleanup closes new figures even when a test fails, while preserving figures that existed
    before it. This cleanup after a test is fixture teardown.
    """
    existing = set(plt.get_fignums())
    try:
        yield
    finally:
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)


def _sparse_result() -> OptimizationResult:
    """Build literal quarter-sphere steps with three retained iteration identifiers."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1), [2.0, 1.0], [-3.0, -3.0], [3.0, 3.0]
    )
    final_search = LineSearchResult(
        step_size=0.25,
        converged=True,
        iterations=(
            LineSearchIteration(
                iteration=1,
                search_type="Backtracking",
                step_size=0.25,
                point=np.array([0.375, 0.1875]),
                objective=0.17578125,
                working_interval=(0.0, 0.25),
            ),
        ),
    )
    records = tuple(
        GradientIteration(
            iteration=iteration,
            starting_point=np.array(start),
            point=np.array(end),
            objective_value=value,
            gradient=np.array(start) * 2.0,
            search_direction=-np.array(start),
            step_size=0.25,
            line_search=final_search if iteration == 6 else None,
        )
        for iteration, start, end, value in (
            (1, [2.0, 1.0], [1.5, 0.75], 2.8125),
            (3, [1.0, 0.5], [0.75, 0.375], 0.703125),
            (6, [0.5, 0.25], [0.375, 0.1875], 0.17578125),
        )
    )
    return OptimizationResult(
        problem=problem,
        point=records[-1].point,
        objective_value=0.17578125,
        status=OptimizationStatus.MAX_ITERATIONS,
        success=False,
        message="Recorded controlled transitions",
        n_iterations=6,
        counts=EvaluationCounts(),
        initial_point=np.array([2.0, 1.0]),
        initial_objective_value=5.0,
        history=records,
    )


@pytest.mark.parametrize("plotter", [plot_results, plot_point_optimization_results])
def test_sparse_dashboard_uses_recorded_iteration_coordinates(plotter: object) -> None:
    """History panels use retained iteration coordinates [0,1,3,6]."""
    plotted = plotter(_sparse_result())
    np.testing.assert_allclose(plotted.axes[0].lines[0].get_xdata(), [0, 1, 3, 6], atol=1e-12)


def test_gradient_arrows_start_at_actual_sparse_step_origin() -> None:
    """The sixth step starts at [.5,.25], independently of retained step three."""
    plotted = plot_point_gradient_progress(_sparse_result(), show_contour=False)
    arrows = [artist for artist in plotted.axes[0].collections if isinstance(artist, Quiver)]
    assert arrows
    for arrow in arrows:
        np.testing.assert_allclose(arrow.get_offsets(), [[0.5, 0.25]], atol=1e-12)


def test_line_curve_uses_saved_merit_at_actual_sparse_origin() -> None:
    """Alpha zero evaluates the recorded start under the retained objective and constraint-penalty
    settings.

    Step size zero must evaluate the retained merit callback at the actual starting point.
    """
    result = replace(
        _sparse_result(), merit_function=lambda points: 3.0 * np.sum(points**2, axis=1)
    )
    plotted = plot_point_line_search_progress(
        result, style_options=ProgressStyleOptions(line_search_curve={"gid": "controlled-merit"})
    )
    curve = next(line for line in plotted.axes[0].lines if line.get_gid() == "controlled-merit")
    assert curve.get_xdata()[0] == pytest.approx(0.0, abs=1e-12)
    assert curve.get_ydata()[0] == pytest.approx(0.9375, abs=1e-12)


def test_unbounded_progress_arrows_have_finite_vertices() -> None:
    """Static and animated arrows use finite display spans."""
    result = _sparse_result()
    unbounded = OptimizationProblem.from_bounds(
        result.problem.objective, [2.0, 1.0], [-np.inf, -np.inf], [np.inf, np.inf]
    )
    result = replace(result, problem=unbounded)
    for animate in (False, True):
        plotted = plot_objective_value_progress_2d(
            result,
            show_contour=False,
            animate=animate,
            style_options=ProgressStyleOptions(direction_arrow={"gid": "finite-step"}),
        )
        if isinstance(plotted, AnimationController):
            plotted.set_frame(3)
        plotted.figure.canvas.draw()
        arrows = [
            patch
            for axis in plotted.figure.axes
            for patch in axis.patches
            if patch.get_gid() == "finite-step"
        ]
        assert arrows
        assert any(patch.get_visible() for patch in arrows)
        for patch in arrows:
            assert np.all(np.isfinite(patch.get_path().vertices))


def test_sparse_population_uses_explicit_pre_step_population() -> None:
    """Current-population markers show the actual generation-five coordinates.

    History storage can omit the preceding generation, so the record carries its own starting
    population.
    """
    base = _sparse_result()
    record = PopulationIteration(
        iteration=6,
        point=np.array([0.0, 0.0]),
        objective_value=0.0,
        starting_population=np.array([[1.0, 2.0], [3.0, 4.0]]),
        population=np.array([[0.0, 0.0], [1.0, 1.0]]),
        population_objectives=np.array([0.0, 2.0]),
    )
    result = PopulationOptimizationResult(
        **{name: getattr(base, name) for name in base.__dataclass_fields__ if name != "history"},
        history=(record,),
        initial_population=np.array([[2.0, 1.0], [1.0, 2.0]]),
        initial_population_objectives=np.array([5.0, 5.0]),
        final_population=record.population,
        final_population_objectives=record.population_objectives,
    )
    plotted = plot_population_progress(
        result,
        stage="none",
        show_contour=False,
        style_options=ProgressStyleOptions(current_population={"gid": "controlled-start"}),
    )
    artist = next(
        item for item in plotted.axes[0].collections if item.get_gid() == "controlled-start"
    )
    np.testing.assert_allclose(artist.get_offsets(), [[2.0, 1.0], [4.0, 3.0]], atol=1e-12)
    empty = replace(result, history=(), n_iterations=0)
    initial = plot_population_progress(empty, show_contour=False, animate=True)
    assert isinstance(initial, PlotResult)
    assert any(
        np.allclose(item.get_offsets(), empty.initial_population)
        for item in initial.axes[0].collections
    )
