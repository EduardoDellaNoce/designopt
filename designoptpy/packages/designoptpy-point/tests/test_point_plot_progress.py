# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check objective, gradient, line-search, and constraint progress plots against
recorded traces.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NoReturn

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure
from matplotlib.patches import ArrowStyle, FancyArrowPatch
from matplotlib.path import Path as DrawingPath
from matplotlib.quiver import Quiver
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.random import default_rng
from numpy.testing import assert_allclose
from numpy.typing import NDArray
from point_plot_assertions import assert_projected_vector, assert_xy_data, contour_vertices
from point_plot_fixtures import (
    constrained_trace_result,
    gradient_trace_result,
    single_step_result,
    sparse_gradient_result,
    two_step_result,
)

from designoptpy.core.arrays import FloatArray
from designoptpy.core.plotting.style import LEGEND_SPACING
from designoptpy.point import (
    ApproximateWolfeOptions,
    DifferentialEvolutionOptions,
    EvaluationOptions,
    GeneticAlgorithmOptions,
    LocalOptions,
    ParetoSearchOptions,
    SlpOptions,
    StrongWolfeOptions,
    approximate_wolfe_search,
    differential_evolution,
    genetic_algorithm,
    pareto_search,
    sequential_linear_programming,
    steepest_descent,
    strong_wolfe_search,
)
from designoptpy.point.plotting import (
    AnimationController,
    AnimationOptions,
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    SliderOptions,
    objective_landscape,
    plot_constraint_optimization_progress,
    plot_line_search,
    plot_objective_value_progress_nd,
    plot_point_gradient_progress,
    plot_point_line_search_progress,
    plot_point_multiobjective_optimization_results,
    plot_point_optimization_contour_2d,
    plot_point_optimization_results,
    plot_population_progress,
    plot_wolfe_conditions,
)
from designoptpy.point.problem import (
    Bounds,
    ConstraintValues,
    NonlinearConstraints,
    OptimizationProblem,
)
from designoptpy.point.results import (
    ConstrainedIteration,
    EvaluationCounts,
    GradientIteration,
    IterationRecord,
    LineSearchIteration,
    LineSearchResult,
    OptimizationResult,
    OptimizationStatus,
)


def _bounded_problem(
    objective: Callable[[FloatArray], FloatArray] | None = None,
    constraints: NonlinearConstraints | None = None,
) -> OptimizationProblem:
    """Return a one-variable problem on [-2, 2] that starts at 0; the default objective is x**2."""
    return OptimizationProblem.from_bounds(
        objective or (lambda points: points[:, 0] ** 2),
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
    )


def _mixed_constraint_result(dimension: int) -> OptimizationResult:
    """Return an ordinary record at iteration 1 and constrained records at iterations 5 and 9."""
    result = single_step_result(dimension)
    return replace(
        result,
        history=(
            IterationRecord(iteration=1, point=np.full(dimension, 0.7), objective_value=49.0),
            ConstrainedIteration(
                iteration=5,
                point=np.full(dimension, 0.5),
                objective_value=25.0,
                constraints=ConstraintValues(np.array([[0.2]]), np.empty((1, 0))),
            ),
            ConstrainedIteration(
                iteration=9,
                point=np.full(dimension, 0.25),
                objective_value=6.25,
                constraints=ConstraintValues(np.array([[-0.1]]), np.empty((1, 0))),
            ),
        ),
        n_iterations=9,
    )


def _line_trace_result(
    search: LineSearchResult, point: list[float], value: float
) -> OptimizationResult:
    """Return a sparse result with one step from (1, 0) along (-1, 0) that carries ``search``."""
    base = sparse_gradient_result()
    record = GradientIteration(
        iteration=6,
        starting_point=np.array([1.0, 0.0]),
        point=np.array(point),
        objective_value=value,
        gradient=np.array([2.0, 0.0]),
        search_direction=np.array([-1.0, 0.0]),
        step_size=search.step_size,
        line_search=search,
    )
    return replace(base, point=record.point, objective_value=value, history=(record,))


def test_scalar_contour_progress_gradient_and_line_search_surfaces() -> None:
    """Scalar plotters keep trajectories, contours, and line-search curves on recorded data."""
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.25) ** 2 + (points[:, 1] + 0.1) ** 2,
        [0.8, 0.8],
        [-1.0, -1.0],
        [1.0, 1.0],
    )
    result = steepest_descent(problem, options=LocalOptions(max_iterations=2))
    styles = ProgressStyleOptions(
        path={"gid": "trajectory"},
        objective_line={"gid": "objective"},
        line_search_curve={"gid": "trial-curve"},
    )
    dashboard = plot_point_optimization_results(result, show_surface=False, style_options=styles)
    assert_xy_data(dashboard.axes, "trajectory", result.point_history)
    contour = plot_point_optimization_contour_2d(
        problem.objective,
        problem.bounds,
        contour_levels=(0.25,),
        grid_relative_step_size=0.02,
        show_colorbar=False,
    )
    vertices = contour_vertices(contour.axes)
    assert all(
        artist.colorbar is None
        for axis in contour.axes
        for artist in axis.collections
        if isinstance(artist, QuadContourSet)
    )
    # For grid spacing 0.04, linear contour interpolation has quadratic error no greater than
    # 0.0008.
    assert_allclose(
        (vertices[:, 0] - 0.25) ** 2 + (vertices[:, 1] + 0.1) ** 2, 0.25, atol=1e-3, rtol=0.0
    )
    plotted = plot_objective_value_progress_nd(
        result, show_contour=False, style_options=styles, animate=False
    )
    assert_xy_data(plotted.axes, "trajectory", result.point_history)
    assert_xy_data(
        plotted.axes,
        "objective",
        np.column_stack(
            ([0, *(record.iteration for record in result.history)], result.objective_history)
        ),
    )
    gradient = plot_point_gradient_progress(
        result, show_contour=False, style_options=styles, animate=False
    )
    assert_xy_data(gradient.axes, "trajectory", result.point_history)
    line_search = plot_point_line_search_progress(result, style_options=styles, animate=False)
    curves = [
        line for axis in line_search.axes for line in axis.lines if line.get_gid() == "trial-curve"
    ]
    assert curves
    record = result.history[-1]
    for curve in curves:
        alpha = np.asarray(curve.get_xdata())
        assert alpha.size > 0
        points = record.starting_point + alpha[:, None] * record.search_direction
        assert_allclose(
            curve.get_ydata(),
            (points[:, 0] - 0.25) ** 2 + (points[:, 1] + 0.1) ** 2,
            atol=1e-10,
            rtol=1e-9,
        )


def test_constrained_population_and_multiobjective_surfaces() -> None:
    """Constraint, population, and Pareto views draw the data of their own history types."""

    constrained_problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.8) ** 2,
        np.array([0.5]),
        np.array([0.0]),
        np.array([1.0]),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, [0]] - 0.75),
    )
    constrained = sequential_linear_programming(
        constrained_problem,
        options=SlpOptions(max_iterations=2),
    )
    constraint_plot = plot_constraint_optimization_progress(constrained, animate=False)
    objectives = constrained.objective_history[1:]
    assert any(
        np.asarray(line.get_ydata()).shape == objectives.shape
        and np.allclose(line.get_ydata(), objectives, atol=1e-12)
        for axis in constraint_plot.axes
        for line in axis.lines
    )

    population_problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        np.array([0.5, 0.5]),
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
    )
    population = genetic_algorithm(
        population_problem,
        options=GeneticAlgorithmOptions(
            max_iterations=2,
            population_size=6,
            rng=default_rng(61),
        ),
    )
    styles = ProgressStyleOptions(
        current_population={"gid": "current"}, next_population={"gid": "next"}
    )
    static = plot_population_progress(
        population, show_contour=False, style_options=styles, animate=False
    )
    assert_xy_data(static.axes, "current", population.history[-2].population)
    assert_xy_data(static.axes, "next", population.final_population)
    animation = plot_population_progress(
        population, animate=True, show_contour=False, style_options=styles
    )
    animation.set_frame(0)
    assert_xy_data(animation.figure.axes, "current", population.initial_population)
    assert_xy_data(animation.figure.axes, "next", population.history[0].population)
    animation.figure.canvas.draw()

    pareto_problem = OptimizationProblem.from_bounds(
        lambda points: np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2)),
        np.array([[0.0], [1.0]]),
        np.array([0.0]),
        np.array([1.0]),
    )
    pareto = pareto_search(
        pareto_problem,
        options=ParetoSearchOptions(
            max_iterations=1,
            population_size=6,
            rng=default_rng(62),
        ),
    )
    multiobjective = plot_point_multiobjective_optimization_results(
        pareto,
        style_options=ProgressStyleOptions(
            objective_line={"gid": "front"}, optimum_candidate={"gid": "designs"}
        ),
    )
    order = np.argsort(pareto.pareto_objectives[:, 0])
    assert_xy_data(multiobjective.axes, "front", pareto.pareto_objectives[order])
    assert_xy_data(
        multiobjective.axes,
        "designs",
        np.column_stack((pareto.pareto_designs[:, 0], pareto.pareto_objectives[:, 0])),
    )


def test_objective_progress_builds_pairwise_axes_without_contours() -> None:
    """Objective progress draws each coordinate pair and the history from iteration 0."""

    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        np.array([0.5, -0.5, 0.25]),
        -np.ones(3),
        np.ones(3),
    )
    result = differential_evolution(
        problem,
        options=DifferentialEvolutionOptions(
            max_iterations=1,
            population_size=4,
            rng=default_rng(51),
        ),
    )
    plotted = plot_objective_value_progress_nd(
        result,
        show_contour=False,
        include_legend=False,
        variable_names=("length", "width", "height"),
        style_options=ProgressStyleOptions(
            path={"gid": "trajectory"}, objective_line={"gid": "objective"}
        ),
        animate=False,
    )
    names = ("length", "width", "height")
    for first, second in ((0, 1), (0, 2), (1, 2)):
        axes = [
            axis
            for axis in plotted.axes
            if (axis.get_xlabel(), axis.get_ylabel()) == (names[first], names[second])
        ]
        assert axes
        assert_xy_data(axes, "trajectory", result.point_history[:, [first, second]])
    assert_xy_data(plotted.axes, "objective", np.column_stack(([0, 1], result.objective_history)))
    two_dimensional = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        np.array([0.5, -0.5]),
        -np.ones(2),
        np.ones(2),
    )
    two_result = differential_evolution(
        two_dimensional,
        options=DifferentialEvolutionOptions(
            max_iterations=1,
            population_size=4,
            rng=default_rng(52),
        ),
    )
    two_plot = plot_objective_value_progress_nd(
        two_result,
        show_contour=False,
        style_options=ProgressStyleOptions(
            path={"gid": "trajectory"}, objective_line={"gid": "objective"}
        ),
        animate=False,
    )
    assert_xy_data(two_plot.axes, "trajectory", two_result.point_history)
    assert_xy_data(
        two_plot.axes, "objective", np.column_stack(([0, 1], two_result.objective_history))
    )


@pytest.mark.filterwarnings("error:constrained_layout not applied")
def test_objective_progress_accepts_11_variables() -> None:
    """All 55 projections and the objective history fit without overlapping labels."""
    plotted = plot_objective_value_progress_nd(
        gradient_trace_result(11), contour_resolution=5, animate=False
    )
    assert not isinstance(plotted, AnimationController)
    try:
        plotted.figure.canvas.draw()
        assert len(plotted.axes) == 56
        boxes = []
        for axis in plotted.axes:
            box = axis.get_tightbbox()
            assert box is not None
            boxes.append(box)
        assert not any(first.overlaps(second) for first, second in combinations(boxes, 2))
    finally:
        plt.close(plotted.figure)


def test_single_column_objective_progress_stacks_its_panels() -> None:
    """A single-column objective progress is 3.4 inches wide with the history below the path."""
    plotted = plot_objective_value_progress_nd(
        gradient_trace_result(), column="single", contour_resolution=5, animate=False
    )
    assert not isinstance(plotted, AnimationController)
    try:
        assert plotted.figure.get_size_inches()[0] == pytest.approx(3.4)
        path_box, history_box = (axis.get_position() for axis in plotted.axes)
        assert history_box.y1 < path_box.y0
    finally:
        plt.close(plotted.figure)


def test_objective_progress_exposes_axis_arrow_renderer_and_animation_policies() -> None:
    """Style, arrow, and animation options keep trajectory data and hide disabled arrows."""

    result = gradient_trace_result()
    plotted = plot_objective_value_progress_nd(
        result,
        show_contour=False,
        include_legend=False,
        arrow_scale=0.05,
        line_type="stairs",
        style_options=ProgressStyleOptions(
            path={"color": "magenta", "gid": "trajectory"},
            direction_arrow={"color": "cyan", "gid": "step"},
        ),
        animate=False,
    )
    assert not isinstance(plotted, AnimationController)
    assert not isinstance(plotted, AnimationController)
    assert any(line.get_color() == "magenta" for axis in plotted.axes for line in axis.lines)
    assert any(line.get_drawstyle() == "steps-post" for line in plotted.axes[-1].lines)

    assert_xy_data(plotted.axes, "trajectory", [[0.8, 0.8], [0.5, 0.5], [0.2, 0.2]])
    arrows = [patch for axis in plotted.axes for patch in axis.patches if patch.get_gid() == "step"]
    assert arrows
    for arrow in arrows:
        assert arrow.get_visible()
        assert_allclose(arrow.get_facecolor(), to_rgba("cyan"), atol=1e-12)
    larger = plot_objective_value_progress_nd(
        result,
        show_contour=False,
        include_legend=False,
        arrow_scale=0.1,
        style_options=ProgressStyleOptions(direction_arrow={"gid": "step"}),
        animate=False,
    )
    larger_arrows = [
        patch for axis in larger.axes for patch in axis.patches if patch.get_gid() == "step"
    ]
    assert larger_arrows
    normal = np.array([1.0, -1.0]) / np.sqrt(2.0)
    small_width = np.ptp(arrows[0].get_path().vertices @ normal)
    large_width = np.ptp(larger_arrows[0].get_path().vertices @ normal)
    assert small_width > 0.0
    # Arrow width scales with arrow_scale, so 0.1 gives twice the width of 0.05.
    assert (large_width / small_width) == pytest.approx(2.0, abs=1e-9)

    animated = plot_objective_value_progress_nd(
        result,
        show_contour=False,
        include_arrow=False,
        include_legend=False,
        style_options=ProgressStyleOptions(
            path={"gid": "trajectory"}, direction_arrow={"gid": "step"}
        ),
        animation_options=AnimationOptions(
            slider=SliderOptions(initial_frame=0), selected_frames=(0, 2)
        ),
    )
    assert isinstance(animated, AnimationController)
    assert isinstance(animated, AnimationController)
    assert animated.current_frame == 0
    assert_xy_data(animated.figure.axes, "trajectory", [[0.8, 0.8]])
    assert not any(
        patch.get_gid() == "step" for axis in animated.figure.axes for patch in axis.patches
    )
    animated.set_frame(2)
    assert_xy_data(animated.figure.axes, "trajectory", [[0.8, 0.8], [0.5, 0.5], [0.2, 0.2]])
    assert not any(
        patch.get_gid() == "step" for axis in animated.figure.axes for patch in axis.patches
    )
    assert animated.current_frame == 2
    animated.figure.canvas.draw()


def test_line_search_animation_frames_keep_the_ring_and_dot_key() -> None:
    """An animated line search changes frames with its overlaid ring-and-dot legend key."""
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.25) ** 2 + (points[:, 1] + 0.1) ** 2,
        [0.8, 0.8],
        [-1.0, -1.0],
        [1.0, 1.0],
    )
    result = steepest_descent(problem, options=LocalOptions(max_iterations=1))
    animated = plot_point_line_search_progress(result, animate=True)
    try:
        assert isinstance(animated, AnimationController)
        animated.set_frame(0)
        animated.set_frame(animated.frame_count - 1)
        animated.figure.canvas.draw()
    finally:
        plt.close(animated.figure)


def test_stem_history_hides_future_segments() -> None:
    """A stem animation frame shows no segment of a later iteration."""
    result = two_step_result(
        OptimizationProblem(
            lambda x: np.sum(x * x, axis=1), [[0.0, 0.0]], Bounds([0.0, 0.0], [1.0, 1.0])
        )
    )
    controller = plot_objective_value_progress_nd(
        result, show_contour=False, line_type="stem", animate=True
    )
    assert isinstance(controller, AnimationController)
    controller.set_frame(0)
    histories = [
        artist
        for axis in controller.figure.axes
        for artist in axis.collections
        if isinstance(artist, LineCollection)
    ]
    assert histories
    for collection in histories:
        for segment in collection.get_segments():
            assert np.all(segment[:, 0] <= 0.0)


def test_path_style_keeps_a_list_markevery_as_marker_positions() -> None:
    """A list ``markevery`` style marks those positions and differs from a (start, step) tuple."""
    result = two_step_result(
        OptimizationProblem(
            lambda x: np.sum(x * x, axis=1), [[0.0, 0.0]], Bounds([0.0, 0.0], [1.0, 1.0])
        )
    )
    styles = ProgressStyleOptions(path={"gid": "path", "marker": "o", "markevery": [1]})
    assert styles != ProgressStyleOptions(path={"gid": "path", "marker": "o", "markevery": (1,)})
    plot = plot_objective_value_progress_nd(
        result, show_contour=False, style_options=styles, animate=False
    )
    plot.figure.canvas.draw()
    paths = [line for axis in plot.axes for line in axis.lines if line.get_gid() == "path"]
    assert paths
    assert all(line.get_markevery() == [1] for line in paths)


def test_sparse_objective_animation_reveals_recorded_iteration_prefixes() -> None:
    """Sparse objective animation plots stored iteration numbers, not frame indices."""
    plotted = plot_objective_value_progress_nd(
        sparse_gradient_result(),
        show_contour=False,
        animate=True,
        style_options=ProgressStyleOptions(objective_line={"gid": "objective"}),
    )
    assert isinstance(plotted, AnimationController)
    plotted.set_frame(2)
    assert_xy_data(plotted.figure.axes, "objective", [[0.0, 5.0], [1.0, 2.8125], [3.0, 0.703125]])
    plotted.set_frame(3)
    assert_xy_data(
        plotted.figure.axes,
        "objective",
        [[0.0, 5.0], [1.0, 2.8125], [3.0, 0.703125], [6.0, 0.17578125]],
    )


def test_unbounded_progress_arrows_have_finite_vertices() -> None:
    """Static and animated arrows have finite vertices when the bounds are infinite."""
    result = sparse_gradient_result()
    unbounded = OptimizationProblem.from_bounds(
        result.problem.objective, [2.0, 1.0], [-np.inf, -np.inf], [np.inf, np.inf]
    )
    result = replace(result, problem=unbounded)
    for animate in (False, True):
        plotted = plot_objective_value_progress_nd(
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


def test_selected_pairs_and_panel_budget_bound_objective_work() -> None:
    """Selected pairs and a panel budget limit contour work to the drawn projection."""
    from designoptpy.point.plotting import plot_objective_value_progress_nd

    rows = 0

    def objective(points: FloatArray) -> FloatArray:
        """Count the evaluated rows and return the sum of squares of each row."""
        nonlocal rows
        rows += points.shape[0]
        return np.sum(points**2, axis=1)

    result = two_step_result(
        OptimizationProblem(objective, [[0.0, 0.0, 0.0]], Bounds([0.0] * 3, [1.0] * 3))
    )
    plot_objective_value_progress_nd(
        result, selected_pairs=((0, 2), (1, 2)), panel_budget=2, contour_resolution=4, animate=False
    )
    # One drawn contour at resolution 4 evaluates 4**2 rows.
    assert rows == 16


def test_panel_budget_selects_one_projection_for_high_dimensional_progress() -> None:
    """A two-panel budget for 34 variables keeps the objective history panel."""
    plotted = plot_objective_value_progress_nd(
        single_step_result(34), show_contour=False, panel_budget=2, animate=False
    )
    assert isinstance(plotted, PlotResult)
    # One projection uses one panel; the objective panel keeps iterations 0 and 5.
    np.testing.assert_allclose(plotted.axes[-1].lines[0].get_xdata(), [0, 5], atol=1e-12)
    np.testing.assert_allclose(plotted.axes[-1].lines[0].get_ydata(), [8.5, 2.125], atol=1e-12)


def test_history_only_panel_budget_performs_no_objective_queries() -> None:
    """A history-only panel budget draws recorded values without objective calls."""

    def forbidden(points: FloatArray) -> NoReturn:
        """Fail the test if the history-only view calls the objective."""
        raise AssertionError("history-only display must not query the objective")

    result = single_step_result(34)
    plotted = plot_objective_value_progress_nd(
        replace(result, problem=replace(result.problem, objective=forbidden)),
        panel_budget=1,
        animate=False,
    )
    assert isinstance(plotted, PlotResult)
    np.testing.assert_allclose(plotted.axes[0].lines[0].get_ydata(), [8.5, 2.125], atol=1e-12)


@pytest.mark.parametrize("resolution,error", [(True, TypeError), (2.5, TypeError), (1, ValueError)])
def test_contour_background_rejects_invalid_resolution(
    resolution: bool | float, error: type[Exception]
) -> None:
    """Non-integer and too-small contour resolutions raise errors."""
    with pytest.raises(error, match="contour_resolution"):
        plot_objective_value_progress_nd(single_step_result(2), contour_resolution=resolution)


# A zero imaginary part or an object dtype must not hide a complex value.
@pytest.mark.parametrize("object_array", [False, True])
@pytest.mark.parametrize("imaginary", [0.0, 1.0])
@pytest.mark.parametrize("direct", [False, True])
def test_contour_boundaries_reject_original_complex_values(
    object_array: bool, imaginary: float, direct: bool
) -> None:
    """Complex objective values raise instead of being cast to real contour values."""

    def objective(points: FloatArray) -> NDArray[np.complex128] | NDArray[np.object_]:
        """Return the sum of squares in the requested complex representation."""
        return np.asarray(
            np.sum(points**2, axis=1) + imaginary * 1j, dtype=object if object_array else complex
        )

    result = single_step_result(2)
    with pytest.raises(ValueError, match="objective"):
        if direct:
            plot_point_optimization_contour_2d(
                objective, result.problem.bounds, grid_relative_step_size=0.5
            )
        else:
            plot_objective_value_progress_nd(
                replace(result, problem=replace(result.problem, objective=objective)),
                contour_resolution=3,
                animate=False,
            )


def test_high_level_plot_options_style_save_and_close_locally() -> None:
    """Plot options style the lines, save the figure, and close it after saving."""

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([1.0]),
        np.array([-2.0]),
        np.array([2.0]),
    )
    result = steepest_descent(problem, options=LocalOptions(max_iterations=1))
    with TemporaryDirectory() as folder:
        plotted = plot_objective_value_progress_nd(
            result,
            plot_options=PlotOptions(
                save_path=folder,
                close_after_saving=True,
                line_options={"color": "tab:red", "linewidth": 3.0},
                axes_options={"title": "Progress"},
                show_grid="minor",
            ),
        )
        assert Path(folder, "objective_progress.png").is_file()
        assert plotted.axes[0].lines[0].get_color() == "tab:red"
        assert not plt.fignum_exists(plotted.figure.number)


def test_plot_export_replaces_a_file_and_keeps_it_after_a_failed_export() -> None:
    """A save path replaces an existing image; a failed export keeps the previous bytes."""

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([1.0]),
        np.array([-2.0]),
        np.array([2.0]),
    )
    result = steepest_descent(problem, options=LocalOptions(max_iterations=1))

    class FailingPngInfo:
        """Fail inside the PNG writer, after it has opened its file and written the header."""

        @property
        def chunks(self) -> list[tuple[bytes, bytes, bool]]:
            """Raise the fixture failure when the writer reads the text chunks."""
            raise RuntimeError("fixture_png_writer_failure")

    with TemporaryDirectory() as folder:
        target = Path(folder, "objective_progress.png")
        target.write_bytes(b"previous image")
        with pytest.raises(RuntimeError, match="fixture_png_writer_failure"):
            plot_objective_value_progress_nd(
                result,
                plot_options=PlotOptions(
                    save_path=target,
                    close_after_saving=True,
                    save_options={"pil_kwargs": {"pnginfo": FailingPngInfo()}},
                ),
            )
        assert target.read_bytes() == b"previous image"
        # No temporary file remains next to the destination.
        assert list(Path(folder).iterdir()) == [target]
        plot_objective_value_progress_nd(
            result, plot_options=PlotOptions(save_path=target, close_after_saving=True)
        )
        assert target.read_bytes().startswith(b"\x89PNG")


def test_nested_save_options_reach_the_png_writer() -> None:
    """A nested ``pil_kwargs`` save option reaches the Portable Network Graphics writer."""

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([1.0]),
        np.array([-2.0]),
        np.array([2.0]),
    )
    result = steepest_descent(problem, options=LocalOptions(max_iterations=1))
    with TemporaryDirectory() as folder:
        target = Path(folder, "objective_progress.png")
        plot_objective_value_progress_nd(
            result,
            plot_options=PlotOptions(
                save_path=target,
                close_after_saving=True,
                # PlotOptions stores nested mappings read-only; the writer copies a plain dict.
                save_options={"pil_kwargs": {"compress_level": 1}},
            ),
        )
        assert target.read_bytes().startswith(b"\x89PNG")


def _gradient_arrow_parts(axis: Axes) -> tuple[FancyArrowPatch, FancyArrowPatch]:
    """Return the shaft (the headless "-" patch) and the head of the arrow tagged "gradient"."""
    parts = [
        patch
        for patch in axis.patches
        if patch.get_gid() == "gradient" and isinstance(patch, FancyArrowPatch)
    ]
    shafts = [part for part in parts if isinstance(part.get_arrowstyle(), ArrowStyle.Curve)]
    heads = [part for part in parts if part not in shafts]
    assert len(shafts) == 1 and len(heads) == 1, "missing gradient shaft or head"
    return shafts[0], heads[0]


def test_gradient_progress_layout_identifies_the_local_panel() -> None:
    """The path label points to the left panel by default and the upper panel when stacked."""
    result = sparse_gradient_result()
    side_by_side = plot_point_gradient_progress(result, show_contour=False, animate=False)
    local, path = side_by_side.axes
    assert local.get_position().x1 < path.get_position().x0
    assert any("left panel" in text.get_text() for text in path.texts)

    stacked = plot_point_gradient_progress(
        result, layout="vertical", show_contour=False, animate=False
    )
    local, path = stacked.axes
    assert local.get_position().y0 > path.get_position().y1
    assert any("upper panel" in text.get_text() for text in path.texts)

    with pytest.raises(ValueError, match="layout"):
        plot_point_gradient_progress(result, layout="diagonal")


def test_gradient_progress_keeps_the_third_axis_label_inside_the_figure() -> None:
    """The right edge of a static side-by-side figure must not clip the third axis label."""
    plot = plot_point_gradient_progress(gradient_trace_result(3), animate=False)
    plot.figure.canvas.draw()
    path = plot.axes[1]
    assert isinstance(path, Axes3D)
    assert path.zaxis.label.get_window_extent().x1 <= plot.figure.bbox.x1


def test_gradient_arrows_start_at_actual_sparse_step_origin() -> None:
    """Sparse gradient arrows start at the recorded step origin (0.5, 0.25)."""
    plotted = plot_point_gradient_progress(
        sparse_gradient_result(),
        show_contour=False,
        style_options=ProgressStyleOptions(gradient_arrow={"gid": "gradient"}),
        animate=False,
    )
    plotted.figure.canvas.draw()
    axis = plotted.axes[0]
    shaft, _ = _gradient_arrow_parts(axis)
    # A retained step stores its own start, because its predecessor can be absent. The automatic
    # scale draws the gradient (1, 0.5) as long as the step, 0.125 * (1, 0.5).
    shaft_vertices = shaft.get_path().vertices
    assert_allclose(shaft_vertices[[0, -1]], [[0.5, 0.25], [0.625, 0.3125]], atol=1e-9)
    directions = [artist for artist in axis.collections if isinstance(artist, Quiver)]
    assert len(directions) == 1
    assert_allclose(directions[0].get_offsets(), [[0.5, 0.25]], atol=1e-12)


@pytest.mark.parametrize(
    ("gradient", "arrow_scale", "arrow_options"),
    [
        ((1.0, 0.5), 3e-3, {"mutation_aspect": 1.0}),
        ((1.0, 0.5), 3e-3, {"mutation_aspect": 2.0}),
        ((0.5, np.sqrt(3.0) / 2.0), 2.5e-3, {"mutation_aspect": 0.5, "joinstyle": "miter"}),
        ((np.sqrt(3.0) / 2.0, 0.5), 2.5e-3, {"mutation_aspect": 0.25, "arrowstyle": "]->"}),
    ],
)
def test_gradient_arrow_head_stays_within_a_short_vector(
    gradient: tuple[float, float], arrow_scale: float, arrow_options: dict[str, object]
) -> None:
    """The head of a short gradient arrow shrinks, and its outline stays ahead of the origin."""
    result = sparse_gradient_result()
    *earlier, last = result.history
    result = replace(result, history=(*earlier, replace(last, gradient=np.array(gradient))))
    plotted = plot_point_gradient_progress(
        result,
        arrow_scale=arrow_scale,
        show_contour=False,
        style_options=ProgressStyleOptions(gradient_arrow={"gid": "gradient", **arrow_options}),
        animate=False,
    )
    plotted.figure.canvas.draw()
    axis = plotted.axes[0]
    # An arrow style option applies to the shaft too, so find the head as the part added last.
    head = [patch for patch in axis.patches if patch.get_gid() == "gradient"][-1]
    assert isinstance(head, FancyArrowPatch)
    origin = np.array([0.5, 0.25])
    origin, tip = axis.transData.transform([origin, origin + arrow_scale * np.array(gradient)])
    length = float(np.hypot(*(tip - origin)))
    # The vector is a few pixels long: shorter than the full head, longer than its outline.
    assert 0.0 < head.get_mutation_scale() < 14.0
    # Agg, the test renderer, ends the outline half a line width from the path, or a miter tip
    # at most (line width in pixels) half line widths from its vertex.
    width = head.get_linewidth() * plotted.figure.dpi / 72.0
    outline = 0.5 * width * (width if arrow_options.get("joinstyle") == "miter" else 1.0)
    path = head.get_path()
    # Position of each drawn head vertex along the vector, in pixels from the origin.
    vertices = axis.transData.transform(path.vertices[path.codes != DrawingPath.CLOSEPOLY])
    along = (vertices - origin) @ (tip - origin) / length
    assert np.all(along >= outline - 1e-6)


def test_gradient_progress_supports_spatial_vectors_and_slider_updates() -> None:
    """Three-dimensional gradient progress keeps the third coordinate of paths and vectors."""

    template = gradient_trace_result(3)
    initial = np.array([0.8, 0.6, -0.4])
    first = np.array([0.5, 0.1, -0.2])
    second = np.array([0.2, -0.1, 0.3])
    history = (
        replace(
            template.history[0],
            starting_point=initial,
            point=first,
            objective_value=0.30,
            gradient=2.0 * initial,
            search_direction=2.0 * (first - initial),
        ),
        replace(
            template.history[1],
            starting_point=first,
            point=second,
            objective_value=0.14,
            gradient=2.0 * first,
            search_direction=2.0 * (second - first),
        ),
    )
    result = replace(
        template,
        problem=replace(template.problem, initial_design=initial),
        initial_point=initial,
        initial_objective_value=1.16,
        point=second,
        objective_value=0.14,
        history=history,
    )
    animated = plot_point_gradient_progress(
        result,
        arrow_scale=0.1,
        show_contour=False,
        style_options=ProgressStyleOptions(
            path={"gid": "trajectory"},
            gradient_arrow={"gid": "gradient"},
            search_direction_arrow={"gid": "search"},
        ),
        animation_options=AnimationOptions(slider=SliderOptions(initial_frame=0)),
    )
    assert isinstance(animated, AnimationController)
    assert isinstance(animated, AnimationController)
    spatial_axes = [axis for axis in animated.figure.axes if isinstance(axis, Axes3D)]
    assert spatial_axes
    animated.set_frame(1)
    assert animated.current_frame == 1
    expected = np.array([[0.8, 0.6, -0.4], [0.5, 0.1, -0.2], [0.2, -0.1, 0.3]])
    paths = [
        np.column_stack(line.get_data_3d())
        for axis in spatial_axes
        for line in axis.lines
        if line.get_gid() == "trajectory"
    ]
    assert any(
        points.shape == expected.shape and np.allclose(points, expected, atol=1e-12)
        for points in paths
    )
    animated.figure.canvas.draw()
    vector_axes = [
        axis
        for axis in spatial_axes
        if any(artist.get_gid() == "gradient" for artist in axis.get_children())
    ]
    assert vector_axes
    for axis in vector_axes:
        # Frame 1 draws the second step: gradient 2 * first and direction
        # 2 * (second - first), both scaled by arrow_scale 0.1.
        assert_projected_vector(axis, "gradient", [0.5, 0.1, -0.2], [0.1, 0.02, -0.04])
        assert_projected_vector(axis, "search", [0.5, 0.1, -0.2], [-0.06, -0.04, 0.1])


def test_line_curve_uses_saved_merit_at_actual_sparse_origin() -> None:
    """The line curve at step 0 evaluates the saved merit at the recorded step origin."""
    base = sparse_gradient_result()
    result = replace(
        base,
        problem=replace(base.problem, objective=lambda points: points**2),
        evaluation_options=EvaluationOptions(
            scalarizer=lambda values: 3.0 * np.sum(values, axis=1)
        ),
    )
    plotted = plot_point_line_search_progress(
        result,
        style_options=ProgressStyleOptions(line_search_curve={"gid": "controlled-merit"}),
        animate=False,
    )
    curve = next(line for line in plotted.axes[0].lines if line.get_gid() == "controlled-merit")
    assert curve.get_xdata()[0] == pytest.approx(0.0, abs=1e-12)
    # At (0.5, 0.25), 3 * (x**2 + y**2) gives 0.9375, not the recorded sum 0.3125.
    assert curve.get_ydata()[0] == pytest.approx(0.9375, abs=1e-12)


@pytest.mark.parametrize("search_type", ["backtracking", "Armijo"])
@pytest.mark.parametrize("animate", [False, True])
def test_line_trials_keep_backtracking_and_sectioning_geometry(
    search_type: str, animate: bool
) -> None:
    """Bracketing, backtracking, sectioning, and returned-step markers keep their own data."""
    search = LineSearchResult(
        step_size=0.125,
        converged=True,
        iterations=(
            LineSearchIteration(
                iteration=0,
                search_type="bracketing",
                step_size=0.0,
                point=np.array([1.0, 0.0]),
                objective=1.0,
                working_interval=(0.0, 1.0),
            ),
            LineSearchIteration(
                iteration=1,
                search_type=search_type,
                step_size=0.5,
                point=np.array([0.5, 0.0]),
                objective=0.25,
                working_interval=(0.0, 1.0),
            ),
            LineSearchIteration(
                iteration=2,
                search_type="sectioning",
                step_size=0.25,
                point=np.array([0.75, 0.0]),
                objective=0.5625,
                working_interval=(0.0, 0.5),
            ),
        ),
    )
    plotted = plot_point_line_search_progress(
        _line_trace_result(search, [0.875, 0.0], 0.765625),
        plot_objective_value_along_line=False,
        animate=animate,
        style_options=ProgressStyleOptions(
            bracketing_point={"gid": "bracket"},
            backtracking_point={"gid": "backtrack"},
            sectioning_point={"gid": "section"},
            accepted_point={"gid": "returned"},
        ),
    )
    if animate:
        assert isinstance(plotted, AnimationController)
        plotted.set_frame(2)
    assert_xy_data(plotted.figure.axes, "bracket", [[0.0, 1.0]])
    assert_xy_data(plotted.figure.axes, "backtrack", [[0.5, 0.25]])
    assert_xy_data(plotted.figure.axes, "section", [[0.25, 0.5625]])
    # The returned step 0.125 differs from every stored trial.
    assert_xy_data(plotted.figure.axes, "returned", [[0.125, 0.765625]])


@pytest.mark.parametrize("animate", [False, True])
def test_failed_line_search_keeps_zero_return_and_rejected_trial(animate: bool) -> None:
    """A failed search marks the zero-step fallback apart from the rejected positive trial."""
    search = LineSearchResult(
        step_size=0.0,
        converged=False,
        iterations=(
            LineSearchIteration(
                iteration=0,
                search_type="backtracking",
                step_size=0.0,
                point=np.array([1.0, 0.0]),
                objective=1.0,
                working_interval=(0.0, 1.0),
            ),
            LineSearchIteration(
                iteration=1,
                search_type="backtracking",
                step_size=0.5,
                point=np.array([0.5, 0.0]),
                # This trial merit exceeds the Armijo bound 1 - 0.3 * 0.5 * 2 = 0.7.
                objective=0.75,
                working_interval=(0.0, 1.0),
            ),
        ),
    )
    result = _line_trace_result(search, [1.0, 0.0], 1.0)
    result = replace(
        result,
        problem=replace(
            result.problem,
            objective=lambda points: (
                points[:, 0] ** 2
                + 8.0 * points[:, 0] ** 2 * (1.0 - points[:, 0]) ** 2
                + points[:, 1] ** 2
            ),
        ),
    )
    plotted = plot_point_line_search_progress(
        result,
        plot_objective_value_along_line=False,
        animate=animate,
        style_options=ProgressStyleOptions(
            backtracking_point={"gid": "rejected"},
            accepted_point={"gid": "fallback"},
        ),
    )
    if animate:
        assert isinstance(plotted, AnimationController)
        plotted.set_frame(1)
    assert_xy_data(plotted.figure.axes, "fallback", [[0.0, 1.0]])
    assert_xy_data(plotted.figure.axes, "rejected", [[0.5, 0.75]])


@pytest.mark.parametrize("animate", [False, True])
def test_failed_search_keeps_a_tiny_rejected_trial_separate_from_zero(animate: bool) -> None:
    """A tiny rejected step stays a trial marker and does not merge into the zero step."""
    search = LineSearchResult(
        step_size=0.0,
        converged=False,
        iterations=(
            LineSearchIteration(
                iteration=0,
                search_type="backtracking-initial",
                step_size=0.0,
                point=np.array([1.0, 0.0]),
                objective=1.0,
                working_interval=(0.0, 1.0),
            ),
            LineSearchIteration(
                iteration=1,
                search_type="backtracking",
                step_size=1e-15,
                point=np.array([0.999999999999999, 0.0]),
                objective=2.0,
                working_interval=(0.0, 1.0),
            ),
        ),
    )
    base = _line_trace_result(search, [1.0, 0.0], 1.0)
    result = replace(
        base,
        problem=replace(
            base.problem, objective=lambda points: np.where(points[:, 0] < 1.0, 2.0, 1.0)
        ),
        evaluation_options=EvaluationOptions(),
    )
    plotted = plot_point_line_search_progress(
        result,
        plot_objective_value_along_line=False,
        animate=animate,
        style_options=ProgressStyleOptions(
            backtracking_point={"gid": "tiny-rejected"},
            accepted_point={"gid": "initial-fallback"},
        ),
    )
    if animate:
        assert isinstance(plotted, AnimationController)
        plotted.set_frame(1)
    assert_xy_data(plotted.figure.axes, "initial-fallback", [[0.0, 1.0]])
    trial_data = [
        np.asarray(artist.get_offsets())
        for axis in plotted.figure.axes
        for artist in axis.collections
        if artist.get_gid() == "tiny-rejected"
    ]
    assert trial_data
    # Relative tolerance preserves the supplied tiny multiplier without treating zero as equal.
    np.testing.assert_allclose(np.vstack(trial_data), [[1e-15, 2.0]], rtol=1e-9, atol=0.0)


def test_rejected_line_trial_remains_distinct_from_accepted_incumbent() -> None:
    """A rejected line trial keeps its own marker apart from the zero-step incumbent."""
    problem = _bounded_problem()
    search = LineSearchResult(
        step_size=0.0,
        converged=False,
        iterations=(
            LineSearchIteration(
                iteration=1,
                search_type="backtracking",
                step_size=0.5,
                point=np.array([0.5]),
                objective=2.0,
                working_interval=(0.0, 1.0),
            ),
        ),
    )
    result = OptimizationResult(
        problem=problem,
        point=np.array([0.0]),
        objective_value=1.0,
        initial_point=np.array([0.0]),
        initial_objective_value=1.0,
        status=OptimizationStatus.NO_FEASIBLE_STEP,
        success=False,
        message="controlled trace",
        n_iterations=1,
        counts=EvaluationCounts(),
        history=(
            GradientIteration(
                iteration=1,
                point=np.array([0.0]),
                objective_value=1.0,
                starting_point=np.array([0.0]),
                gradient=np.array([-1.0]),
                search_direction=np.array([1.0]),
                step_size=0.0,
                line_search=search,
            ),
        ),
    )
    plot = plot_point_line_search_progress(
        result,
        plot_objective_value_along_line=False,
        style_options=ProgressStyleOptions(
            accepted_point={"gid": "incumbent"},
            sectioning_point={"gid": "trial"},
        ),
        animate=False,
    )
    collections = {artist.get_gid(): artist for artist in plot.axes[0].collections}
    np.testing.assert_allclose(collections["incumbent"].get_offsets(), [[0.0, 1.0]], atol=1e-12)
    np.testing.assert_allclose(collections["trial"].get_offsets(), [[0.5, 2.0]], atol=1e-12)


def test_animated_line_search_reveals_populated_markers() -> None:
    """The last line-search frame shows every populated marker and the accepted step."""
    from designoptpy.point.methods.steepest_descent import steepest_descent
    from designoptpy.point.options import LocalOptions
    from designoptpy.point.plotting import plot_point_line_search_progress

    problem = OptimizationProblem(
        lambda points: np.sum((points - 0.5) ** 2, axis=1),
        [[0.0, 0.0]],
        Bounds([0.0, 0.0], [1.0, 1.0]),
    )
    result = steepest_descent(problem, options=LocalOptions(max_iterations=1))
    controller = plot_point_line_search_progress(
        result,
        pause_between_frames=False,
        plot_objective_value_along_line=False,
        style_options=ProgressStyleOptions(accepted_point={"gid": "accepted-trial"}),
    )
    assert isinstance(controller, AnimationController)
    controller.set_frame(controller.frame_count - 1)
    populated = [
        artist
        for axis in controller.figure.axes
        for artist in axis.collections
        if len(artist.get_offsets())
    ]
    assert populated
    assert all(artist.get_visible() for artist in populated)
    trace = result.history[-1].line_search.iterations
    accepted = trace[-1]
    assert_xy_data(
        controller.figure.axes, "accepted-trial", [[accepted.step_size, accepted.objective]]
    )


def test_wolfe_plot_scales_the_armijo_limit_before_classifying_a_trial() -> None:
    """A large step can miss Armijo when the limit per unit step rounds to zero."""
    search = strong_wolfe_search(
        lambda x: float(1e-18 * np.expm1(-1e-302 * x[0])),
        [0.0],
        [1.0],
        1e307,
        trial_gradient=lambda x: -1e-320 * np.exp(-1e-302 * x),
        options=StrongWolfeOptions(initial_step=1e307, max_iterations=1),
    )
    plot = plot_wolfe_conditions(search)
    try:
        top, _ = plot.axes
        assert any(line.get_label() == "Fail" for line in top.lines)
        limit = next(line for line in top.lines if line.get_linestyle() == "--")
        assert_allclose(
            np.asarray(limit.get_ydata(), dtype=float)[-1], -1e-320 * 1e307 * 1e-4, atol=0
        )
    finally:
        plt.close(plot.figure)


def test_wolfe_plot_checks_only_the_displayed_limit() -> None:
    """A large unused Armijo limit must not hide a valid approximate Wolfe decision."""
    search = approximate_wolfe_search(
        lambda x: float(1 - 1e5 * (1 - np.exp(-x[0]))),
        [0.0],
        [1.0],
        1e307,
        trial_gradient=lambda x: -1e5 * np.exp(-x),
        options=ApproximateWolfeOptions(initial_step=1e307),
    )
    assert search.acceptance_condition == "approximate-wolfe"
    plot = plot_wolfe_conditions(search)
    try:
        plot.figure.canvas.draw()
    finally:
        plt.close(plot.figure)


def test_wolfe_plot_rejects_an_unsafe_tick_range_before_rendering() -> None:
    """Finite trial slopes can overflow the span of the rounded tick positions."""
    search = strong_wolfe_search(
        lambda x: float(3e307 * (x[0] - 1) ** 2),
        [0.0],
        [1.0],
        1.0,
        trial_gradient=lambda x: 6e307 * (x - 1),
    )
    with pytest.raises(ValueError, match="1e307"):
        plot_wolfe_conditions(search)


def test_wolfe_plot_distinguishes_bound_acceptance_from_a_slope_pass() -> None:
    """The first bound can stop the search even when the slope stays negative and steep."""
    search = strong_wolfe_search(
        lambda x: float(-x[0]),
        [0.0],
        [1.0],
        np.inf,
        trial_gradient=lambda x: -np.ones_like(x),
        bounds=Bounds(np.array([0.0]), np.array([1.0])),
    )
    plot = plot_wolfe_conditions(search)
    try:
        for axis, verdict in zip(plot.axes, ("Pass", "Fail"), strict=True):
            markers = {line.get_label(): np.asarray(line.get_xydata()) for line in axis.lines}
            assert_allclose(markers[verdict], [[1.0, -1.0]])
            assert_allclose(markers["Accepted"], markers[verdict])
    finally:
        plt.close(plot.figure)
    with pytest.raises(ValueError, match="retained"):
        plot_wolfe_conditions(replace(search, iterations=()))


def test_line_search_converts_unavailable_objectives_and_exposes_trace_options() -> None:
    """Unavailable line-search objective values plot as NaN, and curve styles apply."""

    result = gradient_trace_result(unavailable_objective=True)
    basic = plot_line_search(result, 0)
    assert any(
        np.allclose(line.get_xdata(), [0.0, 0.5], atol=1e-12)
        and np.allclose(line.get_ydata(), [1.28, np.nan], atol=1e-12, equal_nan=True)
        for line in basic.axes[0].lines
        if len(line.get_xdata()) == 2
    )

    plotted = plot_point_line_search_progress(
        result,
        0,
        plot_objective_value_along_line=True,
        objective_value_along_line_discretization=8,
        pause_between_frames=False,
        style_options=ProgressStyleOptions(
            line_search_curve={"color": "magenta", "gid": "curve"},
            accepted_point={"marker": "s"},
        ),
        animate=False,
    )
    assert not isinstance(plotted, AnimationController)
    assert not isinstance(plotted, AnimationController)
    curves = [line for line in plotted.axes[0].lines if line.get_gid() == "curve"]
    assert curves
    alpha = np.linspace(0.0, 0.5, 8)
    assert_xy_data(plotted.axes, "curve", np.column_stack((alpha, 2.0 * (0.8 - 0.6 * alpha) ** 2)))
    assert all(line.get_color() == "magenta" for line in curves)


def test_line_search_progress_rejects_a_single_point_discretization() -> None:
    """A line-curve discretization of one point raises ValueError."""
    with pytest.raises(ValueError, match="objective_value_along_line_discretization"):
        plot_point_line_search_progress(
            gradient_trace_result(), objective_value_along_line_discretization=1
        )


def test_constraint_progress_plots_boundaries_path_and_animation_state() -> None:
    """Constraint progress draws boundaries, path prefixes, and histories from iteration 0."""

    result = constrained_trace_result()
    styles = ProgressStyleOptions(
        path={"gid": "trajectory"},
        objective_line={"gid": "objective"},
        violation_history={"gid": "violation"},
        inequality_constraint={"gid": "inequality", "colors": "purple", "linewidths": 1.75},
        equality_constraint={"gid": "equality", "colors": "orange", "linewidths": 2.5},
    )
    static = plot_constraint_optimization_progress(
        result,
        optimization_method="Contract method",
        contour_resolution=8,
        show_contour=False,
        style_options=styles,
        plot_options=PlotOptions(legend_options={"loc": "upper right"}),
    )
    assert not isinstance(static, AnimationController)
    assert not isinstance(static, AnimationController)
    assert_xy_data(static.axes, "trajectory", [[0.8, 0.8], [0.5, 0.4], [0.2, 0.2]])
    # The boundaries are x + y = 0.75 (inequality) and x - y = 0 (equality). The
    # start (0.8, 0.8) has the inequality residual 0.85 and the equality residual 0.
    assert_xy_data(static.axes, "objective", [[0.0, 1.28], [1.0, 0.41], [2.0, 0.08]])
    # The largest violation of the residuals 0.15 (inequality) and 0.1 (equality) is 0.15.
    assert_xy_data(static.axes, "violation", [[0.0, 0.85], [1.0, 0.15], [2.0, 0.0]])
    records_only = plot_constraint_optimization_progress(
        result,
        show_contour=False,
        evaluate_start_constraints=False,
        style_options=styles,
        animate=False,
    )
    assert_xy_data(records_only.axes, "violation", [[1.0, 0.15], [2.0, 0.0]])
    inequality_vertices = contour_vertices(static.axes, "inequality")
    equality_vertices = contour_vertices(static.axes, "equality")
    assert_allclose(np.sum(inequality_vertices, axis=1), 0.75, atol=1e-12)
    assert_allclose(equality_vertices[:, 0] - equality_vertices[:, 1], 0.0, atol=1e-12)
    boundary_labels = {
        artist.get_label()
        for axis in static.axes
        for artist in axis.collections
        if isinstance(artist, QuadContourSet)
    }
    assert {"inequality boundary 1", "equality boundary 1"} <= boundary_labels
    legend = static.axes[0].get_legend()
    assert legend is not None
    assert {"inequality boundary", "equality boundary"} <= {
        text.get_text() for text in legend.get_texts()
    }
    for identifier, color, width in (
        ("inequality", "purple", 1.75),
        ("equality", "orange", 2.5),
    ):
        contours = [
            artist
            for axis in static.axes
            for artist in axis.collections
            if isinstance(artist, QuadContourSet) and artist.get_gid() == identifier
        ]
        assert contours
        for contour in contours:
            assert_allclose(contour.get_edgecolors(), [to_rgba(color)], atol=1e-12)
            assert_allclose(contour.get_linewidths(), [width], atol=1e-12)

    animated = plot_constraint_optimization_progress(
        result,
        optimization_method="Contract method",
        contour_resolution=8,
        show_contour=False,
        style_options=styles,
        animation_options=AnimationOptions(slider=SliderOptions(initial_frame=0)),
    )
    assert isinstance(animated, AnimationController)
    assert isinstance(animated, AnimationController)
    assert_xy_data(animated.figure.axes, "trajectory", [[0.8, 0.8]])
    animated.set_frame(2)
    assert_xy_data(animated.figure.axes, "trajectory", [[0.8, 0.8], [0.5, 0.4], [0.2, 0.2]])
    assert_xy_data(animated.figure.axes, "violation", [[0.0, 0.85], [1.0, 0.15], [2.0, 0.0]])
    assert animated.current_frame == 2
    # A frame rebuilds the legends outside the style context; they keep the table spacing.
    legend = animated.figure.axes[0].get_legend()
    assert legend is not None
    assert {name: getattr(legend, name) for name in LEGEND_SPACING} == dict(LEGEND_SPACING)
    assert "<script" in animated.animation.to_jshtml()


def test_disabled_constraint_backgrounds_do_not_evaluate_the_objective() -> None:
    """Constraint progress without backgrounds draws recorded data without objective calls."""

    def objective(points: FloatArray) -> NoReturn:
        """Fail the test if the plot calls the objective."""
        raise AssertionError("unexpected objective evaluation")

    problem = OptimizationProblem(
        objective,
        [[0.0, 0.0]],
        Bounds([0.0, 0.0], [1.0, 1.0]),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, [0]] - 0.5),
    )
    base = two_step_result(problem)
    from dataclasses import replace

    result = replace(
        base,
        history=(
            ConstrainedIteration(
                iteration=1,
                point=base.point,
                objective_value=0.5,
                constraints=ConstraintValues(np.array([[-0.5]]), np.empty((1, 0))),
            ),
        ),
    )
    plotted = plot_constraint_optimization_progress(
        result,
        show_contour=False,
        show_constraint_boundaries=False,
        style_options=ProgressStyleOptions(inequality_constraint={"colors": "purple"}),
        animate=False,
    )
    assert isinstance(plotted.figure, Figure)


def test_sparse_constraint_animation_aligns_mixed_record_channels() -> None:
    """Sparse constraint animation shows each violation from the frame of its record on."""
    base = sparse_gradient_result()
    history = (
        ConstrainedIteration(
            iteration=1,
            point=np.array([1.5, 0.75]),
            objective_value=2.8125,
            constraints=ConstraintValues(np.array([[1.0]]), np.empty((1, 0))),
        ),
        base.history[1],
        ConstrainedIteration(
            iteration=6,
            point=np.array([0.375, 0.1875]),
            objective_value=0.17578125,
            constraints=ConstraintValues(np.array([[-0.125]]), np.empty((1, 0))),
        ),
    )
    result = replace(
        base,
        history=history,
        problem=replace(
            base.problem,
            constraints=NonlinearConstraints(inequality=lambda points: points[:, [0]] - 0.5),
        ),
    )
    plotted = plot_constraint_optimization_progress(
        result,
        show_contour=False,
        contour_resolution=8,
        animate=True,
        style_options=ProgressStyleOptions(
            objective_line={"gid": "objective"},
            violation_history={"gid": "violation"},
        ),
    )
    assert isinstance(plotted, AnimationController)
    plotted.set_frame(2)
    assert_xy_data(plotted.figure.axes, "objective", [[0.0, 5.0], [1.0, 2.8125], [3.0, 0.703125]])
    # The evaluated start (2, 1) has the residual 1.5. The record at iteration 3 has
    # no constraint values, so it adds no violation.
    assert_xy_data(plotted.figure.axes, "violation", [[0.0, 1.5], [1.0, 1.0]])
    plotted.set_frame(3)
    assert_xy_data(
        plotted.figure.axes,
        "objective",
        [[0.0, 5.0], [1.0, 2.8125], [3.0, 0.703125], [6.0, 0.17578125]],
    )
    assert_xy_data(plotted.figure.axes, "violation", [[0.0, 1.5], [1.0, 1.0], [6.0, 0.0]])


@pytest.mark.parametrize("dimension", [1, 3])
def test_constraint_fallback_pairs_both_channels_with_sparse_records(dimension: int) -> None:
    """The constraint fallback pairs each objective and violation with the same iteration."""
    # Only the records at iterations 5 and 9 carry constraint values.
    plotted = plot_constraint_optimization_progress(_mixed_constraint_result(dimension))
    assert isinstance(plotted, PlotResult)
    objective = plotted.axes[0].lines[0]
    violation = plotted.axes[1].lines[0]
    np.testing.assert_allclose(objective.get_xdata(), [5, 9], atol=1e-12)
    np.testing.assert_allclose(objective.get_ydata(), [25.0, 6.25], atol=1e-12)
    np.testing.assert_allclose(violation.get_xdata(), [5, 9], atol=1e-12)
    np.testing.assert_allclose(violation.get_ydata(), [0.2, 0.0], atol=1e-12)


def test_constraint_history_view_rejects_an_invalid_arrow_scale_or_a_landscape_grid() -> None:
    """Without a design panel, a negative arrow_scale or a landscape_grid still raises."""
    result = _mixed_constraint_result(3)
    with pytest.raises(ValueError, match="arrow_scale must be finite and nonnegative"):
        plot_constraint_optimization_progress(result, arrow_scale=-1.0)
    grid = objective_landscape(_mixed_constraint_result(2), resolution=5)
    with pytest.raises(ValueError, match="landscape_grid requires a two-variable problem"):
        plot_constraint_optimization_progress(result, landscape_grid=grid)


def test_animated_constraint_history_keeps_mixed_record_alignment() -> None:
    """Animated constraint history shows no violation in the frame of an ordinary record."""
    controller = plot_constraint_optimization_progress(
        _mixed_constraint_result(2),
        show_contour=False,
        show_constraint_boundaries=False,
        animate=True,
    )
    assert isinstance(controller, AnimationController)
    controller.set_frame(1)
    violation = next(
        line
        for axis in controller.figure.axes
        for line in axis.lines
        if line.get_label() == "largest violation"
    )
    assert np.asarray(violation.get_xdata()).size == 0
    controller.set_frame(2)
    np.testing.assert_allclose(violation.get_xdata(), [5], atol=1e-12)
    np.testing.assert_allclose(violation.get_ydata(), [0.2], atol=1e-12)


def test_line_search_views_count_a_trial_without_an_objective_value() -> None:
    """A trial without an objective value is counted in the note; an animation updates it."""
    result = gradient_trace_result(unavailable_objective=True)
    expected = "trials shown: 1; omitted as nonfinite: 1"
    basic = plot_line_search(result, 0)
    controller = plot_point_line_search_progress(
        result, 0, plot_objective_value_along_line=False, animate=True
    )
    assert isinstance(controller, AnimationController)
    try:
        assert basic.figure.get_supxlabel() == expected
        controller.set_frame(0)
        assert controller.figure.get_supxlabel().strip() == ""
        controller.set_frame(1)
        assert controller.figure.get_supxlabel() == expected
    finally:
        plt.close(basic.figure)
        plt.close(controller.figure)
