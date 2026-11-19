# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check objective, gradient, line-search, and constraint progress plots against recorded traces.

Caller-supplied artist identifiers expose the public coordinate data of each plotted series.
Sparse histories keep their recorded iteration numbers and actual step origins.
Animation frames reveal only the evidence that exists at the selected frame.
Disabled or omitted backgrounds must not evaluate the objective.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NoReturn

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure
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
from designoptpy.point import (
    DifferentialEvolutionOptions,
    EvaluationOptions,
    GeneticAlgorithmOptions,
    LocalOptions,
    ParetoSearchOptions,
    SlpOptions,
    differential_evolution,
    genetic_algorithm,
    pareto_search,
    sequential_linear_programming,
    steepest_descent,
)
from designoptpy.point.plotting import (
    AnimationController,
    AnimationOptions,
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    SliderOptions,
    plot_constraint_optimization_progress,
    plot_line_search,
    plot_objective_value_progress_nd,
    plot_point_gradient_progress,
    plot_point_line_search_progress,
    plot_point_multiobjective_optimization_results,
    plot_point_optimization_contour_2d,
    plot_point_optimization_results,
    plot_population_progress,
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
    """Create a controlled one-dimensional local or population problem.

    Parameters
    ----------
    objective : Callable[[FloatArray], FloatArray] | None, optional
        Vectorized objective accepting shape (n_samples, 1) and returning one value per
        row. None selects x**2. The factory stores this callback without evaluating it.
    constraints : NonlinearConstraints | None, optional
        Optional nonlinear constraint provider; None adds no nonlinear constraints.

    Returns
    -------
    OptimizationProblem
        Scalar problem starting at zero in [-2, 2], with the selected objective and
        optional nonlinear constraints.

    Notes
    -----
    The scalar fixture uses [-2, 2] and start zero. Its default objective x**2 minimizes at
    zero.
    """
    return OptimizationProblem.from_bounds(
        objective or (lambda points: points[:, 0] ** 2),
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
    )


def _mixed_constraint_result(dimension: int) -> OptimizationResult:
    """Mix an ordinary record with constrained records at sparse iteration identifiers.

    Parameters
    ----------
    dimension : int
        Positive design width selected by the test or controlled result fixture.

    Returns
    -------
    OptimizationResult
        Controlled result with an ordinary record at iteration one and constraint
        records at iterations five and nine; the completed iteration count is nine.

    Notes
    -----
    Records at iterations five and nine own constraint evidence; the ordinary record at
    iteration one owns none.
    """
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
    """Attach a controlled line trace to one recorded descent transition.

    Parameters
    ----------
    search : LineSearchResult
        Recorded line-search result attached to the controlled gradient transition.
    point : list[float]
        Finite length-two endpoint stored in both the result and its gradient record.
    value : float
        Objective value stored at the supplied endpoint.

    Returns
    -------
    OptimizationResult
        Sparse gradient result with one transition at iteration six, from (1, 0) along
        (-1, 0), carrying the supplied endpoint, value, and line-search trace.

    Notes
    -----
    The scalar objective is x² + y². The search starts at [1, 0] along [-1, 0]. Literal
    trace coordinates describe the displayed evidence without running a solver.
    """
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
    """Scalar plotters retain trajectory, objective, contour and trial associations.

    Regression: Scalar plotters must not detach trajectories, contours, or trial curves from their
    recorded coordinates.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Contour vertices satisfy the known shifted-square level within grid interpolation error;
    line curves evaluate the recorded search ray.
    """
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
    plotted = plot_objective_value_progress_nd(result, show_contour=False, style_options=styles)
    assert_xy_data(plotted.axes, "trajectory", result.point_history)
    assert_xy_data(
        plotted.axes,
        "objective",
        np.column_stack(
            ([0, *(record.iteration for record in result.history)], result.objective_history)
        ),
    )
    gradient = plot_point_gradient_progress(result, show_contour=False, style_options=styles)
    assert_xy_data(gradient.axes, "trajectory", result.point_history)
    line_search = plot_point_line_search_progress(result, style_options=styles)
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
    """Constraint, population, and Pareto views consume their typed histories.

    Regression: Constraint, population, and Pareto views must not mix their typed history records.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Constraint records supply violations, population records supply members, and Pareto rows
    pair objective and design evidence.
    """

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
    constraint_plot = plot_constraint_optimization_progress(constrained)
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
    static = plot_population_progress(population, show_contour=False, style_options=styles)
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
    """Three-variable results show each coordinate pair beside the objective history.

    Regression: Pairwise objective progress must not omit coordinate pairs or misalign objective
    history.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Three coordinates have three unordered pairs; the objective trace includes the initial
    value at iteration zero.
    """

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
    )
    assert_xy_data(two_plot.axes, "trajectory", two_result.point_history)
    assert_xy_data(
        two_plot.axes, "objective", np.column_stack(([0, 1], two_result.objective_history))
    )


def test_objective_progress_accepts_11_variables() -> None:
    """Create an objective-progress figure for an eleven-variable trace.

    Regression: Objective progress must accept more than ten design variables.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    This smoke check covers dimensional support; separate coordinate assertions protect the
    plotted numerical series.

    Pairwise projections can display an eleven-variable trace without a fixed small
    dimension limit.
    """
    plotted = plot_objective_value_progress_nd(gradient_trace_result(11), contour_resolution=5)
    assert not isinstance(plotted, AnimationController)
    assert isinstance(plotted.figure, Figure)
    plt.close(plotted.figure)


def test_objective_progress_exposes_axis_arrow_renderer_and_animation_policies() -> None:
    """Pairwise progress accepts Python behavior and algorithm style controls.

    Regression: Progress styling and animation policies must not change trajectory data or expose
    disabled arrows.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Arrow width scales with its requested factor; frame zero contains only the initial trace
    prefix.
    """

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
    )
    larger_arrows = [
        patch for axis in larger.axes for patch in axis.patches if patch.get_gid() == "step"
    ]
    assert larger_arrows
    normal = np.array([1.0, -1.0]) / np.sqrt(2.0)
    small_width = np.ptp(arrows[0].get_path().vertices @ normal)
    large_width = np.ptp(larger_arrows[0].get_path().vertices @ normal)
    assert small_width > 0.0
    assert (large_width / small_width) == pytest.approx(2.0, abs=1e-9)

    animated = plot_objective_value_progress_nd(
        result,
        show_contour=False,
        include_arrow=False,
        include_legend=False,
        animate=True,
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


def test_stem_history_hides_future_segments() -> None:
    """Every rendered stem reveals only data available at the selected frame.

    Regression: Stem animation must not display future iteration segments.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A frame shows only history whose iteration position has already been reached.
    """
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


def test_sparse_objective_animation_reveals_recorded_iteration_prefixes() -> None:
    """Animation frame positions reveal stored iteration coordinates, including retention gaps.

    Regression: Sparse objective animation must not replace stored iteration numbers with frame
    indices.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Frames select retained records. Their iteration identifiers still describe completed
    work.
    """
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
    """Static and animated arrows use finite display spans.

    Regression: Infinite bounds must not generate nonfinite arrow vertices.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Observed finite points determine a finite display span when design bounds do not.
    """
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
    """A selected contour incurs only its requested grid of model evaluations.

    Regression: Panel budgets must prevent objective work for omitted contour projections.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    One selected contour with resolution four evaluates exactly 4**2 design rows.
    """
    from designoptpy.point.plotting import plot_objective_value_progress_nd

    rows = 0

    def objective(points: FloatArray) -> FloatArray:
        """Count evaluated rows rather than implementation callback sequence.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``np.sum(points ** 2, axis=1)``.

        Notes
        -----
        The finite sample rows have three coordinates. The captured counter exposes the exact
        requested grid work independently of callback batching.
        """
        nonlocal rows
        rows += points.shape[0]
        return np.sum(points**2, axis=1)

    result = two_step_result(
        OptimizationProblem(objective, [[0.0, 0.0, 0.0]], Bounds([0.0] * 3, [1.0] * 3))
    )
    plot_objective_value_progress_nd(
        result, selected_pairs=((0, 2), (1, 2)), panel_budget=2, contour_resolution=4
    )
    assert rows == 16


def test_panel_budget_selects_one_projection_for_high_dimensional_progress() -> None:
    """A two-panel budget keeps the objective history of a 34-variable result.

    Regression: High-dimensional panel limits must retain the objective history.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A budget of two allows one projection plus the recorded objective panel, with true
    iterations zero and five.
    """
    plotted = plot_objective_value_progress_nd(
        single_step_result(34), show_contour=False, panel_budget=2
    )
    assert isinstance(plotted, PlotResult)
    np.testing.assert_allclose(plotted.axes[-1].lines[0].get_xdata(), [0, 5], atol=1e-12)
    np.testing.assert_allclose(plotted.axes[-1].lines[0].get_ydata(), [8.5, 2.125], atol=1e-12)


def test_history_only_panel_budget_performs_no_objective_queries() -> None:
    """Keep recorded objective history available when every projection is omitted.

    Regression: History-only displays must not query the objective for omitted backgrounds.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Recorded objective values already provide the complete panel data.
    """

    def forbidden(points: FloatArray) -> NoReturn:
        """Reject unintended scientific work for omitted backgrounds.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        NoReturn
            Does not return. Raises AssertionError if this forbidden callback is invoked.

        Notes
        -----
        The retained result already supplies every displayed scalar value; an objective call
        would add unnecessary scientific work.
        """
        raise AssertionError("history-only display must not query the objective")

    result = single_step_result(34)
    plotted = plot_objective_value_progress_nd(
        replace(result, problem=replace(result.problem, objective=forbidden)),
        panel_budget=1,
    )
    assert isinstance(plotted, PlotResult)
    np.testing.assert_allclose(plotted.axes[0].lines[0].get_ydata(), [8.5, 2.125], atol=1e-12)


@pytest.mark.parametrize("resolution,error", [(True, TypeError), (2.5, TypeError), (1, ValueError)])
def test_contour_background_rejects_invalid_resolution(
    resolution: bool | float, error: type[Exception]
) -> None:
    """Invalid square-grid sizes fail before the objective background is evaluated.

    Regression: Noninteger or undersized contour resolution must fail before background work.

    Parameters
    ----------
    resolution : bool | float
        Intentionally invalid grid size: a boolean, fractional value, or integer below two.
        Cases: ``True``, ``2.5``, ``1``.
    error : type[Exception]
        Expected exception class for the invalid contour resolution.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A square interpolation grid requires an integer resolution of at least two; booleans are
    not grid sizes.
    """
    with pytest.raises(error, match="contour_resolution"):
        plot_objective_value_progress_nd(single_step_result(2), contour_resolution=resolution)


@pytest.mark.parametrize("object_array", [False, True])
@pytest.mark.parametrize("imaginary", [0.0, 1.0])
@pytest.mark.parametrize("direct", [False, True])
def test_contour_boundaries_reject_original_complex_values(
    object_array: bool, imaginary: float, direct: bool
) -> None:
    """Complex representations cannot silently define a different real diagnostic function.

    Regression: Complex callback representations must not be silently cast into real contour values.

    Parameters
    ----------
    object_array : bool
        Wrap complex outputs in an object-dtype array when true. Cases: ``False``, ``True``.
    imaginary : float
        Imaginary component, zero or one, retained in the complex objective representation.
        Cases: ``0.0``, ``1.0``.
    direct : bool
        Call the contour renderer directly when true; otherwise use objective progress.
        Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Complex-typed outputs remain invalid even when their imaginary component is zero or
    their container has object dtype.
    """

    def objective(points: FloatArray) -> NDArray[np.complex128] | NDArray[np.object_]:
        """Return a quadratic with the requested complex representation.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        NDArray[np.complex128] | NDArray[np.object_]
            Numerical result ``np.asarray(np.sum(points ** 2, axis=1) + imaginary * 1j,
            dtype=object if object_array else complex)``.

        Notes
        -----
        The callback preserves complex representation even when its imaginary value is zero;
        object dtype must not conceal that representation.
        """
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
            )


def test_high_level_plot_options_style_save_and_close_locally() -> None:
    """Reusable plot options route styling and automatic figure export.

    Regression: High-level plot options must apply styles and close the exported figure.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The save policy writes the rendered figure and then closes that figure locally.
    """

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
    """A save path replaces an existing image, and a failed export keeps the previous bytes.

    Regression: A failed point plot export must not destroy the file at its destination.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A resolution of 1e-9 dots per inch gives a zero-pixel image, so the PNG writer raises
    ValueError after it has started to write its file. The export renders into a temporary sibling
    file, so the destination keeps its sentinel bytes and no temporary file remains. A later valid
    export replaces the sentinel with a PNG image.
    """

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([1.0]),
        np.array([-2.0]),
        np.array([2.0]),
    )
    result = steepest_descent(problem, options=LocalOptions(max_iterations=1))
    with TemporaryDirectory() as folder:
        target = Path(folder, "objective_progress.png")
        target.write_bytes(b"previous image")
        with pytest.raises(ValueError, match="not supported"):
            plot_objective_value_progress_nd(
                result,
                plot_options=PlotOptions(
                    save_path=target,
                    close_after_saving=True,
                    save_options={"format": "not-an-image-format"},
                ),
            )
        assert target.read_bytes() == b"previous image"
        assert list(Path(folder).iterdir()) == [target]
        plot_objective_value_progress_nd(
            result, plot_options=PlotOptions(save_path=target, close_after_saving=True)
        )
        assert target.read_bytes().startswith(b"\x89PNG")


def test_nested_save_options_reach_the_png_writer() -> None:
    """A nested ``pil_kwargs`` save option exports the figure instead of raising.

    Regression: Read-only nested save options must not break ``Figure.savefig``.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    ``PlotOptions`` stores nested mappings as read-only snapshots. The PNG writer copies
    ``pil_kwargs`` with ``dict.copy``, so the export must pass a plain dictionary.
    """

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
                save_options={"pil_kwargs": {"compress_level": 1}},
            ),
        )
        assert target.read_bytes().startswith(b"\x89PNG")


def test_gradient_arrows_start_at_actual_sparse_step_origin() -> None:
    """The sixth step starts at [.5,.25], independently of retained step three.

    Regression: Sparse gradient arrows must start at their recorded transition origin.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A retained step carries its own start point because its predecessor can be absent from
    sparse history.
    """
    plotted = plot_point_gradient_progress(sparse_gradient_result(), show_contour=False)
    arrows = [artist for artist in plotted.axes[0].collections if isinstance(artist, Quiver)]
    assert arrows
    for arrow in arrows:
        np.testing.assert_allclose(arrow.get_offsets(), [[0.5, 0.25]], atol=1e-12)


def test_gradient_progress_supports_spatial_vectors_and_slider_updates() -> None:
    """Three-dimensional arrows and path lines retain their third coordinate.

    Regression: Spatial gradient plotting must preserve the third coordinate and frame-specific
    vectors.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Projection maps known three-dimensional arrow endpoints into display coordinates without
    dropping spatial components.
    """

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
        animate=True,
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
        if any(artist.get_gid() == "gradient" for artist in axis.collections)
    ]
    assert vector_axes
    for axis in vector_axes:
        assert_projected_vector(axis, "gradient", [0.5, 0.1, -0.2], [0.1, 0.02, -0.04])
        assert_projected_vector(axis, "search", [0.5, 0.1, -0.2], [-0.06, -0.04, 0.1])


def test_line_curve_uses_saved_merit_at_actual_sparse_origin() -> None:
    """Alpha zero evaluates the recorded start under the retained objective and constraint-
    penalty settings.

    Regression: Line curves must evaluate the retained merit at the actual sparse-step origin.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Step size zero must evaluate the retained merit at the actual starting point (0.5,
    0.25). The saved scalarizer 3 * (x**2 + y**2) gives 0.9375 there, not the recorded sum
    0.3125.
    """
    base = sparse_gradient_result()
    result = replace(
        base,
        problem=replace(base.problem, objective=lambda points: points**2),
        evaluation_options=EvaluationOptions(
            scalarizer=lambda values: 3.0 * np.sum(values, axis=1)
        ),
    )
    plotted = plot_point_line_search_progress(
        result, style_options=ProgressStyleOptions(line_search_curve={"gid": "controlled-merit"})
    )
    curve = next(line for line in plotted.axes[0].lines if line.get_gid() == "controlled-merit")
    assert curve.get_xdata()[0] == pytest.approx(0.0, abs=1e-12)
    assert curve.get_ydata()[0] == pytest.approx(0.9375, abs=1e-12)


@pytest.mark.parametrize("search_type", ["backtracking", "Armijo"])
@pytest.mark.parametrize("animate", [False, True])
def test_line_trials_keep_backtracking_and_sectioning_geometry(
    search_type: str, animate: bool
) -> None:
    """The saved search phase selects distinct styles without changing trial coordinates.

    Regression: Line-search categories and returned endpoints must remain separately visible.

    Parameters
    ----------
    search_type : str
        Saved sufficient-decrease phase label, backtracking or Armijo, that selects the
        trial artist category. Cases: ``'backtracking'``, ``'Armijo'``.
    animate : bool
        Exercise the animated renderer when true; otherwise inspect the static renderer.
        Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Backtracking tests sufficient decrease. Sectioning refines a bounded interval. Their
    plotted categories must remain distinct even when both retain scalar trials.

    Category artists use recorded trial multipliers and values; the returned step can differ
    from every stored trial.
    """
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
    assert_xy_data(plotted.figure.axes, "returned", [[0.125, 0.765625]])


@pytest.mark.parametrize("animate", [False, True])
def test_failed_line_search_keeps_zero_return_and_rejected_trial(animate: bool) -> None:
    """A failed search returns no motion while its rejected trial remains visible.

    Regression: Failed line searches must display zero fallback separately from the rejected
    positive trial.

    Parameters
    ----------
    animate : bool
        Exercise the animated renderer when true; otherwise inspect the static renderer.
        Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The returned multiplier remains zero when the search criterion is not satisfied. The
    trial merit 0.75 exceeds the Armijo bound 1 - 0.3*0.5*2 = 0.7. Plotting must keep that
    selected endpoint separate from the recorded nonzero trial.
    """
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
    """A tiny rejected multiplier remains a trial rather than replacing zero fallback evidence.

    Regression: Tiny rejected multipliers must not merge into the selected zero-step marker.

    Parameters
    ----------
    animate : bool
        Exercise the animated renderer when true; otherwise inspect the static renderer.
        Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The supplied trace has distinct initial and rejected scalar values. Numerical closeness
    of multipliers cannot turn a failed trial into the selected no-motion point. Plotting
    consumes these saved values without rerunning the search.
    """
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
    """A failed search renders its rejected trial separately from the zero step.

    Regression: A rejected line trial must not replace the accepted incumbent marker.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The incumbent uses multiplier zero and its saved value; the rejected trial keeps its own
    multiplier and value.
    """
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
    )
    collections = {artist.get_gid(): artist for artist in plot.axes[0].collections}
    np.testing.assert_allclose(collections["incumbent"].get_offsets(), [[0.0, 1.0]], atol=1e-12)
    np.testing.assert_allclose(collections["trial"].get_offsets(), [[0.5, 2.0]], atol=1e-12)


def test_animated_line_search_reveals_populated_markers() -> None:
    """Selected category points are visible when their frame is displayed.

    Regression: Animated line-search markers must become visible when populated.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The selected last frame exposes the recorded accepted endpoint and every nonempty
    category artist.
    """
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
        animate=True,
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


def test_line_search_converts_unavailable_objectives_and_exposes_trace_options() -> None:
    """Unavailable objective samples become NaN instead of object-typed plot data.

    Regression: Missing objective samples must become numeric NaN without corrupting the sampled
    line curve.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Numeric ``NaN`` preserves the missing-value signal in Matplotlib input arrays.
    """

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
    )
    assert not isinstance(plotted, AnimationController)
    assert not isinstance(plotted, AnimationController)
    curves = [line for line in plotted.axes[0].lines if line.get_gid() == "curve"]
    assert curves
    alpha = np.linspace(0.0, 0.5, 8)
    assert_xy_data(plotted.axes, "curve", np.column_stack((alpha, 2.0 * (0.8 - 0.6 * alpha) ** 2)))
    assert all(line.get_color() == "magenta" for line in curves)


def test_line_search_progress_rejects_a_single_point_discretization() -> None:
    """A curve along the search line needs at least two samples.

    Regression: A one-point line curve discretization must fail validation.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A curve interval needs at least two sample positions.
    """
    with pytest.raises(ValueError, match="objective_value_along_line_discretization"):
        plot_point_line_search_progress(
            gradient_trace_result(), objective_value_along_line_discretization=1
        )


def test_constraint_progress_plots_boundaries_path_and_animation_state() -> None:
    """Constraint boundaries, path prefixes, and recorded histories use the requested styles.

    Regression: Constraint animation must retain boundary geometry, recorded histories,
    and requested styles. The violation history must start with the evaluated start design at
    iteration 0, and only the records without the start evaluation.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The inequality boundary is x + y = 0.75; the equality boundary is x - y = 0. The start
    (0.8, 0.8) has the inequality residual 0.85 and the equality residual 0.
    """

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
    assert_xy_data(static.axes, "objective", [[0.0, 1.28], [1.0, 0.41], [2.0, 0.08]])
    # The largest violation of the residuals 0.15 (inequality) and 0.1 (equality) is 0.15.
    assert_xy_data(static.axes, "violation", [[0.0, 0.85], [1.0, 0.15], [2.0, 0.0]])
    records_only = plot_constraint_optimization_progress(
        result, show_contour=False, evaluate_start_constraints=False, style_options=styles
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
        animate=True,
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
    assert "<script" in animated.animation.to_jshtml()


def test_disabled_constraint_backgrounds_do_not_evaluate_the_objective() -> None:
    """Recorded constraint progress and contour styles work without model work.

    Regression: Disabled constraint backgrounds must not trigger objective evaluations.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Saved trajectory and residual evidence suffice when all model backgrounds are disabled.
    """

    def objective(points: FloatArray) -> NoReturn:
        """Fail if plotting unexpectedly requests objective evaluations.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        NoReturn
            Does not return. Raises AssertionError if this forbidden callback is invoked.

        Notes
        -----
        Saved objective and constraint records provide this history-only view. Every model
        invocation is an error in this fixture.
        """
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
    )
    assert isinstance(plotted.figure, Figure)


def test_sparse_constraint_animation_aligns_mixed_record_channels() -> None:
    """Constraint evidence appears only after its matching sparse record is reached.

    Regression: Sparse mixed histories must not reveal constraint evidence before its record's
    frame.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A history can contain records without constraint evidence. Frame position controls
    visibility; stored iteration identifiers preserve history chronology. The evaluated start
    (2, 1) has the residual 1.5 at iteration 0.
    """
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
    """Filtering whole records keeps each objective and violation on its own iteration.

    Regression: Constraint fallback panels must pair each filtered objective and violation with the
    same iteration.

    Parameters
    ----------
    dimension : int
        Positive design width selected by the test or controlled result fixture. Cases:
        ``1``, ``3``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Filtering complete constrained records preserves iteration identifiers five and nine for
    objective and violation histories.
    """
    plotted = plot_constraint_optimization_progress(_mixed_constraint_result(dimension))
    assert isinstance(plotted, PlotResult)
    objective = plotted.axes[0].lines[0]
    violation = plotted.axes[1].lines[0]
    np.testing.assert_allclose(objective.get_xdata(), [5, 9], atol=1e-12)
    np.testing.assert_allclose(objective.get_ydata(), [25.0, 6.25], atol=1e-12)
    np.testing.assert_allclose(violation.get_xdata(), [5, 9], atol=1e-12)
    np.testing.assert_allclose(violation.get_ydata(), [0.2, 0.0], atol=1e-12)


def test_animated_constraint_history_keeps_mixed_record_alignment() -> None:
    """An ordinary frame has no violation; later constrained frames retain their stored IDs.

    Regression: Mixed-record constraint animation must not invent violation evidence for ordinary
    records.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Only constrained records own residual evidence, while all retained records still occupy
    animation frames.
    """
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
