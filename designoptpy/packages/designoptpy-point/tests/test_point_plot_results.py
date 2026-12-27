# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check result dashboards, contour views, and generic plots against recorded results."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import NoReturn

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.quiver import Quiver
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.random import default_rng
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike
from point_plot_assertions import assert_xy_data, contour_vertices
from point_plot_fixtures import (
    bayesian_stage_result,
    gradient_trace_result,
    quadratic_problem,
    single_step_result,
    sparse_gradient_result,
    two_step_result,
)

from designoptpy.core.arrays import FloatArray
from designoptpy.core.plotting.style import NEUTRAL_COLOR, item_color
from designoptpy.point import (
    BayesianOptions,
    EvaluationOptions,
    GeneticAlgorithmOptions,
    LinearProgram,
    LocalOptions,
    QuadraticProgram,
    SamplingOptions,
    SlpOptions,
    bayesian_optimization,
    genetic_algorithm,
    optimization_linear_programming,
    optimization_quadratic_programming,
    sampling_optimization,
    sequential_linear_programming,
    solve_linear_highs,
    solve_quadratic_program,
    steepest_descent,
)
from designoptpy.point.least_squares import LeastSquaresProblem
from designoptpy.point.methods.gauss_newton import gauss_newton
from designoptpy.point.plotting import (
    AnimationController,
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    ReferenceGradientOptions,
    plot_bayesian,
    plot_constraint_boundaries_2d,
    plot_design_matrix,
    plot_gradients,
    plot_line_search,
    plot_point_design_variable_summaries,
    plot_point_line_search_progress,
    plot_point_multiobjective_optimization_results,
    plot_point_optimization_contour_2d,
    plot_point_optimization_results,
    plot_population,
    plot_results,
)
from designoptpy.point.plotting.base import HistoryRenderer
from designoptpy.point.problem import (
    Bounds,
    ConstraintValues,
    NonlinearConstraints,
    OptimizationProblem,
)
from designoptpy.point.results import (
    EvaluationCounts,
    GradientIteration,
    IterationRecord,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
)


def _shifted_bowl(initial: ArrayLike = ((-1.5, 1.5),)) -> OptimizationProblem:
    """Return the squared distance to (0.25, -0.5) on [-2, 2]**2 from the given start rows."""

    center = np.array([0.25, -0.5])
    return OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - center) ** 2, axis=1),
        initial_design=initial,
        lower=np.array([-2.0, -2.0]),
        upper=np.array([2.0, 2.0]),
        name="quadratic_bowl",
    )


def _active_boundary_problem() -> OptimizationProblem:
    """Return (x - 2)**2 on [0, 3] with x <= 1, so the optimum x = 1 is on the boundary."""

    return OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 2.0) ** 2,
        initial_design=np.array([0.25]),
        lower=np.array([0.0]),
        upper=np.array([3.0]),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 1.0),
        name="active_boundary",
    )


def _recorded_result(
    points: list[list[float]], lower: list[float], upper: list[float]
) -> OptimizationResult:
    """Build a literal sum-of-squares result from trajectory rows and possibly infinite bounds."""
    history = np.asarray(points)
    problem = OptimizationProblem.from_bounds(
        objective=lambda samples: np.sum(samples**2, axis=1),
        initial_design=history[0],
        lower=lower,
        upper=upper,
    )
    return OptimizationResult(
        problem=problem,
        point=history[-1],
        objective_value=float(np.sum(history[-1] ** 2)),
        status=OptimizationStatus.MAX_ITERATIONS,
        success=False,
        message="Recorded trajectory",
        n_iterations=len(points) - 1,
        counts=EvaluationCounts(),
        initial_point=history[0],
        initial_objective_value=float(np.sum(history[0] ** 2)),
        history=tuple(
            IterationRecord(
                iteration=iteration, point=point, objective_value=float(np.sum(point**2))
            )
            for iteration, point in enumerate(history[1:], start=1)
        ),
    )


def _assert_line_data(plot: PlotResult, x: ArrayLike, y: ArrayLike) -> None:
    """Require a plotted line with the given data in any axes; NaN matches NaN."""
    expected_x = np.asarray(x, dtype=float)
    expected_y = np.asarray(y, dtype=float)
    assert any(
        np.shape(line.get_xdata()) == expected_x.shape
        and np.shape(line.get_ydata()) == expected_y.shape
        and np.allclose(line.get_xdata(), expected_x, rtol=1e-8, atol=1e-10)
        and np.allclose(line.get_ydata(), expected_y, rtol=1e-8, atol=1e-10, equal_nan=True)
        for axis in plot.axes
        for line in axis.get_lines()
    ), "Required numerical series is absent from the plot."


def _assert_scatter_data(plot: PlotResult, expected: ArrayLike) -> None:
    """Require every expected row among the scatter offsets, in any grouping and order."""
    expected = np.asarray(expected, dtype=float)
    offsets = [
        np.asarray(collection.get_offsets(), dtype=float)
        for axis in plot.axes
        for collection in axis.collections
        if isinstance(collection, PathCollection)
    ]
    assert offsets, "Required evaluated coordinates are absent from the plot."
    remaining = np.concatenate(offsets)
    for point in expected:
        matches = np.flatnonzero(
            np.all(np.isclose(remaining, point, rtol=1e-8, atol=1e-10), axis=1)
        )
        assert matches.size, "A required sample occurrence is absent from the plot."
        remaining = np.delete(remaining, matches[0], axis=0)


def _assert_result_histories(plot: PlotResult, result: OptimizationResult) -> None:
    """Require the objective history and each design-coordinate history in the plot."""
    iterations = [0, *(record.iteration for record in result.history)]
    _assert_line_data(plot, iterations, result.objective_history)
    for coordinate in result.point_history.T:
        _assert_line_data(plot, iterations, coordinate)


def test_generic_and_specialized_plots_return_figure_axes() -> None:
    """Local, population, and Bayesian plots draw the recorded histories, samples, and posterior."""

    local = steepest_descent(_shifted_bowl(), options=LocalOptions(max_iterations=2))
    population = genetic_algorithm(
        _shifted_bowl(),
        options=GeneticAlgorithmOptions(
            max_iterations=1,
            population_size=6,
            rng=default_rng(70),
        ),
    )
    one_dimensional = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.2) ** 2,
        initial_design=np.array([[0.8]]),
        lower=np.array([-1.0]),
        upper=np.array([1.0]),
    )
    bayesian = bayesian_optimization(
        one_dimensional,
        options=BayesianOptions(
            max_iterations=1,
            initial_evaluations=2,
            trial_batch_size=3,
            rng=default_rng(80),
        ),
    )
    _assert_result_histories(plot_results(local), local)
    gradient_plot = plot_gradients(local)
    _assert_line_data(
        gradient_plot,
        [record.iteration for record in local.history],
        [np.linalg.norm(record.gradient) for record in local.history],
    )
    _assert_line_data(
        gradient_plot,
        [record.iteration for record in local.history],
        [record.step_size for record in local.history],
    )
    search = local.history[-1].line_search
    assert search is not None
    _assert_line_data(
        plot_line_search(local),
        [record.step_size for record in search.iterations],
        [np.nan if record.objective is None else record.objective for record in search.iterations],
    )
    population_plot = plot_population(population)
    _assert_scatter_data(
        population_plot,
        np.vstack((population.initial_population[:, :2], population.final_population[:, :2])),
    )
    _assert_line_data(
        population_plot,
        np.arange(population.objective_history.size),
        population.objective_history,
    )
    bayesian_plot = plot_bayesian(bayesian)
    _assert_scatter_data(
        bayesian_plot,
        np.column_stack((bayesian.evaluated_points[:, 0], bayesian.evaluated_objectives)),
    )
    posterior_lines = [line for axis in bayesian_plot.axes for line in axis.get_lines()]
    assert posterior_lines
    assert any(
        np.asarray(line.get_xdata()).size > 1
        and np.isclose(np.min(line.get_xdata()), -1.0)
        and np.isclose(np.max(line.get_xdata()), 1.0)
        and np.allclose(
            line.get_ydata(),
            bayesian.surrogate.predict(np.asarray(line.get_xdata()).reshape(-1, 1)).mean,
            rtol=1e-8,
            atol=1e-10,
        )
        for line in posterior_lines
    )


def test_generic_plot_consumes_every_major_native_result_family() -> None:
    """The generic plot draws the histories of every specialized result type without a new solve."""

    local = steepest_descent(_shifted_bowl(), options=LocalOptions(max_iterations=1))
    population = genetic_algorithm(
        _shifted_bowl(),
        options=GeneticAlgorithmOptions(
            max_iterations=1,
            population_size=6,
            rng=default_rng(101),
        ),
    )
    constrained = sequential_linear_programming(
        _active_boundary_problem(), options=SlpOptions(max_iterations=1)
    )
    sampled = sampling_optimization(
        _shifted_bowl(),
        options=SamplingOptions(
            points=np.array([[-1.0, 1.0], [0.25, -0.5]]),
            max_evaluations=2,
        ),
    )
    one_dimensional = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.2) ** 2,
        initial_design=np.array([[0.8]]),
        lower=np.array([-1.0]),
        upper=np.array([1.0]),
    )
    bayesian = bayesian_optimization(
        one_dimensional,
        options=BayesianOptions(
            max_iterations=1,
            initial_evaluations=2,
            trial_batch_size=3,
            rng=default_rng(102),
        ),
    )
    linear = solve_linear_highs(
        LinearProgram(
            linear=np.array([-1.0]),
            constant=0.0,
            bounds=Bounds(np.array([0.0]), np.array([1.0])),
        )
    )
    quadratic = solve_quadratic_program(
        QuadraticProgram(
            quadratic=np.array([[1.0]]),
            linear=np.array([-1.0]),
            constant=0.0,
            bounds=Bounds(np.array([0.0]), np.array([1.0])),
        ),
        initial_design=np.array([0.0]),
    )
    results = (local, population, constrained, sampled, bayesian, linear, quadratic)
    for result in results:
        plot = plot_results(result, show_contour=False)
        _assert_result_histories(plot, result)


@pytest.mark.parametrize("plotter", [plot_results, plot_point_optimization_results])
def test_sparse_dashboard_uses_recorded_iteration_coordinates(
    plotter: Callable[..., PlotResult],
) -> None:
    """History panels use the recorded iterations [0, 1, 3, 6], not consecutive indices."""
    plotted = plotter(sparse_gradient_result())
    np.testing.assert_allclose(plotted.axes[0].lines[0].get_xdata(), [0, 1, 3, 6], atol=1e-12)


def test_result_dashboard_controls_surface_constraints_layout_and_renderer() -> None:
    """Surface, constraint, layout, style, and stairs controls of the dashboard take effect."""

    result = gradient_trace_result()
    called = 0

    def constraints(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Count calls and return the residual columns x0 - 0.25 and x1 + 0.25."""
        nonlocal called
        called += 1
        return points[:, [0]] - 0.25, points[:, [1]] + 0.25

    constrained = plot_point_optimization_results(
        result,
        show_contour=False,
        show_surface=False,
        show_constraints=True,
        constraint_function=constraints,
        contour_resolution=8,
        line_type="stairs",
        subplot_structure="vertical",
        style_options=ProgressStyleOptions(
            inequality_constraint={"gid": "inequality", "colors": "purple", "linewidths": 1.75},
            equality_constraint={"gid": "equality", "colors": "orange", "linewidths": 2.5},
        ),
    )
    assert called > 0
    assert any(line.get_drawstyle() == "steps-post" for line in constrained.axes[0].lines)
    assert_allclose(contour_vertices(constrained.axes, "inequality")[:, 0], 0.25, atol=1e-12)
    assert_allclose(contour_vertices(constrained.axes, "equality")[:, 1], -0.25, atol=1e-12)
    for identifier, color, width in (
        ("inequality", "purple", 1.75),
        ("equality", "orange", 2.5),
    ):
        contours = [
            artist
            for axis in constrained.axes
            for artist in axis.collections
            if isinstance(artist, QuadContourSet) and artist.get_gid() == identifier
        ]
        assert contours
        for contour in contours:
            assert_allclose(contour.get_edgecolors(), [to_rgba(color)], atol=1e-12)
            assert_allclose(contour.get_linewidths(), [width], atol=1e-12)
    assert not any(isinstance(axis, Axes3D) for axis in constrained.axes)
    positions = [axis.get_subplotspec() for axis in constrained.axes]
    assert all(position.colspan.start == 0 and position.colspan.stop == 1 for position in positions)
    assert len({position.rowspan.start for position in positions}) == len(positions)

    surface_samples: list[FloatArray] = []

    def surface_objective(points: FloatArray) -> FloatArray:
        """Record a copy of the grid nodes and return their sums of squares."""
        surface_samples.append(points.copy())
        return np.sum(points**2, axis=1)

    surface_result = replace(result, problem=replace(result.problem, objective=surface_objective))
    surface = plot_point_optimization_results(
        surface_result,
        show_contour=False,
        show_surface=True,
        show_surface_scatter=True,
        show_constraints=False,
        contour_resolution=8,
        style_options=ProgressStyleOptions(
            surface={"gid": "surface"}, surface_scatter={"gid": "history"}
        ),
    )
    surface_axes = [axis for axis in surface.axes if isinstance(axis, Axes3D)]
    assert surface_axes
    surface.figure.canvas.draw()
    for axis in surface_axes:
        meshes = [artist for artist in axis.collections if artist.get_gid() == "surface"]
        assert meshes
        assert all(isinstance(mesh, PolyCollection) and mesh.get_paths() for mesh in meshes)
        nodes = np.vstack(surface_samples)
        mesh_projection = np.column_stack(
            proj3d.proj_transform(
                nodes[:, 0], nodes[:, 1], np.sum(nodes**2, axis=1), axis.get_proj()
            )[:2]
        )
        rendered_vertices = np.vstack(
            [path.vertices for mesh in meshes for path in mesh.get_paths()]
        )
        assert np.all(np.isfinite(rendered_vertices))
        for expected in mesh_projection:
            assert np.any(np.all(np.isclose(rendered_vertices, expected, atol=1e-10), axis=1))
        projected = np.column_stack(
            proj3d.proj_transform(
                result.point_history[:, 0],
                result.point_history[:, 1],
                result.objective_history,
                axis.get_proj(),
            )[:2]
        )
        # Public offsets for a three-dimensional scatter are projected display coordinates.
        # Depth sorting can change their order.
        assert_xy_data([axis], "history", projected)


@pytest.mark.parametrize(
    ("keyword", "value"), [("line_type", "invalid"), ("subplot_structure", "diagonal")]
)
def test_result_dashboard_rejects_unknown_renderer_and_layout(keyword: str, value: str) -> None:
    """Unknown history renderer and subplot layout values raise ValueError naming the option."""
    with pytest.raises(ValueError, match=keyword):
        plot_point_optimization_results(
            gradient_trace_result(), show_contour=False, show_surface=False, **{keyword: value}
        )


def test_single_column_dashboard_stacks_its_panels_at_the_column_width() -> None:
    """A single-column dashboard is 3.4 inches wide, one panel per row; a grid is rejected."""
    plotted = plot_point_optimization_results(
        gradient_trace_result(), column="single", contour_resolution=8
    )
    try:
        assert plotted.figure.get_size_inches()[0] == pytest.approx(3.4)
        assert all(axis.get_subplotspec().get_geometry()[1] == 1 for axis in plotted.axes)
    finally:
        plt.close(plotted.figure)
    with pytest.raises(ValueError, match="subplot_structure"):
        plot_point_optimization_results(
            gradient_trace_result(), column="single", subplot_structure="grid"
        )


def test_default_dashboard_respects_fixed_design_coordinates() -> None:
    """Contour and gradient-arrow sampling keep a fixed coordinate inside its domain."""

    def objective(points: FloatArray) -> FloatArray:
        """Fail on any sample outside {0} x [0, 1] and return x1**2."""
        np.testing.assert_allclose(points[:, 0], 0.0, rtol=0.0, atol=1e-12)
        assert np.all((points[:, 1] >= 0.0) & (points[:, 1] <= 1.0))
        return points[:, 1] ** 2

    plotted = plot_results(
        two_step_result(
            OptimizationProblem(objective, [[0.0, 0.0]], Bounds([0.0, 0.0], [0.0, 1.0]))
        )
    )
    assert isinstance(plotted.figure, Figure)


def test_failed_plot_keeps_caller_figure_and_releases_its_own() -> None:
    """A model error during drawing closes the plot's own figures and keeps the caller's figure."""
    existing = plt.figure()
    previous = set(plt.get_fignums())

    def objective(points: FloatArray) -> NoReturn:
        """Raise a controlled model failure during contour construction."""
        raise ValueError("controlled_model_failure")

    with pytest.raises(ValueError, match="controlled_model_failure"):
        plot_results(
            two_step_result(
                OptimizationProblem(objective, [[0.0, 0.0]], Bounds([0.0, 0.0], [1.0, 1.0]))
            )
        )
    assert plt.fignum_exists(existing.number)
    assert set(plt.get_fignums()) == previous


@pytest.mark.parametrize(
    ("objective", "expected"),
    [
        (lambda points: np.full(points.shape[0], 3.0), "objective"),
        (lambda points: np.sum(points**2, axis=1), "objective, levels at quantiles"),
    ],
    ids=["constant", "quadratic"],
)
def test_contour_keys_name_quantiles_only_when_the_quantile_rule_set_the_levels(
    objective: Callable[[FloatArray], FloatArray], expected: str
) -> None:
    """Contour keys mention quantile levels only when the quantile rule set the levels."""
    dashboard = plot_point_optimization_results(
        two_step_result(
            OptimizationProblem.from_bounds(objective, [0.0, 0.0], [-1.0, -1.0], [1.0, 1.0])
        ),
        show_surface=False,
        contour_resolution=5,
    )
    standalone = plot_point_optimization_contour_2d(
        objective, Bounds([-1.0, -1.0], [1.0, 1.0]), grid_relative_step_size=0.25
    )
    # A constant field has no quantile levels, so Matplotlib chooses the levels. The quadratic
    # gives the levels [0.25, 0.341, 0.5, 0.864, 1.0, 1.25].
    # The key is the y label of the inset colorbar axes of each contour axes. The dashboard
    # breaks the label into two lines.
    for contour_axis in (dashboard.axes[-1], standalone.axes[0]):
        (colorbar_axis,) = contour_axis.child_axes
        assert colorbar_axis.get_ylabel().replace("\n", ", ") == expected


def test_contour_overlay_on_supplied_axes_keeps_the_existing_contours() -> None:
    """A contour overlay on the axes of a first plot keeps the existing contours there."""

    def objective(points: FloatArray) -> FloatArray:
        """Return the sum of squares of each row."""
        return np.sum(points * points, axis=1)

    bounds = Bounds([0.0, 0.0], [1.0, 1.0])
    first = plot_point_optimization_contour_2d(objective, bounds, contour_options={"gid": "first"})
    second = plot_point_optimization_contour_2d(
        objective,
        bounds,
        ax=first.axes[0],
        show_colorbar=False,
        contour_options={"gid": "second"},
    )
    assert second.axes == first.axes
    assert second.figure is first.figure
    assert {"first", "second"} <= {artist.get_gid() for artist in first.axes[0].collections}


def test_contour_reuses_axes_and_controls_colorbar_aspect_and_limits() -> None:
    """A contour on caller axes respects the colorbar, grid, aspect, and limit controls."""

    problem = quadratic_problem(2)
    figure = Figure()
    axis = figure.subplots()
    plotted = plot_point_optimization_contour_2d(
        problem.objective,
        problem.bounds,
        ax=axis,
        grid_relative_step_size=0.25,
        contour_levels=4,
        show_colorbar=False,
        equal_aspect=False,
        show_grid=False,
    )
    assert plotted.axes[0] is axis
    assert all(item is axis for item in figure.axes)
    np.testing.assert_allclose(axis.get_xlim(), [-1.0, 1.0])
    assert not any(line.get_visible() for line in axis.get_xgridlines())


@pytest.mark.parametrize(
    ("plotter", "result_factory", "expected"),
    [
        (plot_line_search, gradient_trace_result, [[0.0, 1.28], [0.5, 0.5]]),
        (
            partial(plot_point_line_search_progress, animate=False),
            gradient_trace_result,
            [[0.0, 1.28], [0.5, 0.5]],
        ),
        (
            plot_bayesian,
            bayesian_stage_result,
            [[-0.5, 0.5625], [0.0, 0.0625], [0.5, 0.0625], [0.25, 0.0], [0.125, 0.015625]],
        ),
    ],
)
def test_single_view_plots_draw_into_a_supplied_axes(
    plotter: Callable[..., PlotResult],
    result_factory: Callable[[], OptimizationResult],
    expected: list[list[float]],
) -> None:
    """Single-view plots draw the recorded samples into supplied axes and keep caller artists."""
    result = result_factory()
    figure, axis = plt.subplots()
    (caller_line,) = axis.plot([0.0, 1.0], [2.0, 3.0])
    figures = set(plt.get_fignums())
    plotted = plotter(result, ax=axis)
    assert plotted.figure is figure
    assert plotted.axes == (axis,)
    assert set(plt.get_fignums()) == figures
    assert caller_line in axis.lines
    assert_allclose(caller_line.get_ydata(), [2.0, 3.0], atol=1e-12)
    drawn = np.vstack(
        [
            *(
                np.column_stack((line.get_xdata(), line.get_ydata()))
                for line in axis.lines
                if line is not caller_line
            ),
            *(
                np.asarray(item.get_offsets())
                for item in axis.collections
                if isinstance(item, PathCollection)
            ),
        ]
    )
    # Expected rows are (step size, objective) trials or (design, objective) evaluations.
    for row in expected:
        assert np.any(np.all(np.isclose(drawn, row, rtol=0.0, atol=1e-12), axis=1))


@pytest.mark.parametrize("plotter", [plot_results, plot_point_optimization_results])
def test_least_squares_default_dashboard_uses_finite_model_points(
    plotter: Callable[..., PlotResult],
) -> None:
    """Dashboards of an unbounded least-squares result evaluate and show only finite points."""
    observed: list[FloatArray] = []

    def residual(points: FloatArray) -> FloatArray:
        """Record a copy of each queried batch and return the residuals points - [2, -1]."""
        observed.append(points.copy())
        return points - [2.0, -1.0]

    result = gauss_newton(LeastSquaresProblem(residual=residual, initial_design=np.zeros(2)))
    observed.clear()
    with np.errstate(invalid="raise", divide="raise"):
        plotted = plotter(result)
        plotted.figure.canvas.draw()
    assert observed
    evaluated = np.vstack(observed)
    assert np.all(np.isfinite(evaluated))
    assert np.min(evaluated[:, 0]) <= np.min(result.point_history[:, 0])
    assert np.max(evaluated[:, 0]) >= np.max(result.point_history[:, 0])
    # The bounds stay infinite; the recorded path supplies the finite display extents.
    assert np.all(np.isneginf(result.problem.bounds.lower))
    assert np.all(np.isposinf(result.problem.bounds.upper))
    for axis in plotted.axes:
        assert np.all(np.isfinite(axis.get_xlim()))
        assert np.all(np.isfinite(axis.get_ylim()))


def test_unbounded_normalization_uses_history_range_per_coordinate() -> None:
    """Normalization uses each bound interval or, for an unbounded coordinate, its history range."""
    result = _recorded_result(
        [[10.0, 0.0, 7.0, 5.0], [15.0, 1.0, 7.0, 5.0], [20.0, 2.0, 7.0, 5.0]],
        [-np.inf, 0.0, 7.0, 0.0],
        [np.inf, 4.0, 7.0, np.inf],
    )
    with np.errstate(invalid="raise", divide="raise"):
        plotted = plot_point_optimization_results(result)
        plotted.figure.canvas.draw()
    normalized_axis = plotted.axes[2]
    # Column 0 uses its history range [10, 20] and column 1 its bounds [0, 4].
    # The fixed column and the stationary one-sided column normalize to zero.
    expected = ([0.0, 0.5, 1.0], [0.0, 0.25, 0.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    for line, values in zip(normalized_axis.lines, expected, strict=True):
        np.testing.assert_allclose(line.get_ydata(), values, atol=1e-12)
    for axis in plotted.axes:
        assert np.all(np.isfinite(axis.get_ylim()))


def test_history_only_dashboard_does_not_evaluate_unbounded_normalization() -> None:
    """History-only panels do no invalid arithmetic for unbounded coordinates."""
    result = _recorded_result([[0.0, 0.0], [2.0, -1.0]], [-np.inf, -np.inf], [np.inf, np.inf])
    with np.errstate(invalid="raise", divide="raise"):
        plotted = plot_point_optimization_results(
            result,
            make_normalized_design_variable_plots=False,
            make_individual_design_variable_plots=False,
            pairwise_projections=False,
            show_contour=False,
            show_surface=False,
            show_constraints=False,
        )
        plotted.figure.canvas.draw()
    assert len(plotted.axes) == 2
    np.testing.assert_allclose(plotted.axes[0].lines[0].get_ydata(), [0.0, 2.0], atol=1e-12)


@pytest.mark.parametrize(
    "lower,upper,points",
    [
        (0.0, np.inf, [[2.0], [3.0]]),
        (-np.inf, 0.0, [[-3.0], [-1.0]]),
        (-np.inf, np.inf, [[2.0], [3.0]]),
        (-np.inf, 0.0, [[0.0]]),
        (0.0, np.inf, [[0.0]]),
        (-np.inf, np.inf, [[7.0]]),
    ],
)
def test_missing_display_bounds_use_finite_history_extent(
    lower: float,
    upper: float,
    points: list[list[float]],
) -> None:
    """Design-variable panels enclose the history, keep finite bound faces, and have width."""
    plotted = plot_point_optimization_results(
        _recorded_result(points, [lower], [upper]),
        design_variable_names=("x",),
        show_contour=False,
        show_surface=False,
        make_individual_design_variable_plots=True,
    )
    axis = next(axis for axis in plotted.axes if axis.get_ylabel() == "x")
    display_lower, display_upper = axis.get_ylim()
    assert np.isfinite(display_lower) and np.isfinite(display_upper)
    assert display_lower < display_upper
    assert display_lower <= min(point[0] for point in points)
    assert display_upper >= max(point[0] for point in points)
    if np.isfinite(lower):
        assert display_lower == pytest.approx(lower, abs=1e-12)
    if np.isfinite(upper):
        assert display_upper == pytest.approx(upper, abs=1e-12)


def _recording_result(
    points: list[list[float]], lower: list[float], upper: list[float], evaluated: list[FloatArray]
) -> OptimizationResult:
    """Return a recorded sum-of-squares result whose objective appends each evaluated batch."""

    def objective(samples: FloatArray) -> FloatArray:
        """Record a copy of the samples and return their sums of squares."""
        # A copy is immune to later reuse of the grid buffer.
        evaluated.append(samples.copy())
        return np.sum(samples**2, axis=1)

    result = _recorded_result(points, lower, upper)
    return replace(result, problem=replace(result.problem, objective=objective))


@pytest.mark.parametrize(("use_bounds", "expected"), [(True, [-10.0, 10.0]), (False, [1.0, 2.0])])
def test_contour_grid_spans_finite_bounds_or_the_recorded_history(
    use_bounds: bool, expected: list[float]
) -> None:
    """The contour grid spans the finite bounds [-10, 10] or, on request, the history [1, 2]."""
    evaluated: list[FloatArray] = []
    result = _recording_result([[1.0, 1.0], [2.0, 2.0]], [-10.0, -10.0], [10.0, 10.0], evaluated)
    plot_point_optimization_results(
        result, show_surface=False, contour_resolution=5, contour_use_design_space_limits=use_bounds
    )
    grid = np.vstack(evaluated)
    for coordinate in range(2):
        assert_allclose(
            [np.min(grid[:, coordinate]), np.max(grid[:, coordinate])], expected, atol=1e-12
        )


def test_constraint_boundaries_reuse_the_constraint_values_of_the_merit_grid() -> None:
    """Merit contours and their constraint boundaries evaluate the constraint once per grid row."""
    rows: list[int] = []

    def inequality(samples: FloatArray) -> FloatArray:
        """Record the batch size and return the residual ``x + y - 1``."""
        rows.append(samples.shape[0])
        return samples[:, 0] + samples[:, 1] - 1.0

    recorded = _recorded_result([[1.0, 1.0], [0.5, 0.5]], [-2.0, -2.0], [2.0, 2.0])
    result = replace(
        recorded,
        problem=replace(recorded.problem, constraints=NonlinearConstraints(inequality=inequality)),
        # Recorded evaluation options make the background the merit, which needs the constraint.
        evaluation_options=EvaluationOptions(),
    )
    # A zero arrow scale requests no gradient rows, so only the 5 x 5 grid calls the constraint.
    plot = plot_point_optimization_results(
        result, show_surface=False, contour_resolution=5, gradient_arrow_scale=0.0
    )
    assert sum(rows) == 25
    # x + y - 1 changes sign on [-2, 2] x [-2, 2], so a boundary is drawn.
    assert any(
        item.get_label() == "inequality boundary 1"
        for axis in plot.axes
        for item in axis.collections
        if isinstance(item, QuadContourSet)
    )


@pytest.mark.parametrize("use_bounds", [True, False])
def test_contour_grid_respects_one_sided_and_fixed_domains(use_bounds: bool) -> None:
    """Contour padding never samples beyond a finite bound face or a fixed coordinate."""
    evaluated: list[FloatArray] = []
    result = _recording_result([[0.0, 7.0]], [0.0, 7.0], [np.inf, 7.0], evaluated)
    plot_point_optimization_results(
        result, show_surface=False, contour_resolution=5, contour_use_design_space_limits=use_bounds
    )
    grid = np.vstack(evaluated)
    assert np.all(np.isfinite(grid))
    assert np.min(grid[:, 0]) >= 0.0
    assert np.max(grid[:, 0]) > 0.0
    assert_allclose(grid[:, 1], 7.0, atol=1e-12)


@pytest.mark.parametrize("plotter", [plot_results, plot_point_optimization_results])
def test_stationary_unbounded_history_has_drawable_contours(
    plotter: Callable[..., PlotResult],
) -> None:
    """A stationary unbounded history still gets finite, nondegenerate contour views."""
    result = _recorded_result([[2.0, -1.0]], [-np.inf, -np.inf], [np.inf, np.inf])
    if plotter is plot_point_optimization_results:
        plotted = plotter(
            result,
            show_surface=False,
            contour_resolution=12,
            contour_levels=(4.9, 5.1),
            style_options=ProgressStyleOptions(contour={"gid": "stationary"}),
        )
    else:
        plotted = plotter(result)
    plotted.figure.canvas.draw()
    vertices = contour_vertices(plotted.axes)
    assert np.all(np.isfinite(vertices))
    # Filled bands have one path per band, not per level; the line sets carry the levels.
    contours = [
        artist
        for axis in plotted.axes
        for artist in axis.collections
        if isinstance(artist, QuadContourSet) and not artist.filled
    ]
    if plotter is plot_point_optimization_results:
        assert any(
            artist.colorbar is not None
            for axis in plotted.axes
            for artist in axis.collections
            if isinstance(artist, QuadContourSet)
        )
    for contour in contours:
        for level, path in zip(contour.levels, contour.get_paths(), strict=True):
            if path.vertices.size:
                # Quadratic interpolation on this stationary display grid has error < 1e-3.
                np.testing.assert_allclose(
                    np.sum(path.vertices**2, axis=1), level, atol=1e-3, rtol=0.0
                )
    for axis in plotted.axes:
        assert np.ptp(axis.get_xlim()) > 0.0
        assert np.ptp(axis.get_ylim()) > 0.0
        assert np.all(np.isfinite(axis.get_xlim()))
        assert np.all(np.isfinite(axis.get_ylim()))


# The linear program takes no start design; the quadratic program starts at (0.8, 0.7).
@pytest.mark.parametrize(
    "solver,start,power,expected",
    [
        (optimization_linear_programming, (), 1, [[0, 1.5, 3], [3, 4.5, 6], [6, 7.5, 9]]),
        (
            optimization_quadratic_programming,
            ([0.8, 0.7],),
            2,
            [[0, 0.75, 3], [1.5, 2.25, 4.5], [6, 6.75, 9]],
        ),
    ],
)
def test_program_callback_options_reach_generic_landscape_and_rendering(
    solver: Callable[..., OptimizationResult],
    start: tuple[list[float], ...],
    power: int,
    expected: list[list[float]],
) -> None:
    """Program callback options reach the recovered model and its hidden-figure dashboard."""

    def objective(points: FloatArray, *, scale: float, degree: int) -> FloatArray:
        """Return ``scale * (x0**degree + 2 * x1**degree)`` for each row."""
        return scale * (points[:, 0] ** degree + 2 * points[:, 1] ** degree)

    def constraints(
        points: FloatArray, *, x_limit: float, y_target: float
    ) -> tuple[FloatArray, FloatArray]:
        """Return the residuals ``x0 - x_limit`` and ``x1 - y_target``."""
        return points[:, 0] - x_limit, points[:, 1] - y_target

    caller, caller_axes = plt.subplots()
    caller_line = caller_axes.plot([0, 1], [2, 3])[0]
    result = solver(
        objective,
        *start,
        [0, 0],
        [1, 1],
        constraints,
        objective_options={"scale": 3, "degree": power},
        constraint_options={"x_limit": 0.4, "y_target": 0.6},
    )
    # Grid rows hold y = 0, 0.5, 1 and columns hold x = 0, 0.5, 1; values are 3 * (x**p + 2 * y**p).
    x_grid, y_grid = np.meshgrid([0.0, 0.5, 1.0], [0.0, 0.5, 1.0])
    values = result.problem.objective(np.column_stack((x_grid.ravel(), y_grid.ravel())))
    assert_allclose(np.reshape(values, (3, 3)), expected, atol=1e-9)
    residuals = result.problem.evaluate_constraints(np.array([[0.0, 0.0], [1.0, 1.0]]))
    assert_allclose(residuals.inequality, [[-0.4], [0.6]], atol=1e-9)
    assert_allclose(residuals.equality, [[-0.6], [0.4]], atol=1e-9)
    rendered = plot_point_optimization_results(
        result,
        contour_resolution=3,
        show_constraints=True,
        plot_options=PlotOptions(figure_options={"visible": False}),
    )
    assert any(axes.has_data() for axes in rendered.axes)
    assert not rendered.figure.get_visible()
    assert plt.fignum_exists(caller.number)
    assert_allclose(caller_line.get_ydata(), [2, 3], atol=1e-12)


def test_omitted_gradient_evidence_is_unavailable() -> None:
    """Gradient plots reject omitted derivatives instead of drawing measured zero gradients."""
    result = steepest_descent(
        OptimizationProblem.from_bounds(lambda points: points[:, 0] ** 2, [[0.0]], [-2.0], [2.0]),
        options=LocalOptions(max_iterations=1, retain_derivatives=False),
    )
    with pytest.raises(ValueError, match="gradient evidence"):
        plot_gradients(result)


def _pareto_result() -> MultiobjectiveOptimizationResult:
    """Return a two-point Pareto archive and a distinct three-member final population."""
    return MultiobjectiveOptimizationResult(
        problem=single_step_result().problem,
        pareto_designs=np.array([[0.75], [0.25]]),
        pareto_objectives=np.array([[0.75, 0.25], [0.25, 0.75]]),
        status=OptimizationStatus.STOPPED,
        success=False,
        message="controlled tradeoffs",
        n_iterations=0,
        counts=EvaluationCounts(),
        # A population distinct from the archive detects a plot that draws the wrong set.
        final_population=np.array([[0.0], [0.5], [1.0]]),
        final_population_objectives=np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]),
        final_population_constraints=ConstraintValues.empty(3),
    )


def test_hidden_pareto_population_keeps_sorted_archive_front() -> None:
    """Without the population, the first line is the archive front sorted by objective one."""
    plotted = plot_point_multiobjective_optimization_results(
        _pareto_result(), show_population=False
    )
    np.testing.assert_allclose(plotted.axes[0].lines[0].get_xdata(), [0.25, 0.75], atol=1e-12)
    np.testing.assert_allclose(plotted.axes[0].lines[0].get_ydata(), [0.75, 0.25], atol=1e-12)


def test_pareto_design_axis_limits_need_finite_displayed_bounds() -> None:
    """Design-space axis limits reject an infinite displayed bound early and allow hidden ones."""
    two_columns = replace(
        _pareto_result(),
        problem=OptimizationProblem.from_bounds(
            lambda points: np.column_stack((points[:, 0], 1.0 - points[:, 0])),
            [0.5, 0.5],
            [0.0, 0.0],
            [np.inf, 1.0],
        ),
        pareto_designs=np.array([[0.75, 0.1], [0.25, 0.2]]),
        final_population=np.array([[0.5, 0.5]]),
        final_population_objectives=np.array([[0.5, 0.5]]),
        final_population_constraints=ConstraintValues.empty(1),
    )
    figures = set(plt.get_fignums())
    # The panel shows both columns, so the infinite upper bound of column 0 cannot be a limit.
    with pytest.raises(ValueError, match="finite bounds of the displayed design coordinates"):
        plot_point_multiobjective_optimization_results(
            two_columns, use_design_space_as_axis_limits=True
        )
    assert set(plt.get_fignums()) == figures
    fitted = plot_point_multiobjective_optimization_results(
        two_columns, use_design_space_as_axis_limits=False
    )
    assert len(fitted.axes) == 2

    # Only the first two columns are displayed, so the infinite bound of column 2 is allowed.
    three_columns = replace(
        two_columns,
        problem=OptimizationProblem.from_bounds(
            lambda points: np.column_stack((points[:, 0], 1.0 - points[:, 0])),
            [0.5, 0.5, 1.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, np.inf],
        ),
        pareto_designs=np.array([[0.75, 0.1, 2.0], [0.25, 0.2, 3.0]]),
        final_population=np.array([[0.5, 0.5, 1.0]]),
    )
    bounded = plot_point_multiobjective_optimization_results(
        three_columns, use_design_space_as_axis_limits=True
    )
    assert_allclose(bounded.axes[1].get_xlim(), (0.0, 1.0), atol=1e-12)
    assert_allclose(bounded.axes[1].get_ylim(), (0.0, 1.0), atol=1e-12)


def test_pareto_objective_legend_fits_its_column_without_shrinking_the_panel() -> None:
    """The three-entry objective legend fits in the panel column and does not narrow the panel."""
    # A dense archive of 41 designs has no joining line, so the legend lists the archive and
    # the archived and not archived final members.
    first = np.linspace(0.0, 1.0, 41)
    objectives = np.column_stack((first, (1.0 - np.sqrt(first)) ** 2))
    result = replace(
        _pareto_result(),
        problem=OptimizationProblem.from_bounds(
            lambda points: np.column_stack((points[:, 0], (1.0 - np.sqrt(points[:, 0])) ** 2)),
            [0.5, 0.0],
            [0.0, -1.0],
            [1.0, 1.0],
        ),
        pareto_designs=np.column_stack((first, np.zeros(41))),
        pareto_objectives=objectives,
        final_population=np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.5]]),
        final_population_objectives=np.vstack((objectives[[0, -1]], [[0.6, 0.6]])),
        final_population_constraints=ConstraintValues.empty(3),
    )
    plotted = plot_point_multiobjective_optimization_results(result)
    objective_axis, design_axis = plotted.axes
    legend = objective_axis.get_legend()
    assert legend is not None
    assert len(legend.get_texts()) == 3
    plotted.figure.draw_without_rendering()
    assert objective_axis.get_window_extent().width >= 0.95 * design_axis.get_window_extent().width
    box = legend.get_window_extent()
    assert box.x0 >= 0.0
    assert box.x1 <= plotted.figure.bbox.width
    # The legend fits in the grid column of the panel: half the figure width.
    assert box.width <= 0.5 * plotted.figure.bbox.width


def test_public_constraint_boundaries_return_labeled_geometry_in_given_axes() -> None:
    """Constraint boundaries draw labeled, styled geometry into the given axes only."""
    _, axis = plt.subplots()
    existing_line = axis.plot([-2.0, 2.0], [1.5, 1.5])[0]
    _, other_axis = plt.subplots()
    # A nonsquare grid detects wrong row ordering.
    x_grid, y_grid = np.meshgrid(np.linspace(-2.0, 2.0, 7), np.linspace(-1.0, 1.0, 5))
    inequality, equality = plot_constraint_boundaries_2d(
        axis,
        x_grid,
        y_grid,
        np.column_stack((x_grid.ravel() - 0.25, y_grid.ravel() + 0.5)),
        x_grid.ravel() - y_grid.ravel(),
    )

    assert len(inequality) == 2
    assert len(equality) == 1
    assert [handle.get_label() for handle in inequality] == [
        "inequality boundary 1",
        "inequality boundary 2",
    ]
    assert equality[0].get_label() == "equality boundary 1"
    for handle, coordinate, expected in ((inequality[0], 0, 0.25), (inequality[1], 1, -0.5)):
        vertices = np.vstack([path.vertices for path in handle.get_paths() if path.vertices.size])
        assert_allclose(vertices[:, coordinate], expected, atol=1e-12)
        assert handle.axes is axis
        assert handle.get_gid() == "OptimizationInequalityConstraintBoundary"
        assert_allclose(handle.get_edgecolors(), [to_rgba(NEUTRAL_COLOR)], atol=1e-12)
        assert_allclose(handle.get_linewidths(), [1.6], atol=1e-12)
    vertices = np.vstack([path.vertices for path in equality[0].get_paths() if path.vertices.size])
    assert_allclose(vertices[:, 0] - vertices[:, 1], 0.0, atol=1e-12)
    assert equality[0].get_gid() == "OptimizationEqualityConstraintBoundary"
    assert_allclose(equality[0].get_edgecolors(), [to_rgba(item_color(3))], atol=1e-12)
    assert existing_line in axis.lines
    assert not other_axis.collections
    assert plt.gca() is other_axis


def test_public_constraint_boundaries_accept_absent_constraint_kinds() -> None:
    """Absent constraint kinds give empty handle tuples, also in an equality-only plot."""
    _, axis = plt.subplots()
    x_grid, y_grid = np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 1.0])
    assert plot_constraint_boundaries_2d(axis, x_grid, y_grid, [], None) == ((), ())
    inequality, equality = plot_constraint_boundaries_2d(
        axis, x_grid, y_grid, equality_values=x_grid.ravel()
    )
    assert inequality == ()
    assert len(equality) == 1
    assert equality[0].get_label() == "equality boundary 1"


def test_public_constraint_boundaries_reject_misaligned_values_before_drawing() -> None:
    """Residual rows that do not match the grid raise before the axes change."""
    _, axis = plt.subplots()
    x_grid, y_grid = np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 1.0])
    with pytest.raises(ValueError):
        plot_constraint_boundaries_2d(axis, x_grid, y_grid, np.ones((5, 1)))
    assert not axis.collections


def test_legend_style_keeps_explicit_custom_symbol_labels() -> None:
    """Legend symbols follow the line style, and explicit custom handles keep their labels."""
    styled = plot_point_optimization_results(
        single_step_result(),
        show_contour=False,
        show_surface=False,
        plot_options=PlotOptions(
            line_options={"color": "purple"}, legend_options={"loc": "upper right"}
        ),
    )
    styled_legend = styled.axes[0].get_legend()
    assert styled_legend is not None
    assert_allclose(to_rgba(styled_legend.get_lines()[0].get_color()), to_rgba("purple"))
    symbol = Line2D([], [], label="Custom evidence")
    plotted = plot_point_optimization_results(
        single_step_result(),
        show_contour=False,
        show_surface=False,
        plot_options=PlotOptions(legend_options={"handles": [symbol]}),
    )
    legend = plotted.axes[0].get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == ["Custom evidence"]


def _counted_gradient_trace() -> tuple[OptimizationResult, list[int]]:
    """Return the two-variable gradient trace whose objective records batch sizes, and the list."""
    rows: list[int] = []
    result = gradient_trace_result(2)

    def counted(points: FloatArray) -> FloatArray:
        """Record the row count and return the sum of squares of each row."""
        rows.append(points.shape[0])
        return np.sum(points**2, axis=1)

    # The trace records no evaluation options, so every background and reference gradient
    # calls this objective. Its first record keeps the gradient [1.6, 1.6] at [0.8, 0.8].
    return replace(result, problem=replace(result.problem, objective=counted)), rows


def _gradient_arrows(plot: PlotResult) -> list[Quiver]:
    """Return the dashboard quivers with the identifier ``"summary-gradient-arrow"``."""
    return [
        artist
        for axis in plot.axes
        for artist in axis.collections
        if isinstance(artist, Quiver) and artist.get_gid() == "summary-gradient-arrow"
    ]


def _legend_texts(plot: PlotResult) -> list[str]:
    """Return the legend entry texts of all axes, in axes order, with line breaks as spaces."""
    texts: list[str] = []
    for axis in plot.axes:
        legend = axis.get_legend()
        if legend is not None:
            texts.extend(" ".join(text.get_text().split("\n")) for text in legend.get_texts())
    return texts


def test_retained_gradient_policy_draws_the_first_saved_gradient_without_callbacks() -> None:
    """The retained policy draws the first saved gradient at its origin without objective calls."""
    result, rows = _counted_gradient_trace()
    plotted = plot_point_optimization_results(
        result, gradient_policy="retained", contour_resolution=5, show_surface=False
    )
    (arrow,) = _gradient_arrows(plotted)
    assert_allclose(np.ravel([arrow.X, arrow.Y]), [0.8, 0.8], atol=1e-12)
    # The displacement 0.25 * 2 * g / ||g|| = [0.3536, 0.3536] would leave the grid box
    # [-1, 1]**2 at 1, so the arrow shortens to [0.2, 0.2].
    assert_allclose(np.ravel([arrow.U, arrow.V]), [0.2, 0.2], atol=1e-12)
    assert "retained gradient, iteration 1 (ascent, schematic)" in _legend_texts(plotted)
    # The 5-by-5 grid costs 25 objective rows; the retained and empty policies add none.
    assert sum(rows) == 25

    rows.clear()
    hidden = plot_point_optimization_results(
        result, gradient_policy="none", contour_resolution=5, show_surface=False
    )
    assert not _gradient_arrows(hidden)
    assert sum(rows) == 25

    rows.clear()
    plot_point_optimization_results(result, contour_resolution=5, show_surface=False)
    # The default reference policy adds its finite-difference probes.
    assert sum(rows) > 25


def test_retained_policy_draws_a_tiny_nonzero_gradient() -> None:
    """A saved gradient of 1e-170 entries is drawn along its direction despite norm underflow."""
    result = gradient_trace_result(2)
    first, *rest = result.history
    assert isinstance(first, GradientIteration)
    # The squared norm of [1e-170, 1e-170] underflows to zero, but the direction is that of
    # [1.6, 1.6], so the arrow matches the retained-policy test.
    tiny = replace(result, history=(replace(first, gradient=np.array([1e-170, 1e-170])), *rest))
    plotted = plot_point_optimization_results(
        tiny, gradient_policy="retained", contour_resolution=5, show_surface=False
    )
    (arrow,) = _gradient_arrows(plotted)
    assert_allclose(np.ravel([arrow.X, arrow.Y]), [0.8, 0.8], atol=1e-12)
    assert_allclose(np.ravel([arrow.U, arrow.V]), [0.2, 0.2], atol=1e-12)
    assert "retained gradient, iteration 1 (ascent, schematic)" in _legend_texts(plotted)


def test_retained_policy_skips_unusable_gradients() -> None:
    """An empty saved gradient draws no retained arrow and no legend entry."""
    # Without retained derivatives, each gradient has shape (0,): unavailable, not zero.
    result = steepest_descent(
        quadratic_problem(2), options=LocalOptions(max_iterations=1, retain_derivatives=False)
    )
    plotted = plot_point_optimization_results(
        result, gradient_policy="retained", contour_resolution=5, show_surface=False
    )
    assert not _gradient_arrows(plotted)
    assert not any("gradient" in text for text in _legend_texts(plotted))


def test_gradient_options_require_the_reference_policy() -> None:
    """Gradient options without the reference policy, and unknown policy names, raise ValueError."""
    with pytest.raises(ValueError, match="requires gradient_policy='reference'"):
        plot_point_optimization_results(
            gradient_trace_result(),
            gradient_policy="retained",
            gradient_options=ReferenceGradientOptions(),
            show_surface=False,
        )
    with pytest.raises(ValueError, match="gradient_policy must be"):
        plot_point_optimization_results(
            gradient_trace_result(),
            gradient_policy="retain",  # type: ignore[arg-type]
            show_surface=False,
        )


def test_pairwise_projections_draw_selected_pairs_colored_by_recorded_objective() -> None:
    """Pairwise panels project recorded designs on the selected pairs, colored by objective."""
    result = gradient_trace_result(3)
    plotted = plot_point_optimization_results(
        result, pairwise_projections=True, selected_pairs=[(0, 2)]
    )
    pairwise = [axis for axis in plotted.axes if str(axis.get_gid()).startswith("pairwise-")]
    assert [axis.get_gid() for axis in pairwise] == ["pairwise-0-2"]
    (markers,) = [
        collection
        for collection in pairwise[0].collections
        if collection.get_gid() == "pairwise-projection"
    ]
    assert_allclose(markers.get_offsets(), result.point_history[:, [0, 2]], atol=1e-12)
    assert_allclose(np.asarray(markers.get_array()), result.objective_history, atol=1e-12)

    # Without a selection, the panels follow the unordered pairs in combination order.
    every_pair = plot_point_optimization_results(result)
    assert [
        axis.get_gid() for axis in every_pair.axes if str(axis.get_gid()).startswith("pairwise-")
    ] == ["pairwise-0-1", "pairwise-0-2", "pairwise-1-2"]


def test_history_tick_cap_keeps_both_end_coordinates() -> None:
    """A history tick cap labels only recorded iterations and keeps the first and the last."""
    # Three ticks take positions 0, 1.5, and 3 of the sorted iterations [0, 1, 3, 6]; 1.5 rounds
    # up to 2, so the ticks are [0, 3, 6]. The same case is in G133-history-ticks.json.
    for cap, expected in ((3, [0.0, 3.0, 6.0]), (10, [0.0, 1.0, 3.0, 6.0])):
        plotted = plot_point_optimization_results(
            sparse_gradient_result(),
            show_contour=False,
            show_surface=False,
            maximum_history_ticks=cap,
        )
        objective_axis = plotted.axes[1]
        assert objective_axis.get_ylabel() == "objective"
        assert_allclose(objective_axis.get_xticks(), expected, atol=1e-12)


@pytest.mark.parametrize(
    "keywords",
    [
        {"pairwise_projections": False, "selected_pairs": [(0, 1)]},
        {"pairwise_projections": True, "selected_pairs": [(0, 0)]},
        {"maximum_history_ticks": 1},
    ],
)
def test_pairwise_and_tick_options_reject_invalid_values(keywords: dict[str, object]) -> None:
    """Pairs without the switch, a repeated pair index, or a tick cap below two raise ValueError."""
    with pytest.raises(ValueError):
        plot_point_optimization_results(
            gradient_trace_result(),
            show_contour=False,
            show_surface=False,
            **keywords,  # type: ignore[arg-type]
        )


def test_design_variable_summaries_draw_one_three_panel_figure_per_variable(
    tmp_path: Path,
) -> None:
    """Summaries draw one three-panel figure per variable and reject a single-file save path."""
    result = gradient_trace_result(2)
    summaries = plot_point_design_variable_summaries(result)
    assert len(summaries) == 2
    assert len({id(summary.figure) for summary in summaries}) == 2
    for variable, summary in enumerate(summaries):
        assert len(summary.axes) == 3
        # Each coordinate moves 0.8, 0.5, 0.2, so final minus current is [-0.6, -0.3, 0].
        history = result.point_history[:, variable]
        assert_allclose(summary.axes[1].lines[0].get_ydata(), history[-1] - history, atol=1e-12)
    figures = set(plt.get_fignums())
    # One file path cannot hold several figures, so the call raises before drawing.
    with pytest.raises(ValueError, match="save_path must name a folder"):
        plot_point_design_variable_summaries(
            result, plot_options=PlotOptions(save_path=tmp_path / "summary.png")
        )
    assert set(plt.get_fignums()) == figures


@pytest.mark.parametrize(
    ("start", "step", "expected"),
    [
        (0.0, 0.25, ["0", "0.25", "0.50", "0.75", "1"]),
        (0.0, 2.5, ["0", "2.5", "5", "7.5", "10"]),
        (
            1e8,
            0.25,
            ["100000000", "100000000.25", "100000000.50", "100000000.75", "100000001"],
        ),
        (
            1e14,
            0.25,
            [f"1000000000000{tail}" for tail in ("00", "00.25", "00.50", "00.75", "01")],
        ),
    ],
)
def test_fixed_decimal_ticks_write_each_tick_of_a_fractional_step_exactly(
    start: float, step: float, expected: list[str]
) -> None:
    """Tick and colorbar labels share the decimals of a step such as 0.25; whole ticks have none."""
    from matplotlib.ticker import FixedLocator

    from designoptpy.point.plotting.results import _end_value_ticks, _FixedDecimalTicks

    ticks = [start + step * index for index in range(5)]
    figure, axis = plt.subplots()
    try:
        axis.xaxis.set_major_locator(FixedLocator(ticks))
        formatter = _FixedDecimalTicks(axis.xaxis)
        assert [formatter(tick, None) for tick in ticks] == expected
        image = axis.imshow([[start, ticks[-1]]], vmin=start - step, vmax=ticks[-1] + step)
        colorbar = figure.colorbar(image)
        colorbar.set_ticks(ticks)
        _end_value_ticks(colorbar, start - step, ticks[-1] + step)
        inner = [label.get_text() for label in colorbar.ax.get_yticklabels()[1:-1]]
        assert inner == expected
    finally:
        plt.close(figure)


def test_negative_colorbar_end_labels_keep_the_tick_decimals() -> None:
    """The end labels of a negative colorbar range are padded to the tick decimals (#34)."""
    from designoptpy.point.plotting.results import _end_value_ticks

    figure, axis = plt.subplots()
    try:
        image = axis.imshow([[-1.8, -1.5]], vmin=-1.8, vmax=-1.5)
        colorbar = figure.colorbar(image)
        _end_value_ticks(colorbar, -1.8, -1.5)
        labels = [label.get_text() for label in colorbar.ax.get_yticklabels()]
        assert (labels[0], labels[-1]) == ("$-1.80$", "$-1.50$")
        assert "$-1.75$" in labels
    finally:
        plt.close(figure)


def test_ticks_below_a_step_of_one_thousandth_share_one_decimal_count() -> None:
    """Ticks 1, 1.00025, ..., 1.001 read as five distinct numbers with one decimal count."""
    from matplotlib.ticker import FixedLocator

    from designoptpy.point.plotting.results import _FixedDecimalTicks

    ticks = [1.0 + 0.00025 * index for index in range(5)]
    figure, axis = plt.subplots()
    try:
        axis.xaxis.set_major_locator(FixedLocator(ticks))
        formatter = _FixedDecimalTicks(axis.xaxis)
        labels = [formatter(tick, None) for tick in ticks]
        assert labels == ["1", "1.00025", "1.00050", "1.00075", "1.00100"]
    finally:
        plt.close(figure)


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (0.0015, 0.0018, ("0.00150", "0.00175", "0.00180")),
        (1.5e-5, 1.8e-5, tuple(rf"${text} \times 10^{{-5}}$" for text in ("1.50", "1.75", "1.80"))),
        (
            -1.8e-5,
            -1.5e-5,
            tuple(rf"${text} \times 10^{{-5}}$" for text in ("-1.80", "-1.75", "-1.50")),
        ),
    ],
)
def test_small_colorbar_ranges_pad_the_end_labels_to_the_tick_decimals(
    low: float, high: float, expected: tuple[str, str, str]
) -> None:
    """Below a step of 0.001, the colorbar ends have the decimals and power of the inner ticks."""
    from matplotlib.ticker import MaxNLocator

    from designoptpy.point.plotting.results import _end_value_ticks

    figure, axis = plt.subplots()
    try:
        image = axis.imshow([[low, high]], vmin=low, vmax=high)
        colorbar = figure.colorbar(image)
        colorbar.ax.yaxis.set_major_locator(MaxNLocator(nbins=10, steps=[1, 2, 5, 10]))
        _end_value_ticks(colorbar, low, high)
        labels = [label.get_text() for label in colorbar.ax.get_yticklabels()]
        assert (labels[0], labels[-1]) == (expected[0], expected[2])
        assert expected[1] in labels
    finally:
        plt.close(figure)


def test_dashboard_counts_a_record_omitted_from_several_panels_once() -> None:
    """On a logarithmic iteration axis, the start record leaves every history panel once."""
    plot = plot_point_optimization_results(
        two_step_result(quadratic_problem(2)), line_type="semilogx", show_contour=False
    )
    try:
        note = plot.figure.get_supxlabel()
        assert "records shown: 2;" in note
        assert "omitted from at least one panel as nonpositive on a log axis: 1" in note
    finally:
        plt.close(plot.figure)


def test_equal_value_ring_takes_the_caller_path_style() -> None:
    """The open ring around an equal start value takes the caller's marker, size, and color."""
    from designoptpy.point.plotting.base import NESTED_MARKER_LABEL

    plot = plot_point_optimization_results(
        two_step_result(quadratic_problem(2)),
        show_contour=False,
        style_options=ProgressStyleOptions(
            path={"marker": "D", "markersize": 10.0, "markeredgecolor": "black"}
        ),
    )
    try:
        (ring,) = [
            item for item in plot.axes[0].collections if item.get_label() == NESTED_MARKER_LABEL
        ]
        assert isinstance(ring, PathCollection)
        assert_allclose(ring.get_sizes(), [(10.0 * 1.5) ** 2])
        assert_allclose(ring.get_edgecolor()[0], to_rgba("black"))
    finally:
        plt.close(plot.figure)


@pytest.mark.parametrize(
    "path",
    [{"markevery": []}, {"markevery": [1]}, {"visible": False}, {"marker": "None"}],
    ids=["no-marker-rows", "start-not-marked", "hidden", "no-marker"],
)
def test_equal_value_ring_needs_a_drawn_marker_of_both_histories(path: dict[str, object]) -> None:
    """No equal-value ring appears where the histories draw no marker at the shared value."""
    from designoptpy.point.plotting.base import NESTED_MARKER_LABEL, _plot_variable_histories

    figure, axis = plt.subplots()
    try:
        _plot_variable_histories(
            axis,
            np.arange(3.0),
            np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 3.0]]),
            ("a", "b"),
            options=path,
        )
        assert not [c for c in axis.collections if c.get_label() == NESTED_MARKER_LABEL]
    finally:
        plt.close(figure)


@pytest.mark.parametrize(
    "every",
    [
        None,
        2,
        (2, -1),
        (-1, 1),
        (1, 2),
        slice(None, None, -1),
        slice(-2, None),
        slice(0, 0),
        [2, 0],
        [-1],
        [],
        [True, False, True, False],
        0.3,
    ],
    ids=str,
)
def test_marker_rows_match_the_markers_that_matplotlib_draws(
    every: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rows that a ``markevery`` selection marks are those where Matplotlib draws markers."""
    from matplotlib.backend_bases import GraphicsContextBase
    from matplotlib.path import Path as MarkerPath
    from matplotlib.transforms import Transform

    from designoptpy.point.plotting.base import _drawn_marker_rows

    figure, axis = plt.subplots()
    try:
        (line,) = axis.plot(np.arange(4.0), np.zeros(4), marker="o", markevery=every)
        renderer = figure.canvas.get_renderer()
        drawn: list[float] = []
        draw_markers = renderer.draw_markers

        def record(
            gc: GraphicsContextBase,
            marker: MarkerPath,
            marker_transform: Transform,
            path: MarkerPath,
            transform: Transform,
            face: tuple[float, ...] | None = None,
        ) -> None:
            screen = transform.transform(path.vertices)
            drawn.extend(axis.transData.inverted().transform(screen)[:, 0])
            draw_markers(gc, marker, marker_transform, path, transform, face)

        monkeypatch.setattr(renderer, "draw_markers", record)
        line.draw(renderer)
        rows = np.flatnonzero(_drawn_marker_rows(line, 4))
        if isinstance(every, float):
            assert rows.size == 0  # rows by screen distance are not claimed before drawing
        else:
            assert_allclose(sorted(rows), sorted(set(np.round(drawn))), atol=0)
    finally:
        plt.close(figure)


def test_descending_marker_selection_keeps_the_equal_value_ring() -> None:
    """A ``markevery`` pair with a negative step marks the shared start, so its ring stays."""
    from designoptpy.point.plotting.base import NESTED_MARKER_LABEL, _plot_variable_histories

    figure, axis = plt.subplots()
    try:
        _plot_variable_histories(
            axis,
            np.arange(3.0),
            np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 3.0]]),
            ("a", "b"),
            options={"markevery": (2, -1)},
        )
        (ring,) = [c for c in axis.collections if c.get_label() == NESTED_MARKER_LABEL]
        assert_allclose(ring.get_offsets(), [[0.0, 0.0]])
    finally:
        plt.close(figure)


def test_equal_value_ring_resolves_an_automatic_edge_color() -> None:
    """A path ``markeredgecolor="auto"`` gives the ring the edge color of its history marker."""
    from designoptpy.point.plotting.base import NESTED_MARKER_LABEL

    plot = plot_point_optimization_results(
        two_step_result(quadratic_problem(2)),
        show_contour=False,
        style_options=ProgressStyleOptions(path={"markeredgecolor": "auto"}),
    )
    try:
        (ring,) = [c for c in plot.axes[0].collections if c.get_label() == NESTED_MARKER_LABEL]
        first_history = plot.axes[0].lines[0]
        assert_allclose(ring.get_edgecolor()[0], to_rgba(first_history.get_markeredgecolor()))
    finally:
        plt.close(plot.figure)


@pytest.mark.filterwarnings("error:overflow encountered")
def test_equal_start_keeps_its_ring_on_a_span_near_the_float_limit() -> None:
    """Both extremes remain visible and distinct with one ring at the shared start."""
    from designoptpy.point.plotting.base import NESTED_MARKER_LABEL, _plot_variable_histories

    figure, axis = plt.subplots()
    try:
        values = np.array([[0.0, 0.0], [-1e308, 1e308], [1e308, -1e308]])
        _plot_variable_histories(axis, np.arange(3.0), values, ("a", "b"))
        figure.canvas.draw()
        for line, history in zip(axis.lines, values.T, strict=True):
            np.testing.assert_array_equal(line.get_ydata(), history)
        start, low, high = axis.transData.transform(axis.lines[0].get_xydata())[:, 1]
        assert axis.bbox.y0 < low < start < high < axis.bbox.y1
        (ring,) = [c for c in axis.collections if c.get_label() == NESTED_MARKER_LABEL]
        assert_allclose(np.asarray(ring.get_offsets()), [[0.0, 0.0]])
    finally:
        plt.close(figure)


@pytest.mark.parametrize(
    "history", [[1.6e308, 1.7e308, 1.79e308], [-1.79e308, -1.7e308, -1.6e308], [1e308] * 3]
)
@pytest.mark.filterwarnings("error:overflow encountered")
def test_large_one_sided_histories_keep_visible_values_and_ticks(history: list[float]) -> None:
    """Even a constant history near the float limit needs finite margins and distinct ticks."""
    from designoptpy.point.plotting.base import _plot_variable_histories

    figure, axis = plt.subplots()
    try:
        _plot_variable_histories(axis, np.arange(3.0), np.array(history)[:, None], ("a",))
        figure.canvas.draw()
        np.testing.assert_array_equal(axis.lines[0].get_ydata(), history)
        low, high = axis.get_ylim()
        assert low < min(history) <= max(history) < high
        labels = {
            label.get_text()
            for value, label in zip(axis.get_yticks(), axis.get_yticklabels(), strict=True)
            if low <= value <= high
        }
        assert len(labels) >= 2
    finally:
        plt.close(figure)


def test_contour_key_labels_tell_apart_levels_closer_than_sixteen_decimals() -> None:
    """Key levels that 16 decimals do not separate still get distinct labels."""
    from designoptpy.point.plotting.base import _LevelFormatter

    levels = [0.001 + k * 1e-18 for k in range(4)]
    formatter = _LevelFormatter()
    formatter.set_locs(levels)
    labels = [formatter(level) for level in levels]
    assert len(set(labels)) == len(labels)


@pytest.mark.parametrize(
    ("first", "second", "line_type"),
    [
        ([1e6, 1e6 + 1e-2, 1e6 + 2e-2], [1e6 + 1e-4, 1e6 + 3e-2, 1e6 + 1e-2], "line"),
        ([1e-13, 1e-8, 1e-3], [5e-13, 1e-2, 1e-1], "semilogy"),
    ],
    ids=["offset", "log"],
)
def test_values_that_differ_on_the_panel_get_no_equal_value_ring(
    first: list[float], second: list[float], line_type: HistoryRenderer
) -> None:
    """A difference that is visible on the panel gets no ring, also on a large offset or near 0."""
    from designoptpy.point.plotting.base import NESTED_MARKER_LABEL, _plot_variable_histories

    figure, axis = plt.subplots()
    try:
        _plot_variable_histories(
            axis,
            np.arange(3.0),
            np.column_stack([first, second]),
            ("a", "b"),
            line_type=line_type,
        )
        assert not [c for c in axis.collections if c.get_label() == NESTED_MARKER_LABEL]
    finally:
        plt.close(figure)


def test_surface_vertical_axis_shows_the_offset_of_its_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 3D vertical axis draws the offset of its tick labels in a visible color."""
    from matplotlib.text import Text

    drawn: list[str] = []
    original = Text.draw

    def record(self: Text, renderer: object) -> None:
        """Record the text of each drawn label with a visible color."""
        if to_rgba(self.get_color())[3] > 0.0:
            drawn.append(self.get_text())
        original(self, renderer)  # type: ignore[arg-type]

    monkeypatch.setattr(Text, "draw", record)
    problem = OptimizationProblem.from_bounds(
        lambda points: 1e6 + np.sum(points**2, axis=1), [0.8, -0.6], [-1.0, -1.0], [1.0, 1.0]
    )
    plot = plot_point_optimization_results(two_step_result(problem), contour_resolution=5)
    try:
        plot.figure.canvas.draw()
        (surface,) = [axis for axis in plot.figure.axes if isinstance(axis, Axes3D)]
        offset = surface.zaxis.get_offset_text().get_text()
        assert offset
        assert offset in drawn
    finally:
        plt.close(plot.figure)


def test_contour_key_on_a_large_offset_gives_each_level_its_own_label() -> None:
    """Contour key labels of levels on a large offset differ from each other."""
    plot = plot_point_optimization_contour_2d(
        lambda points: 1e6 + np.sum(points**2, axis=1),
        Bounds([-1.0, -1.0], [1.0, 1.0]),
        grid_relative_step_size=0.25,
    )
    try:
        plot.figure.canvas.draw()
        (colorbar_axis,) = plot.axes[0].child_axes
        labels = [label.get_text() for label in colorbar_axis.get_yticklabels()]
        assert len(labels) > 1
        assert len(set(labels)) == len(labels)
    finally:
        plt.close(plot.figure)


def test_design_matrix_keeps_each_row_on_one_scale_and_replays_both_orientations() -> None:
    """The diagonal must preserve retained iteration numbers when playback goes backwards."""
    result = sparse_gradient_result()
    replay = plot_design_matrix(result, selected_variables=[1, 0])
    assert isinstance(replay, AnimationController)
    try:
        top, right, left, bottom = replay.figure.axes[:4]
        limits = [ax.get_ylim() for ax in (top, right, left, bottom)]
        assert limits[0] == limits[1] and limits[2] == limits[3]
        assert replay.slider is not None
        replay.slider.set_val(2)
        x, y = result.point_history[:3].T
        for axis, horizontal, vertical in (
            (top, [0, 1, 3], y),
            (right, x, y),
            (left, y, x),
            (bottom, [0, 1, 3], x),
        ):
            np.testing.assert_array_equal(axis.lines[0].get_xdata(), horizontal)
            np.testing.assert_array_equal(axis.lines[0].get_ydata(), vertical)
        assert [ax.get_ylim() for ax in (top, right, left, bottom)] == limits
    finally:
        replay.close()


def test_still_design_matrix_shows_all_pairs_and_full_history() -> None:
    """A three-variable run must include all six directed pairs and all three timelines."""
    result = _recorded_result([[1.0, 2.0, 3.0], [2.0, 3.0, 1.0]], [0.0] * 3, [5.0] * 3)
    still = plot_design_matrix(result, animate=False)
    assert isinstance(still, PlotResult)
    assert len(still.axes) == 9
    for index, axis in enumerate(still.axes):
        row, column = divmod(index, 3)
        x = [0, 1] if row == column else result.point_history[:, column]
        np.testing.assert_array_equal(axis.lines[0].get_xdata(), x)
        np.testing.assert_array_equal(axis.lines[0].get_ydata(), result.point_history[:, row])
