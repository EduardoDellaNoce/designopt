"""Check result dashboards, contour views, and generic plots against recorded results.

Recorded histories give known iteration coordinates, objective values, and design paths.
Missing or infinite bounds use finite display limits from the recorded history.
Restricted callbacks detect contour or derivative samples outside the model domain.
A failed drawing operation closes its own figures and keeps existing figures open.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.random import default_rng
from numpy.testing import assert_allclose
from point_plot_assertions import assert_xy_data, contour_vertices
from point_plot_fixtures import (
    bayesian_stage_result,
    gradient_trace_result,
    quadratic_problem,
    single_step_result,
    sparse_gradient_result,
    two_step_result,
)

from designopt.core.arrays import FloatArray
from designopt.point import (
    BayesianOptions,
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
    solve_linear_program,
    solve_quadratic_program,
    steepest_descent,
)
from designopt.point.least_squares import LeastSquaresProblem
from designopt.point.methods.gauss_newton import gauss_newton
from designopt.point.plotting import (
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    plot_bayesian,
    plot_gradients,
    plot_line_search,
    plot_point_line_search_progress,
    plot_point_multiobjective_optimization_results,
    plot_point_optimization_contour_2d,
    plot_point_optimization_results,
    plot_population,
    plot_results,
)
from designopt.point.problem import (
    Bounds,
    ConstraintValues,
    NonlinearConstraints,
    OptimizationProblem,
)
from designopt.point.results import (
    EvaluationCounts,
    IterationRecord,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
)


@pytest.fixture(autouse=True)
def owned_figures() -> Iterator[None]:
    """Close only the figures that the current test creates.

    Cleanup runs after success or failure. Figures that existed before the test stay open.
    """
    existing = set(plt.get_fignums())
    try:
        yield
    finally:
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)


def _shifted_bowl(initial: object = np.array([[-1.5, 1.5]])) -> OptimizationProblem:
    """Return a simple bounded two-dimensional bowl."""

    center = np.array([0.25, -0.5])
    return OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - center) ** 2, axis=1),
        initial_design=initial,
        lower=np.array([-2.0, -2.0]),
        upper=np.array([2.0, 2.0]),
        name="quadratic_bowl",
    )


def _active_boundary_problem() -> OptimizationProblem:
    """Return a one-dimensional problem with optimum at the active boundary x=1."""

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
    """Build a scalar quadratic trace with controlled domains and histories."""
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


def _assert_line_data(plot: object, x: object, y: object) -> None:
    """Require a plotted series without depending on artist or panel placement."""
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


def _assert_scatter_data(plot: object, expected: object) -> None:
    """Require the coordinate multiset independently of artist grouping and row order."""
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


def _assert_result_histories(plot: object, result: OptimizationResult) -> None:
    """Require objective and every design-coordinate history in a generic plot."""
    iterations = [0, *(record.iteration for record in result.history)]
    _assert_line_data(plot, iterations, result.objective_history)
    for coordinate in result.point_history.T:
        _assert_line_data(plot, iterations, coordinate)


def test_generic_and_specialized_plots_return_figure_axes() -> None:
    """Local, population, and Bayesian results drive their visualizations."""

    local = steepest_descent(_shifted_bowl(), options=LocalOptions(max_iterations=2))
    population = genetic_algorithm(
        _shifted_bowl(),
        options=GeneticAlgorithmOptions(
            max_iterations=1,
            population_size=6,
            generator=default_rng(70),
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
            generator=default_rng(80),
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
    """The base plot interface accepts Python specialized result subclasses unchanged."""

    local = steepest_descent(_shifted_bowl(), options=LocalOptions(max_iterations=1))
    population = genetic_algorithm(
        _shifted_bowl(),
        options=GeneticAlgorithmOptions(
            max_iterations=1,
            population_size=6,
            generator=default_rng(101),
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
            generator=default_rng(102),
        ),
    )
    linear = solve_linear_program(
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
def test_sparse_dashboard_uses_recorded_iteration_coordinates(plotter: object) -> None:
    """History panels use retained iteration coordinates [0,1,3,6]."""
    plotted = plotter(sparse_gradient_result())
    np.testing.assert_allclose(plotted.axes[0].lines[0].get_xdata(), [0, 1, 3, 6], atol=1e-12)


def test_result_dashboard_controls_surface_constraints_layout_and_renderer() -> None:
    """Independent surface/constraint switches and stairs rendering remain available."""

    result = gradient_trace_result()
    called = 0

    def constraints(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal called
        called += 1
        return points[:, [0]] - 0.25, points[:, [1]] + 0.25

    constrained = plot_point_optimization_results(
        result,
        show_contour=False,
        show_surface=False,
        show_constraints=True,
        constraints=constraints,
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

    surface_samples: list[np.ndarray] = []

    def surface_objective(points: np.ndarray) -> np.ndarray:
        """Retain supplied surface nodes and return their analytic heights."""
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
    """The history renderer and the subplot layout accept only their documented values."""
    with pytest.raises(ValueError, match=keyword):
        plot_point_optimization_results(
            gradient_trace_result(), show_contour=False, show_surface=False, **{keyword: value}
        )


def test_default_dashboard_respects_fixed_design_coordinates() -> None:
    """Both contour sampling and derivative arrows stay inside the model domain."""

    def objective(points: FloatArray) -> FloatArray:
        """Reject perturbations of the fixed coordinate."""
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
    """A model error during contour construction cannot leak pyplot figures."""
    existing = plt.figure()
    previous = set(plt.get_fignums())

    def objective(points: FloatArray) -> FloatArray:
        """Raise a controlled model failure after the plot allocates its figure."""
        raise ValueError("controlled_model_failure")

    with pytest.raises(ValueError, match="controlled_model_failure"):
        plot_results(
            two_step_result(
                OptimizationProblem(objective, [[0.0, 0.0]], Bounds([0.0, 0.0], [1.0, 1.0]))
            )
        )
    assert plt.fignum_exists(existing.number)
    assert set(plt.get_fignums()) == previous


def test_contour_overlay_on_supplied_axes_keeps_the_existing_contours() -> None:
    """A second contour drawn on the first plot's axes adds its levels to that axes.

    The colorbar of the first plot is a separate axes and receives no contours.
    """

    def objective(points: FloatArray) -> FloatArray:
        """Return a scalar quadratic for each contour point."""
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
    """Contour display policies work on a caller-owned figure."""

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
        (plot_point_line_search_progress, gradient_trace_result, [[0.0, 1.28], [0.5, 0.5]]),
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
    """A supplied axes receives the recorded samples without a new figure.

    The expected rows are (step size, objective) trials or (design, objective) evaluations.
    """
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
    for row in expected:
        assert np.any(np.all(np.isclose(drawn, row, rtol=0.0, atol=1e-12), axis=1))


@pytest.mark.parametrize("plotter", [plot_results, plot_point_optimization_results])
def test_least_squares_default_dashboard_uses_finite_model_points(
    plotter: Callable[..., PlotResult],
) -> None:
    """Contours, surfaces and gradient arrows can render an unbounded least-squares result."""
    observed: list[np.ndarray] = []

    def residual(points: np.ndarray) -> np.ndarray:
        """Retain model inputs to verify finite plot evaluation coordinates."""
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
    assert np.all(np.isneginf(result.problem.bounds.lower))
    assert np.all(np.isposinf(result.problem.bounds.upper))
    for axis in plotted.axes:
        assert np.all(np.isfinite(axis.get_xlim()))
        assert np.all(np.isfinite(axis.get_ylim()))


def test_unbounded_normalization_uses_history_range_per_coordinate() -> None:
    """Unbounded coordinates use observed ranges; bounded coordinates retain bound scaling.

    Each coordinate uses its own finite bound interval or observed range.
    """
    result = _recorded_result(
        [[10.0, 0.0, 7.0, 5.0], [15.0, 1.0, 7.0, 5.0], [20.0, 2.0, 7.0, 5.0]],
        [-np.inf, 0.0, 7.0, 0.0],
        [np.inf, 4.0, 7.0, np.inf],
    )
    with np.errstate(invalid="raise", divide="raise"):
        plotted = plot_point_optimization_results(
            result,
            make_normalized_design_variable_plots=True,
            make_individual_design_variable_plots=True,
        )
        plotted.figure.canvas.draw()
    normalized_axis = plotted.axes[2]
    expected = ([0.0, 0.5, 1.0], [0.0, 0.25, 0.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    for line, values in zip(normalized_axis.lines, expected, strict=True):
        np.testing.assert_allclose(line.get_ydata(), values, atol=1e-12)
    for axis in plotted.axes:
        assert np.all(np.isfinite(axis.get_ylim()))


def test_history_only_dashboard_does_not_evaluate_unbounded_normalization() -> None:
    """History-only panels avoid invalid arithmetic when normalization is not requested."""
    result = _recorded_result([[0.0, 0.0], [2.0, -1.0]], [-np.inf, -np.inf], [np.inf, np.inf])
    with np.errstate(invalid="raise", divide="raise"):
        plotted = plot_point_optimization_results(
            result,
            show_contour=False,
            show_surface=False,
            show_constraints=False,
        )
        plotted.figure.canvas.draw()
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
    """The design-variable panel encloses the trajectory and keeps every finite bound face."""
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
    points: list[list[float]], lower: list[float], upper: list[float], evaluated: list[np.ndarray]
) -> OptimizationResult:
    """Return a recorded quadratic trace whose objective appends every evaluated row."""

    def objective(samples: np.ndarray) -> np.ndarray:
        """Record the plotted samples and return their squared norms."""
        evaluated.append(samples.copy())
        return np.sum(samples**2, axis=1)

    result = _recorded_result(points, lower, upper)
    return replace(result, problem=replace(result.problem, objective=objective))


@pytest.mark.parametrize(("use_bounds", "expected"), [(True, [-10.0, 10.0]), (False, [1.0, 2.0])])
def test_contour_grid_spans_finite_bounds_or_the_recorded_history(
    use_bounds: bool, expected: list[float]
) -> None:
    """Finite bounds give the contour interval [-10, 10]. The history option gives [1, 2]."""
    evaluated: list[np.ndarray] = []
    result = _recording_result([[1.0, 1.0], [2.0, 2.0]], [-10.0, -10.0], [10.0, 10.0], evaluated)
    plot_point_optimization_results(
        result, show_surface=False, contour_resolution=5, contour_use_design_space_limits=use_bounds
    )
    grid = np.vstack(evaluated)
    for coordinate in range(2):
        assert_allclose(
            [np.min(grid[:, coordinate]), np.max(grid[:, coordinate])], expected, atol=1e-12
        )


@pytest.mark.parametrize("use_bounds", [True, False])
def test_contour_grid_respects_one_sided_and_fixed_domains(use_bounds: bool) -> None:
    """Display padding never sends objective samples beyond a finite or fixed bound.

    The first coordinate lies on [0, inf). The second coordinate is fixed at 7.
    """
    evaluated: list[np.ndarray] = []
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
    """A result without optimization steps still receives a nondegenerate finite view.

    Constant-data padding provides nonzero display width for a history with no movement.
    """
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
    contours = [
        artist
        for axis in plotted.axes
        for artist in axis.collections
        if isinstance(artist, QuadContourSet)
    ]
    if plotter is plot_point_optimization_results:
        assert any(contour.colorbar is not None for contour in contours)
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


@pytest.mark.parametrize(
    "solver,power,expected",
    [
        (optimization_linear_programming, 1, [[0, 1.5, 3], [3, 4.5, 6], [6, 7.5, 9]]),
        (optimization_quadratic_programming, 2, [[0, 0.75, 3], [1.5, 2.25, 4.5], [6, 6.75, 9]]),
    ],
)
def test_program_callback_options_reach_generic_landscape_and_rendering(
    solver: Callable[..., OptimizationResult], power: int, expected: list[list[float]]
) -> None:
    """Recover a configured model, evaluate its literal grid, and render a hidden generic plot.

    Callback arguments become model coefficients, so the recovered problem keeps their effects.
    The grid rows hold y = 0, 0.5, and 1. The columns hold x = 0, 0.5, and 1.
    """

    def objective(points: np.ndarray, *, scale: float, degree: int) -> np.ndarray:
        """Return a scaled affine or quadratic value for each supplied design row."""
        return scale * (points[:, 0] ** degree + 2 * points[:, 1] ** degree)

    def constraints(
        points: np.ndarray, *, x_limit: float, y_target: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return configured affine inequality and equality residuals."""
        return points[:, 0] - x_limit, points[:, 1] - y_target

    caller, caller_axes = plt.subplots()
    caller_line = caller_axes.plot([0, 1], [2, 3])[0]
    result = solver(
        objective,
        [0.8, 0.7],
        [0, 0],
        [1, 1],
        constraints,
        objective_options={"scale": 3, "degree": power},
        constraint_options={"x_limit": 0.4, "y_target": 0.6},
    )
    x_grid, y_grid = np.meshgrid([0.0, 0.5, 1.0], [0.0, 0.5, 1.0])
    values = result.problem.objective(np.column_stack((x_grid.ravel(), y_grid.ravel())))
    assert_allclose(np.reshape(values, (3, 3)), expected, atol=1e-9)
    residuals = result.problem.constraints.evaluate(np.array([[0.0, 0.0], [1.0, 1.0]]))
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
    """Empty retained derivatives never plot as measured zero gradients.

    A missing derivative array cannot be interpreted as a measured stationary gradient.
    """
    result = steepest_descent(
        OptimizationProblem.from_bounds(lambda points: points[:, 0] ** 2, [[0.0]], [-2.0], [2.0]),
        options=LocalOptions(max_iterations=1, retain_derivatives=False),
    )
    with pytest.raises(ValueError, match="gradient evidence"):
        plot_gradients(result)


def _pareto_result() -> MultiobjectiveOptimizationResult:
    """Provide two literal tradeoffs and a larger visible population."""
    return MultiobjectiveOptimizationResult(
        problem=single_step_result().problem,
        pareto_designs=np.array([[0.75], [0.25]]),
        pareto_objectives=np.array([[0.75, 0.25], [0.25, 0.75]]),
        status=OptimizationStatus.STOPPED,
        success=False,
        message="controlled tradeoffs",
        n_iterations=0,
        counts=EvaluationCounts(),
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
