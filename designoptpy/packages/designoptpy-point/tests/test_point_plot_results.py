# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check result dashboards, contour views, and generic plots against recorded results.

Recorded histories give known iteration coordinates, objective values, and design paths.
Missing or infinite bounds use finite display limits from the recorded history.
Restricted callbacks detect contour or derivative samples outside the model domain.
A failed drawing operation closes its own figures and keeps existing figures open.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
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
    solve_linear_program,
    solve_quadratic_program,
    steepest_descent,
)
from designoptpy.point.least_squares import LeastSquaresProblem
from designoptpy.point.methods.gauss_newton import gauss_newton
from designoptpy.point.plotting import (
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    ReferenceGradientOptions,
    plot_bayesian,
    plot_constraint_boundaries_2d,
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
    """Return a simple bounded two-dimensional bowl.

    Parameters
    ----------
    initial : ArrayLike, optional
        Finite initial design rows with two coordinates inside [-2, 2] per coordinate.
        The default is [[-1.5, 1.5]].

    Returns
    -------
    OptimizationProblem
        Squared-distance problem on [-2, 2] in each coordinate, with the supplied
        initial rows, minimum at (0.25, -0.5), and no nonlinear constraints.

    Notes
    -----
    The objective is squared distance to (0.25, -0.5) on [-2, 2] in each coordinate.
    Drawing tests compare recorded values with this analytic formula.
    """

    center = np.array([0.25, -0.5])
    return OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - center) ** 2, axis=1),
        initial_design=initial,
        lower=np.array([-2.0, -2.0]),
        upper=np.array([2.0, 2.0]),
        name="quadratic_bowl",
    )


def _active_boundary_problem() -> OptimizationProblem:
    """Return a one-dimensional problem with optimum at the active boundary x=1.

    This function takes no arguments.

    Returns
    -------
    OptimizationProblem
        Controlled problem with the stated objective, coordinate domain, and
        optional constraints.

    Notes
    -----
    The domain is [0, 3], started at 0.25, with inequality x <= 1. The unconstrained
    minimum two projects to constrained optimum one with objective one.
    """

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
    """Build a scalar quadratic trace with controlled domains and histories.

    Parameters
    ----------
    points : list[list[float]]
        Nonempty finite trajectory rows of equal width; the first row is the start
        and later rows are retained iterations.
    lower : list[float]
        Coordinate lower bounds. Outward negative infinity denotes an absent lower
        face.
    upper : list[float]
        Coordinate upper bounds. Outward positive infinity denotes an absent upper
        face.

    Returns
    -------
    OptimizationResult
        Controlled solve result with its returned design, objective, termination
        status, and available evidence.

    Notes
    -----
    The objective is the sum of squared coordinates. Literal records separate
    rendering behavior from optimization, including degenerate or infinite display
    bounds.
    """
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
    """Require a plotted series without depending on artist or panel placement.

    Parameters
    ----------
    plot : PlotResult
        PlotResult whose public axes and artists contain the numerical evidence to
        inspect.
    x : ArrayLike
        Expected line abscissas, in the same order as the expected ordinates.
    y : ArrayLike
        Expected line ordinates; NaN denotes unavailable evidence and compares equal
        to NaN here.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Compare numerical evidence through public artist data. Artist grouping and panel
    placement do not define the expected values.
    """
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
    """Require the coordinate multiset independently of artist grouping and row order.

    Parameters
    ----------
    plot : PlotResult
        PlotResult whose public axes and artists contain the numerical evidence to
        inspect.
    expected : ArrayLike
        Expected scatter rows with two coordinates; repeated rows require repeated
        plotted occurrences.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Compare numerical evidence through public artist data. Artist grouping and panel
    placement do not define the expected values.
    """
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
    """Require objective and every design-coordinate history in a generic plot.

    Parameters
    ----------
    plot : PlotResult
        PlotResult whose public axes and artists contain the numerical evidence to
        inspect.
    result : OptimizationResult
        Recorded optimization result supplying the expected histories.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Compare numerical evidence through public artist data. Artist grouping and panel
    placement do not define the expected values.
    """
    iterations = [0, *(record.iteration for record in result.history)]
    _assert_line_data(plot, iterations, result.objective_history)
    for coordinate in result.point_history.T:
        _assert_line_data(plot, iterations, coordinate)


def test_generic_and_specialized_plots_return_figure_axes() -> None:
    """Local, population, and Bayesian results drive their visualizations.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Line and scatter coordinates must equal recorded optimization evidence. A
    posterior curve must evaluate the retained model across its own finite domain.

    Regression: Prevent specialized plots from losing histories, samples, or predictions.
    """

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
    """The base plot interface accepts Python specialized result subclasses unchanged.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Specialized native results inherit the common history contract. Generic drawing
    must use their actual objective and design histories without a conversion solve.

    Regression: Prevent native result subclasses from losing histories in generic dashboards.
    """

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
def test_sparse_dashboard_uses_recorded_iteration_coordinates(
    plotter: Callable[..., PlotResult],
) -> None:
    """History panels use retained iteration coordinates [0,1,3,6].

    Parameters
    ----------
    plotter : Callable[..., PlotResult]
        Plot function selected by pytest; it must preserve the supplied result's
        recorded data. Cases: ``plot_results``, ``plot_point_optimization_results``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Retaining iterations one, three, and six leaves gaps in optimization time.
    Plotting [0, 1, 2, 3] would falsely compress that work.

    Regression: Prevent sparse history from using consecutive instead of recorded iterations.
    """
    plotted = plotter(sparse_gradient_result())
    np.testing.assert_allclose(plotted.axes[0].lines[0].get_xdata(), [0, 1, 3, 6], atol=1e-12)


def test_result_dashboard_controls_surface_constraints_layout_and_renderer() -> None:
    """Independent surface/constraint switches and stairs rendering remain available.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Independent switches select surfaces and residual contours. Projected mesh and
    scatter coordinates must represent the analytic sum-of-squares heights,
    regardless of artist depth ordering.

    Regression: Prevent ignored dashboard controls, constraint styles, or surface geometry.
    """

    result = gradient_trace_result()
    called = 0

    def constraints(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Count constraint queries and return x0 - 0.25 and x1 + 0.25.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Inequality and equality columns x0 - 0.25 and x1 + 0.25, each shape (n_rows,
            1). Their zero contours are perpendicular lines.

        Notes
        -----
        The literal output is ``(points[:, [0]] - 0.25, points[:, [1]] + 0.25)``.
        """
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
        """Retain supplied surface nodes and return their analytic heights.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``np.sum(points ** 2, axis=1)``, with one output row per
            input design.

        Notes
        -----
        The surface height is the sum of squared coordinates. Copies of grid nodes let
        the test compare independently projected mesh vertices.
        """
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
    """The history renderer and the subplot layout accept only their documented values.

    Parameters
    ----------
    keyword : str
        Invalid options field whose name must appear in the validation error. Cases:
        ``'line_type'``, ``'subplot_structure'``.
    value : str
        Deliberately invalid control from the parameter table, rather than a
        supported numerical input. Cases: ``'invalid'``, ``'diagonal'``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Renderer and subplot-layout strings select defined drawing behaviors. Unknown
    strings must fail rather than silently select an unrelated display.

    Regression: Prevent unknown history renderers or subplot layouts from being accepted.
    """
    with pytest.raises(ValueError, match=keyword):
        plot_point_optimization_results(
            gradient_trace_result(), show_contour=False, show_surface=False, **{keyword: value}
        )


def test_default_dashboard_respects_fixed_design_coordinates() -> None:
    """Both contour sampling and derivative arrows stay inside the model domain.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The model domain is {0} x [0, 1]. Plotting must preserve its fixed coordinate
    during both grid sampling and derivative-arrow construction.

    Regression: Prevent contour or derivative plotting from perturbing a fixed design coordinate.
    """

    def objective(points: FloatArray) -> FloatArray:
        """Reject perturbations of the fixed coordinate.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``points[:, 1] ** 2``, with one output row per input design.

        Notes
        -----
        The model domain is {0} x [0, 1]. Grid and derivative sampling must respect the
        fixed first coordinate.
        """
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
    """A model error during contour construction cannot leak pyplot figures.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Figure ownership is distinct from current pyplot state. An exception must close
    figures allocated by the failed plot and preserve the caller's existing figure.

    Regression: Prevent drawing failures from leaking owned figures or closing caller figures.
    """
    existing = plt.figure()
    previous = set(plt.get_fignums())

    def objective(points: FloatArray) -> NoReturn:
        """Raise a controlled model failure after the plot allocates its figure.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        None
            This callback never returns.

        Raises
        ------
        ValueError
            Controlled model failure after figure allocation, used to check drawing
            cleanup.

        Notes
        -----
        The plotting routine is expected to call this model during contour construction.
        The deliberate error checks figure cleanup after the routine allocates its own
        figure.
        """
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
    """The dashboard and standalone contour keys name quantile levels only when they were used.

    Parameters
    ----------
    objective : Callable[[FloatArray], FloatArray]
        Scalar objective of the 5-by-5 grid on ``[-1, 1]**2``. Cases: the constant 3 and the
        sum of squares.
    expected : str
        Expected label of the colorbar: ``"objective"`` for the constant and
        ``"objective, levels at quantiles"`` for the quadratic.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A constant field has no quantile levels, so the quantile rule keeps the count and
    Matplotlib chooses the levels. The quadratic gives the levels
    ``[0.25, 0.341, 0.5, 0.864, 1.0, 1.25]``. The key is the y label of the inset colorbar
    axes of each contour axes.

    Regression: a key that claims quantile levels that Matplotlib did not use, in either
    function.
    """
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
    for contour_axis in (dashboard.axes[2], standalone.axes[0]):
        (colorbar_axis,) = contour_axis.child_axes
        assert colorbar_axis.get_ylabel() == expected


def test_contour_overlay_on_supplied_axes_keeps_the_existing_contours() -> None:
    """A second contour drawn on the first plot's axes adds its levels to that axes.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The colorbar of the first plot is a separate axes and receives no contours.

    Regression: Prevent overlays from clearing contours or drawing into colorbar axes.
    """

    def objective(points: FloatArray) -> FloatArray:
        """Return a scalar quadratic for each contour point.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``np.sum(points * points, axis=1)``, with one output row per
            input design.

        Notes
        -----
        The quadratic is defined on the unit square. Its unchanged contour levels
        distinguish additive overlays from clearing caller axes.
        """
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
    """Contour display policies work on a caller-owned figure.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A supplied axes belongs to its caller. Disabling the colorbar must leave that
    axes as the figure's only axes, with the requested finite limits and grid
    visibility.

    Regression: Prevent ignored caller axes, display limits, or grid/colorbar controls.
    """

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

    Parameters
    ----------
    plotter : Callable[..., PlotResult]
        Plot function selected by pytest; it must preserve the supplied result's
        recorded data. Cases: ``plot_line_search``,
        ``plot_point_line_search_progress``, ``plot_bayesian``.
    result_factory : Callable[[], OptimizationResult]
        Zero-argument fixture constructor for the recorded line-search or Bayesian
        samples. Cases: ``gradient_trace_result``, ``bayesian_stage_result``.
    expected : list[list[float]]
        Expected output for the selected case, computed from the literal fixture or
        analytic contract. Cases: ``[[0.0, 1.28], [0.5, 0.5]]``, ``[[-0.5, 0.5625],
        [0.0, 0.0625], [0.5, 0.0625], [0.25, 0.0], [0.125, 0.015625]]``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The expected rows are (step size, objective) trials or (design, objective)
    evaluations.

    Regression: Prevent single-view plots from replacing caller artists or adding figures.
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
    """Contours, surfaces and gradient arrows can render an unbounded least-squares
    result.

    Parameters
    ----------
    plotter : Callable[..., PlotResult]
        Plot function selected by pytest; it must preserve the supplied result's
        recorded data. Cases: ``plot_results``, ``plot_point_optimization_results``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Infinite optimization bounds are valid, but renderer coordinates must be finite.
    The observed solution path supplies finite contour, surface, and arrow extents.

    Regression: Prevent infinite least-squares bounds from producing nonfinite plot coordinates.
    """
    observed: list[FloatArray] = []

    def residual(points: FloatArray) -> FloatArray:
        """Retain model inputs to verify finite plot evaluation coordinates.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Residual matrix points - [2, -1], shape (n_rows, 2); also record a copy of
            every queried batch.

        Notes
        -----
        The literal output is ``points - [2.0, -1.0]``.
        """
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
    """Unbounded coordinates use observed ranges; bounded coordinates retain bound
    scaling.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Each coordinate uses its own finite bound interval or observed range.

    Regression: Prevent unbounded or fixed coordinates from producing invalid normalized histories.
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
    """History-only panels avoid invalid arithmetic when normalization is not
    requested.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    History-only panels need recorded coordinates, not normalization. Computing
    infinity minus infinity for an unused normalization would create avoidable
    invalid arithmetic.

    Regression: Prevent disabled normalization from doing invalid arithmetic on unbounded intervals.
    """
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
    """The design-variable panel encloses the trajectory and keeps every finite bound
    face.

    Parameters
    ----------
    lower : float
        Coordinate lower bounds. Outward negative infinity denotes an absent lower
        face. Cases: ``0.0``, ``-np.inf``.
    upper : float
        Coordinate upper bounds. Outward positive infinity denotes an absent upper
        face. Cases: ``np.inf``, ``0.0``.
    points : list[list[float]]
        Finite recorded design rows inside the selected one-sided or unrestricted
        interval. Cases: ``[[2.0], [3.0]]``, ``[[-3.0], [-1.0]]``, ``[[0.0]]``,
        ``[[7.0]]``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Observed finite history supplies each missing display endpoint. Finite bound
    faces remain exact, while a stationary history still needs nonzero visible
    width.

    Regression: Prevent missing display bounds from clipping history or collapsing axes.
    """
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
    """Return a recorded quadratic trace whose objective appends every evaluated row.

    Parameters
    ----------
    points : list[list[float]]
        Nonempty finite trajectory rows of equal width; stored values are sums of
        squared coordinates.
    lower : list[float]
        Coordinate lower bounds. Outward negative infinity denotes an absent lower
        face.
    upper : list[float]
        Coordinate upper bounds. Outward positive infinity denotes an absent upper
        face.
    evaluated : list[FloatArray]
        Mutable local list receiving copies of every plotted objective batch.

    Returns
    -------
    OptimizationResult
        Controlled solve result with its returned design, objective, termination
        status, and available evidence.

    Notes
    -----
    The retained values come from the analytic quadratic. Replacing only its
    callback exposes grid requests while keeping the result history fixed.
    """

    def objective(samples: FloatArray) -> FloatArray:
        """Record the plotted samples and return their squared norms.

        Parameters
        ----------
        samples : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``np.sum(samples ** 2, axis=1)``, with one output row per
            input design.

        Notes
        -----
        Squared norms give analytic contour heights. Recording copies avoids changes
        caused by later reuse of a grid buffer.
        """
        evaluated.append(samples.copy())
        return np.sum(samples**2, axis=1)

    result = _recorded_result(points, lower, upper)
    return replace(result, problem=replace(result.problem, objective=objective))


@pytest.mark.parametrize(("use_bounds", "expected"), [(True, [-10.0, 10.0]), (False, [1.0, 2.0])])
def test_contour_grid_spans_finite_bounds_or_the_recorded_history(
    use_bounds: bool, expected: list[float]
) -> None:
    """Finite bounds give the contour interval [-10, 10].

    Parameters
    ----------
    use_bounds : bool
        True samples the finite design bounds; False uses the recorded-history
        extent within the domain. Cases: ``True``, ``False``.
    expected : list[float]
        Expected output for the selected case, computed from the literal fixture or
        analytic contract. Cases: ``[-10.0, 10.0]``, ``[1.0, 2.0]``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The history option gives [1, 2].

    The controlled quadratic records every grid callback. Minima and maxima of those
    rows distinguish the full [-10, 10] box from history extent [1, 2].

    Regression: Prevent contour selection from ignoring bounds or requested history extent.
    """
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
    """A merit background and its constraint boundaries call the constraint once per grid row.

    Regression: Prevent the boundaries from evaluating the constraint callback a second time
    on the grid that the merit already evaluated.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The result records ``evaluation_options``, so the background is the merit, and the merit
    evaluates the constraint on each of the 5 x 5 grid rows. The boundaries take the values of
    that batch, so the callback sees 25 rows. A zero arrow scale requests no gradient rows.
    The inequality ``x + y - 1`` changes sign on the grid of [-2, 2] x [-2, 2], so a boundary
    is drawn.
    """
    rows: list[int] = []

    def inequality(samples: FloatArray) -> FloatArray:
        """Record the batch size and return the residual ``x + y - 1``.

        Parameters
        ----------
        samples : FloatArray
            Design rows, shape (n_rows, 2).

        Returns
        -------
        FloatArray
            One residual per row, shape (n_rows,).
        """
        rows.append(samples.shape[0])
        return samples[:, 0] + samples[:, 1] - 1.0

    recorded = _recorded_result([[1.0, 1.0], [0.5, 0.5]], [-2.0, -2.0], [2.0, 2.0])
    result = replace(
        recorded,
        problem=replace(recorded.problem, constraints=NonlinearConstraints(inequality=inequality)),
        evaluation_options=EvaluationOptions(),
    )
    plot = plot_point_optimization_results(
        result, show_surface=False, contour_resolution=5, gradient_arrow_scale=0.0
    )
    assert sum(rows) == 25
    assert any(
        item.get_label() == "inequality boundary 1"
        for axis in plot.axes
        for item in axis.collections
        if isinstance(item, QuadContourSet)
    )


@pytest.mark.parametrize("use_bounds", [True, False])
def test_contour_grid_respects_one_sided_and_fixed_domains(use_bounds: bool) -> None:
    """Display padding never sends objective samples beyond a finite or fixed bound.

    Parameters
    ----------
    use_bounds : bool
        True samples the finite design bounds; False uses the recorded-history
        extent within the domain. Cases: ``True``, ``False``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The first coordinate lies on [0, inf). The second coordinate is fixed at 7.

    Regression: Prevent display padding from evaluating beyond a finite or fixed domain face.
    """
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
    """A result without optimization steps still receives a nondegenerate finite view.

    Parameters
    ----------
    plotter : Callable[..., PlotResult]
        Plot function selected by pytest; it must preserve the supplied result's
        recorded data. Cases: ``plot_results``, ``plot_point_optimization_results``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Constant-data padding provides nonzero display width for a history with no
    movement.

    Regression: Prevent stationary unbounded histories from losing valid contour geometry.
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
    """Recover a configured model, evaluate its literal grid, and render a hidden
    generic plot.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``optimization_linear_programming``,
        ``optimization_quadratic_programming``.
    power : int
        Polynomial degree, one for the linear program or two for the quadratic
        program. Cases: ``1``, ``2``.
    expected : list[list[float]]
        Expected output for the selected case, computed from the literal fixture or
        analytic contract. Cases: ``[[0, 1.5, 3], [3, 4.5, 6], [6, 7.5, 9]]``,
        ``[[0, 0.75, 3], [1.5, 2.25, 4.5], [6, 6.75, 9]]``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Callback arguments become model coefficients, so the recovered problem keeps
    their effects. The grid rows hold y = 0, 0.5, and 1. The columns hold x = 0,
    0.5, and 1.

    The configured degree-one and degree-two formulas produce independent literal
    grid values. Drawing must keep the caller's figure and respect the hidden-figure
    option.

    Regression: Prevent lost program callback options or ignored hidden-rendering controls.
    """

    def objective(points: FloatArray, *, scale: float, degree: int) -> FloatArray:
        """Return a scaled affine or quadratic value for each supplied design row.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.
        scale : float
            Finite objective multiplier, three in the recovered-program grid test.
        degree : int
            Polynomial degree, one for affine recovery or two for quadratic recovery.

        Returns
        -------
        FloatArray
            Callback values ``scale * (points[:, 0] ** degree + 2 * points[:, 1] **
            degree)``, with one output row per input design.

        Notes
        -----
        On the unit square, degree one gives an affine objective and degree two a
        quadratic objective. Recovery must preserve the supplied scale three.
        """
        return scale * (points[:, 0] ** degree + 2 * points[:, 1] ** degree)

    def constraints(
        points: FloatArray, *, x_limit: float, y_target: float
    ) -> tuple[FloatArray, FloatArray]:
        """Return configured affine inequality and equality residuals.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.
        x_limit : float
            First-coordinate inequality limit, 0.4 in the configured callback test.
        y_target : float
            Second-coordinate equality target, 0.6 in the configured callback test.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Inequality x0 - x_limit and equality x1 - y_target, each a vector of shape
            (n_rows,).

        Notes
        -----
        The literal output is ``(points[:, 0] - x_limit, points[:, 1] - y_target)``.
        """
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
    """Empty retained derivatives never plot as measured zero gradients.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A missing derivative array cannot be interpreted as a measured stationary
    gradient.

    Regression: Prevent omitted derivative evidence from being plotted as measured zero gradients.
    """
    result = steepest_descent(
        OptimizationProblem.from_bounds(lambda points: points[:, 0] ** 2, [[0.0]], [-2.0], [2.0]),
        options=LocalOptions(max_iterations=1, retain_derivatives=False),
    )
    with pytest.raises(ValueError, match="gradient evidence"):
        plot_gradients(result)


def _pareto_result() -> MultiobjectiveOptimizationResult:
    """Provide two literal tradeoffs and a larger visible population.

    This function takes no arguments.

    Returns
    -------
    MultiobjectiveOptimizationResult
        Two literal tradeoffs and a separate three-member final population for
        drawing tests.

    Notes
    -----
    The archive contains (0.75, 0.25) and (0.25, 0.75). A distinct final population
    detects accidental replacement of the archive when population drawing is
    disabled.
    """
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
    """Without the population, the first line is the archive front sorted by objective
    one.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The Pareto archive and final population are distinct retained evidence. Sorting
    the archive by its first objective gives (0.25, 0.75) before (0.75, 0.25).

    Regression: Prevent population hiding from removing or misordering the Pareto front.
    """
    plotted = plot_point_multiobjective_optimization_results(
        _pareto_result(), show_population=False
    )
    np.testing.assert_allclose(plotted.axes[0].lines[0].get_xdata(), [0.25, 0.75], atol=1e-12)
    np.testing.assert_allclose(plotted.axes[0].lines[0].get_ydata(), [0.75, 0.25], atol=1e-12)


def test_pareto_design_axis_limits_need_finite_displayed_bounds() -> None:
    """Reject an infinite bound of a displayed design coordinate before any figure exists.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The archive of the Pareto fixture gets two design columns and the bounds ``[0, inf]`` and
    ``[0, 1]``. The design panel shows both columns, so the infinite upper bound of the first
    cannot be an axis limit. With three columns and the bounds ``[0, 1]``, ``[0, 1]``, and
    ``[0, inf]``, the infinite bound belongs to an undisplayed coordinate, so the panel draws
    with the limits ``(0, 1)`` on both axes. The plot makes no objective call.

    Regression: a late library error for an infinite displayed bound, or a rejected
    undisplayed infinite bound.
    """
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
    with pytest.raises(ValueError, match="finite bounds of the displayed design coordinates"):
        plot_point_multiobjective_optimization_results(
            two_columns, use_design_space_as_axis_limits=True
        )
    assert set(plt.get_fignums()) == figures
    fitted = plot_point_multiobjective_optimization_results(
        two_columns, use_design_space_as_axis_limits=False
    )
    assert len(fitted.axes) == 2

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


def test_public_constraint_boundaries_return_labeled_geometry_in_given_axes() -> None:
    """Return the two inequality lines and one equality diagonal without replacing axes content.

    The test takes no inputs and returns None. It protects the public helper's geometry, labels,
    styles, returned handles, and caller-owned axes. A nonsquare grid detects incorrect row
    ordering.
    """
    _, axis = plt.subplots()
    existing_line = axis.plot([-2.0, 2.0], [1.5, 1.5])[0]
    _, other_axis = plt.subplots()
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
    """Return empty handle tuples for absent constraints, including an equality-only plot.

    The test takes no inputs and returns None. It protects the empty-input convention and
    prevents requiring an inequality merely to draw an equality boundary.
    """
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
    """Reject residual rows that cannot be assigned to the supplied coordinate grid.

    The test takes no inputs and returns None. It prevents a malformed constraint array from
    drawing a boundary at unrelated coordinates or partially changing the caller's axes.
    """
    _, axis = plt.subplots()
    x_grid, y_grid = np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 1.0])
    with pytest.raises(ValueError):
        plot_constraint_boundaries_2d(axis, x_grid, y_grid, np.ones((5, 1)))
    assert not axis.collections


def test_legend_style_keeps_explicit_custom_symbol_labels() -> None:
    """Keep legend colors aligned with line styles and respect explicit custom symbols.

    The test takes no inputs and returns None. It prevents preserving contour legend symbols
    from replacing the labels of explicit caller-supplied symbols or retaining obsolete line colors.
    """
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
    """Return the two-variable gradient trace with an objective that counts its rows.

    This function takes no arguments.

    Returns
    -------
    tuple[OptimizationResult, list[int]]
        The result of ``gradient_trace_result(2)`` whose problem objective appends the row
        count of each call to the returned list, and that list.

    Notes
    -----
    The first record keeps the gradient ``[1.6, 1.6]`` at ``[0.8, 0.8]``. The result records
    no ``evaluation_options``, so every dashboard background and reference gradient calls the
    problem objective.
    """
    rows: list[int] = []
    result = gradient_trace_result(2)

    def counted(points: FloatArray) -> FloatArray:
        """Record the row count, then evaluate the sum of squares.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, 2).

        Returns
        -------
        FloatArray
            The sum of squares of each row, shape (n_rows,).
        """
        rows.append(points.shape[0])
        return np.sum(points**2, axis=1)

    return replace(result, problem=replace(result.problem, objective=counted)), rows


def _gradient_arrows(plot: PlotResult) -> list[Quiver]:
    """Return the schematic gradient arrows of a dashboard.

    Parameters
    ----------
    plot : PlotResult
        Dashboard figure and axes.

    Returns
    -------
    list[Quiver]
        Every quiver with the identifier ``"summary-gradient-arrow"``.
    """
    return [
        artist
        for axis in plot.axes
        for artist in axis.collections
        if isinstance(artist, Quiver) and artist.get_gid() == "summary-gradient-arrow"
    ]


def _legend_texts(plot: PlotResult) -> list[str]:
    """Return every legend entry text of a figure.

    Parameters
    ----------
    plot : PlotResult
        Figure and axes.

    Returns
    -------
    list[str]
        Entry texts of the legends of all axes, in axes order.
    """
    texts: list[str] = []
    for axis in plot.axes:
        legend = axis.get_legend()
        if legend is not None:
            texts.extend(text.get_text() for text in legend.get_texts())
    return texts


def test_retained_gradient_policy_draws_the_first_saved_gradient_without_callbacks() -> None:
    """The retained arrow starts at the saved origin and calls no objective beyond the grid.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The first record keeps ``[1.6, 1.6]`` at ``[0.8, 0.8]`` in the grid box ``[-1, 1]**2``.
    The unshortened displacement is ``0.25 * 2 * g / ||g|| = [0.3536, 0.3536]``; the head
    would leave the box at 1, so the arrow shortens to ``[0.2, 0.2]``. A 5-by-5 grid costs 25
    objective rows. The retained and empty policies add none; the reference policy adds its
    finite-difference probes.

    Regression: a derivative query or a moved origin under the retained policy.
    """
    result, rows = _counted_gradient_trace()
    plotted = plot_point_optimization_results(
        result, gradient_policy="retained", contour_resolution=5, show_surface=False
    )
    (arrow,) = _gradient_arrows(plotted)
    assert_allclose(np.ravel([arrow.X, arrow.Y]), [0.8, 0.8], atol=1e-12)
    assert_allclose(np.ravel([arrow.U, arrow.V]), [0.2, 0.2], atol=1e-12)
    assert "retained gradient, iteration 1 (ascent, schematic)" in _legend_texts(plotted)
    assert sum(rows) == 25

    rows.clear()
    hidden = plot_point_optimization_results(
        result, gradient_policy="none", contour_resolution=5, show_surface=False
    )
    assert not _gradient_arrows(hidden)
    assert sum(rows) == 25

    rows.clear()
    plot_point_optimization_results(result, contour_resolution=5, show_surface=False)
    assert sum(rows) > 25


def test_retained_policy_draws_a_tiny_nonzero_gradient() -> None:
    """A saved gradient with entries of 1e-170 is drawn along its direction.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The first record of the trace keeps ``[1e-170, 1e-170]`` at ``[0.8, 0.8]``. The squared
    norm of these entries underflows to zero, but the gradient is nonzero. Its direction is
    that of ``[1.6, 1.6]``, so the arrow is the one of
    :func:`test_retained_gradient_policy_draws_the_first_saved_gradient_without_callbacks`:
    origin ``[0.8, 0.8]`` and displacement ``[0.2, 0.2]``, with its legend entry.

    Regression: the underflowed norm reads the gradient as zero, so the record is skipped
    or the arrow has no length.
    """
    result = gradient_trace_result(2)
    first, *rest = result.history
    assert isinstance(first, GradientIteration)
    tiny = replace(result, history=(replace(first, gradient=np.array([1e-170, 1e-170])), *rest))
    plotted = plot_point_optimization_results(
        tiny, gradient_policy="retained", contour_resolution=5, show_surface=False
    )
    (arrow,) = _gradient_arrows(plotted)
    assert_allclose(np.ravel([arrow.X, arrow.Y]), [0.8, 0.8], atol=1e-12)
    assert_allclose(np.ravel([arrow.U, arrow.V]), [0.2, 0.2], atol=1e-12)
    assert "retained gradient, iteration 1 (ascent, schematic)" in _legend_texts(plotted)


def test_retained_policy_skips_unusable_gradients() -> None:
    """An empty saved gradient draws no retained arrow and no legend entry.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    With ``retain_derivatives=False``, steepest descent stores a gradient of shape ``(0,)``.
    That array is unavailable evidence, not a zero gradient, so no record qualifies.

    Regression: an empty gradient drawn as zero.
    """
    result = steepest_descent(
        quadratic_problem(2), options=LocalOptions(max_iterations=1, retain_derivatives=False)
    )
    plotted = plot_point_optimization_results(
        result, gradient_policy="retained", contour_resolution=5, show_surface=False
    )
    assert not _gradient_arrows(plotted)
    assert not any("gradient" in text for text in _legend_texts(plotted))


def test_gradient_options_require_the_reference_policy() -> None:
    """Reject derivative controls without the reference policy and an unknown policy name.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Only the reference policy computes a derivative, so controls for another policy would have
    no effect. Policy names follow the choice-name rule, so the near miss ``"retain"`` is
    unknown.

    Regression: accepted inputs without effect, or an unknown policy that silently draws.
    """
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
    """Pairwise panels project the recorded designs on the chosen pairs and color them by value.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The three-variable trace records ``(0.8, 0.8, 0.8)``, ``(0.5, 0.5, 0.5)``, and
    ``(0.2, 0.2, 0.2)``. The pair ``(0, 2)`` projects them on columns 0 and 2, and the marker
    colors are the recorded objective values. Without a selection the panels follow the
    unordered pairs in combination order.

    Regression: wrong projection columns or colors.
    """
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

    every_pair = plot_point_optimization_results(result, pairwise_projections=True)
    assert [
        axis.get_gid() for axis in every_pair.axes if str(axis.get_gid()).startswith("pairwise-")
    ] == ["pairwise-0-1", "pairwise-0-2", "pairwise-1-2"]


def test_history_tick_cap_keeps_both_end_coordinates() -> None:
    """A tick cap labels retained iterations only and always keeps the first and the last.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The retained iterations are ``[0, 1, 3, 6]``. Three ticks take the positions 0, 1.5, and 3
    of the sorted list; 1.5 rounds up to 2, so the ticks are ``[0, 3, 6]``. A cap of ten keeps
    all four coordinates. The case is also in ``G133-history-ticks.json``.

    Regression: invented iteration labels or a lost endpoint.
    """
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
        {"selected_pairs": [(0, 1)]},
        {"pairwise_projections": True, "selected_pairs": [(0, 0)]},
        {"maximum_history_ticks": 1},
    ],
)
def test_pairwise_and_tick_options_reject_invalid_values(keywords: dict[str, object]) -> None:
    """Reject pairs without the switch, a repeated index in a pair, and a tick cap below two.

    Parameters
    ----------
    keywords : dict[str, object]
        Invalid dashboard keywords. Cases: ``selected_pairs`` without
        ``pairwise_projections``; the pair ``(0, 0)``; ``maximum_history_ticks=1``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A selection without the switch would have no effect, a pair of one coordinate is no
    projection, and one tick cannot keep both ends of a history.

    Regression: accepted inputs that draw nothing or a misleading axis.
    """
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
    """Draw one figure of value, difference, and normalized panels for each variable.

    Parameters
    ----------
    tmp_path : Path
        Temporary folder of pytest; the rejected save path lies inside it.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Each coordinate of the trace moves 0.8, 0.5, 0.2, so its final minus current values are
    ``[-0.6, -0.3, 0]``. A file path cannot hold two figures, so it raises before drawing.

    Regression: a merged figure or a lost per-variable panel.
    """
    result = gradient_trace_result(2)
    summaries = plot_point_design_variable_summaries(result)
    assert len(summaries) == 2
    assert len({id(summary.figure) for summary in summaries}) == 2
    for variable, summary in enumerate(summaries):
        assert len(summary.axes) == 3
        history = result.point_history[:, variable]
        assert_allclose(summary.axes[1].lines[0].get_ydata(), history[-1] - history, atol=1e-12)
    figures = set(plt.get_fignums())
    with pytest.raises(ValueError, match="save_path must name a folder"):
        plot_point_design_variable_summaries(
            result, plot_options=PlotOptions(save_path=tmp_path / "summary.png")
        )
    assert set(plt.get_fignums()) == figures
