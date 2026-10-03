"""Check finite display limits and normalization for unbounded optimization results.

Recorded coordinate ranges replace missing plotting limits without changing problem bounds.
Constant histories require a positive display span.
Restricted callbacks ensure padded displays do not produce samples outside finite or fixed bounds.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable, Iterator

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.contour import QuadContourSet
from point_plot_assertions import contour_vertices

from designopt.point.least_squares import LeastSquaresProblem
from designopt.point.methods.gauss_newton import gauss_newton
from designopt.point.plotting import (
    PlotResult,
    ProgressStyleOptions,
    plot_point_optimization_results,
    plot_results,
)
from designopt.point.plotting.base import _design_limits, _objective_grid
from designopt.point.problem import OptimizationProblem
from designopt.point.results import (
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
)


@pytest.fixture
def owned_figures() -> Iterator[None]:
    """Close only figures allocated during the test, including failed draws.

    This pytest fixture supplies test setup and cleanup.
    Its cleanup closes new figures even when a test fails, while preserving figures that existed
    before it. This cleanup after a test is fixture teardown.
    """
    previous = set(plt.get_fignums())
    try:
        yield
    finally:
        for number in set(plt.get_fignums()) - previous:
            plt.close(number)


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


@pytest.mark.usefixtures("owned_figures")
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


@pytest.mark.usefixtures("owned_figures")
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


@pytest.mark.usefixtures("owned_figures")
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
    """Extent fallback encloses the trajectory and retains every provided finite face."""
    result = _recorded_result(points, [lower], [upper])
    display_lower, display_upper = _design_limits(result, 0)
    assert np.isfinite(display_lower) and np.isfinite(display_upper)
    assert display_lower < display_upper
    assert display_lower <= min(point[0] for point in points)
    assert display_upper >= max(point[0] for point in points)
    if np.isfinite(lower):
        assert display_lower == pytest.approx(lower)
    if np.isfinite(upper):
        assert display_upper == pytest.approx(upper)


def test_finite_bound_and_history_extent_choices_remain_distinct() -> None:
    """Finite bounds retain their original plotting interval when requested."""
    result = _recorded_result([[1.0], [2.0]], [-10.0], [10.0])
    np.testing.assert_allclose(_design_limits(result, 0), [-10.0, 10.0], atol=1e-12)
    np.testing.assert_allclose(
        _design_limits(result, 0, use_design_space_limits=False), [1.0, 2.0], atol=1e-12
    )


@pytest.mark.parametrize("use_bounds", [True, False])
def test_contour_grid_respects_one_sided_and_fixed_domains(use_bounds: bool) -> None:
    """Display padding never sends objective evaluations beyond actual finite bounds.

    Grid sampling clips display coordinates to actual bounds, including fixed coordinates.
    """
    result = _recorded_result([[0.0, 7.0]], [0.0, 7.0], [np.inf, 7.0])
    x_grid, y_grid, values = _objective_grid(
        result,
        0,
        1,
        resolution=5,
        use_design_space_limits=use_bounds,
    )
    assert np.all(np.isfinite(x_grid))
    assert np.min(x_grid) >= 0.0
    assert np.max(x_grid) > 0.0
    np.testing.assert_allclose(y_grid, 7.0, atol=1e-12)
    np.testing.assert_allclose(values, x_grid**2 + 49.0, atol=1e-12)


@pytest.mark.usefixtures("owned_figures")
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
