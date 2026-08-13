"""Generic and algorithm-specific Matplotlib visualization of optimization traces.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure

from transparent_optimization.bayesian import GaussianProcess
from transparent_optimization.results import (
    BayesianOptimizationResult,
    GradientIteration,
    OptimizationResult,
    PopulationIteration,
    PopulationOptimizationResult,
)


@dataclass(frozen=True, slots=True)
class PlotResult:
    """A created Matplotlib figure and its axes."""

    figure: Figure
    axes: tuple[Axes, ...]


def plot_results(
    result: OptimizationResult,
    *,
    variable_names: tuple[str, ...] | None = None,
    show_contour: bool = True,
) -> PlotResult:
    """Plot design-variable and objective histories for any optimizer result."""

    dimension = result.problem.bounds.dimension
    names = variable_names or tuple(f"x_{index + 1}" for index in range(dimension))
    if len(names) != dimension:
        raise ValueError("variable_names must match the problem dimension.")
    panel_count = 3 if dimension == 2 and show_contour else 2
    figure, axes_array = plt.subplots(1, panel_count, figsize=(5.0 * panel_count, 4.0))
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    history = result.point_history
    iterations = np.arange(history.shape[0])
    for index in range(dimension):
        axes[0].plot(iterations, history[:, index], marker="o", label=names[index])
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Design variable")
    axes[0].grid(True)
    axes[0].legend()
    axes[1].plot(iterations, result.objective_history, marker="o")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Objective")
    axes[1].grid(True)
    if panel_count == 3:
        _plot_contour_and_path(result, axes[2], names)
    figure.tight_layout()
    return PlotResult(figure=figure, axes=axes)


def plot_population(result: PopulationOptimizationResult) -> PlotResult:
    """Plot initial and final population projections plus best-value convergence."""

    dimension = result.problem.bounds.dimension
    figure, axes_array = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes = tuple(np.asarray(axes_array).reshape(-1))
    if dimension == 1:
        axes[0].scatter(
            result.initial_population[:, 0],
            np.zeros(result.initial_population.shape[0]),
            label="initial",
        )
        axes[0].scatter(
            result.final_population[:, 0], np.ones(result.final_population.shape[0]), label="final"
        )
    else:
        axes[0].scatter(
            result.initial_population[:, 0], result.initial_population[:, 1], label="initial"
        )
        axes[0].scatter(result.final_population[:, 0], result.final_population[:, 1], label="final")
    axes[0].legend()
    axes[0].grid(True)
    axes[1].plot(result.objective_history, marker="o")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Best objective")
    axes[1].grid(True)
    figure.tight_layout()
    return PlotResult(figure=figure, axes=axes)


def animate_population(
    result: PopulationOptimizationResult, *, interval: int = 200
) -> FuncAnimation:
    """Create a pairwise population animation from recorded population iterations."""

    if result.problem.bounds.dimension < 2:
        raise ValueError("population animation requires at least two dimensions.")
    frames = [item for item in result.history if isinstance(item, PopulationIteration)]
    figure, axis = plt.subplots()
    scatter = axis.scatter([], [])
    axis.set_xlim(*_finite_limits(result.problem.bounds.lower[0], result.problem.bounds.upper[0]))
    axis.set_ylim(*_finite_limits(result.problem.bounds.lower[1], result.problem.bounds.upper[1]))
    axis.grid(True)

    def update(frame: int) -> tuple[PathCollection]:
        population = frames[frame].population
        scatter.set_offsets(population[:, :2])
        axis.set_title(f"Iteration {frames[frame].iteration}")
        return (scatter,)

    return FuncAnimation(figure, update, frames=len(frames), interval=interval, blit=False)


def plot_gradients(result: OptimizationResult) -> PlotResult:
    """Plot gradient norms and accepted step sizes for a local result."""

    gradient_steps = [item for item in result.history if isinstance(item, GradientIteration)]
    figure, axes_array = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes = tuple(np.asarray(axes_array).reshape(-1))
    axes[0].plot(
        [item.iteration for item in gradient_steps],
        [np.linalg.norm(item.gradient) for item in gradient_steps],
        marker="o",
    )
    axes[0].set_ylabel("Gradient norm")
    axes[1].plot(
        [item.iteration for item in gradient_steps],
        [item.step_size for item in gradient_steps],
        marker="o",
    )
    axes[1].set_ylabel("Step size")
    for axis in axes:
        axis.set_xlabel("Iteration")
        axis.grid(True)
    figure.tight_layout()
    return PlotResult(figure=figure, axes=axes)


def plot_line_search(result: OptimizationResult, iteration: int = -1) -> PlotResult:
    """Plot all objective samples made by one recorded line search."""

    gradient_steps = [item for item in result.history if isinstance(item, GradientIteration)]
    if not gradient_steps:
        raise ValueError("result has no gradient line-search trace.")
    step = gradient_steps[iteration]
    if step.line_search is None:
        raise ValueError("selected iteration has no line-search trace.")
    figure, axis = plt.subplots()
    axis.plot(
        [item.step_size for item in step.line_search.iterations],
        [item.objective for item in step.line_search.iterations],
        marker="o",
    )
    axis.axvline(step.line_search.step_size, linestyle="--", color="tab:red")
    axis.set_xlabel("Step size")
    axis.set_ylabel("Objective")
    axis.grid(True)
    figure.tight_layout()
    return PlotResult(figure=figure, axes=(axis,))


def plot_bayesian(result: BayesianOptimizationResult) -> PlotResult:
    """Plot a one-dimensional Bayesian surrogate, uncertainty, and samples."""

    if result.problem.bounds.dimension != 1:
        raise ValueError("Bayesian surrogate plotting currently requires one dimension.")
    model = result.surrogate
    if not isinstance(model, GaussianProcess):
        raise TypeError("result surrogate is not a GaussianProcess.")
    grid = np.linspace(result.problem.bounds.lower[0], result.problem.bounds.upper[0], 400).reshape(
        -1, 1
    )
    prediction = model.predict(grid)
    figure, axis = plt.subplots()
    axis.plot(grid[:, 0], prediction.mean, label="surrogate")
    axis.fill_between(
        grid[:, 0],
        prediction.mean - 1.96 * prediction.standard_deviation,
        prediction.mean + 1.96 * prediction.standard_deviation,
        alpha=0.25,
        label="95% interval",
    )
    axis.scatter(result.evaluated_points[:, 0], result.evaluated_objectives, label="evaluated")
    axis.legend()
    axis.grid(True)
    figure.tight_layout()
    return PlotResult(figure=figure, axes=(axis,))


def _plot_contour_and_path(result: OptimizationResult, axis: Axes, names: tuple[str, ...]) -> None:
    lower = result.problem.bounds.lower
    upper = result.problem.bounds.upper
    x_values = np.linspace(*_finite_limits(lower[0], upper[0]), 100)
    y_values = np.linspace(*_finite_limits(lower[1], upper[1]), 100)
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    points = np.column_stack((x_grid.reshape(-1), y_grid.reshape(-1)))
    values = np.asarray(result.problem.objective(points), dtype=np.float64)
    if values.size == points.shape[0]:
        axis.contour(x_grid, y_grid, values.reshape(x_grid.shape), levels=12)
    path = result.point_history
    axis.plot(path[:, 0], path[:, 1], marker="o")
    if result.problem.constraints is not None:
        residuals = result.problem.constraints.evaluate(points)
        for index in range(residuals.inequality.shape[1]):
            axis.contour(
                x_grid,
                y_grid,
                residuals.inequality[:, index].reshape(x_grid.shape),
                levels=[0.0],
                colors="tab:red",
            )
        for index in range(residuals.equality.shape[1]):
            axis.contour(
                x_grid,
                y_grid,
                residuals.equality[:, index].reshape(x_grid.shape),
                levels=[0.0],
                colors="tab:blue",
            )
    axis.set_xlabel(names[0])
    axis.set_ylabel(names[1])
    axis.grid(True)


def _finite_limits(lower: float, upper: float) -> tuple[float, float]:
    if lower != upper:
        return lower, upper
    half_width = 0.05 * max(1.0, abs(lower))
    return lower - half_width, upper + half_width
