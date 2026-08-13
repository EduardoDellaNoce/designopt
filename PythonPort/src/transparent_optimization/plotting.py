"""Generic and algorithm-specific Matplotlib visualization of optimization traces.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import AbstractMovieWriter, FuncAnimation
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.widgets import Slider

from transparent_optimization.bayesian import GaussianProcess
from transparent_optimization.results import (
    BayesianOptimizationResult,
    ConstrainedIteration,
    GradientIteration,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    PopulationIteration,
    PopulationOptimizationResult,
)


@dataclass(frozen=True, slots=True)
class PlotResult:
    """A created Matplotlib figure and its axes."""

    figure: Figure
    axes: tuple[Axes, ...]


@dataclass(frozen=True, slots=True)
class PlotOptions:
    """Reusable high-level figure styling and export policy.

    Matplotlib keyword mappings hold the option bundles and keep figure, line, axes,
    legend, and save choices separate.
    A suffix-less ``save_path`` is treated as a folder and receives the plotting
    function's descriptive default filename.
    """

    save_path: str | Path | None = None
    close_after_saving: bool = False
    figure_options: Mapping[str, Any] | None = None
    save_options: Mapping[str, Any] | None = None
    line_options: Mapping[str, Any] | None = None
    axes_options: Mapping[str, Any] | None = None
    legend_options: Mapping[str, Any] | None = None
    show_grid: bool | str = True
    axis_font_size: float = 12.0
    title_font_size: float = 14.0

    def __post_init__(self) -> None:
        if not isinstance(self.close_after_saving, bool):
            raise TypeError("close_after_saving must be a boolean.")
        if not isinstance(self.show_grid, (bool, str)):
            raise TypeError("show_grid must be a boolean or 'minor'.")
        if isinstance(self.show_grid, str) and self.show_grid.casefold() not in {
            "on",
            "off",
            "minor",
        }:
            raise ValueError("string show_grid must be 'on', 'off', or 'minor'.")
        for name in (
            "figure_options",
            "save_options",
            "line_options",
            "axes_options",
            "legend_options",
        ):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Mapping):
                raise TypeError(f"{name} must be a mapping when supplied.")
        for name in ("axis_font_size", "title_font_size"):
            value = float(getattr(self, name))
            if value <= 0.0 or not np.isfinite(value):
                raise ValueError(f"{name} must be finite and positive.")


@dataclass(slots=True)
class AnimationController:
    """Reusable Matplotlib animation, optional slider, and export controller."""

    figure: Figure
    animation: FuncAnimation
    frame_count: int
    update: Callable[[int], Sequence[Artist]]
    slider: Slider | None = None
    current_frame: int = 0

    def set_frame(self, frame: int) -> tuple[Artist, ...]:
        """Update the figure to one zero-based frame and synchronize the slider."""

        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)):
            raise TypeError("frame must be an integer.")
        if not 0 <= frame < self.frame_count:
            raise IndexError("frame is outside the animation range.")
        self.current_frame = int(frame)
        artists = tuple(self.update(self.current_frame))
        if self.slider is not None and round(self.slider.val) != self.current_frame:
            self.slider.set_val(self.current_frame)
        self.figure.canvas.draw_idle()
        return artists

    def save(
        self,
        path: str | Path,
        *,
        frames_per_second: float = 5.0,
        dpi: int = 100,
        writer: str | AbstractMovieWriter | None = None,
    ) -> Path:
        """Export GIF or video through an available Matplotlib animation writer."""

        target = Path(path)
        if frames_per_second <= 0.0 or not np.isfinite(frames_per_second):
            raise ValueError("frames_per_second must be finite and positive.")
        if isinstance(dpi, bool) or not isinstance(dpi, (int, np.integer)) or dpi < 1:
            raise ValueError("dpi must be a positive integer.")
        target.parent.mkdir(parents=True, exist_ok=True)
        effective_writer = writer
        if effective_writer is None and target.suffix.casefold() == ".gif":
            effective_writer = "pillow"
        self.animation.save(
            target,
            writer=effective_writer,
            fps=max(1, round(frames_per_second)),
            dpi=int(dpi),
        )
        return target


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


def plot_point_optimization_results(
    result: OptimizationResult,
    *,
    design_variable_names: tuple[str, ...] | None = None,
    show_contour: bool = True,
    make_individual_design_variable_plots: bool = False,
    make_normalized_design_variable_plots: bool = False,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Create a comprehensive native scalar-optimization result dashboard."""

    base = plot_results(
        result,
        variable_names=design_variable_names,
        show_contour=show_contour,
    )
    if not make_individual_design_variable_plots and not make_normalized_design_variable_plots:
        return _finalize_plot(base, plot_options, "optimization_results.png")
    history = result.point_history
    names = design_variable_names or tuple(f"x_{index + 1}" for index in range(history.shape[1]))
    extra_count = int(make_individual_design_variable_plots) + int(
        make_normalized_design_variable_plots
    )
    figure, extra_axes = plt.subplots(1, extra_count, figsize=(5.0 * extra_count, 4.0))
    axes = tuple(np.asarray(extra_axes, dtype=object).reshape(-1))
    current = 0
    if make_individual_design_variable_plots:
        for index, name in enumerate(names):
            axes[current].plot(history[:, index], marker="o", label=name)
        axes[current].legend()
        axes[current].set_ylabel("Design variable")
        current += 1
    if make_normalized_design_variable_plots:
        width = result.problem.bounds.width.copy()
        width[width == 0.0] = 1.0
        normalized = (history - result.problem.bounds.lower) / width
        for index, name in enumerate(names):
            axes[current].plot(normalized[:, index], marker="o", label=name)
        axes[current].legend()
        axes[current].set_ylabel("Normalized design variable")
    for axis in axes:
        axis.set_xlabel("Iteration")
        axis.grid(True)
    figure.tight_layout()
    return _finalize_plot(
        PlotResult(figure=figure, axes=axes),
        plot_options,
        "optimization_results.png",
    )


def plot_point_optimization_contour_2d(
    objective: Callable[[np.ndarray], object],
    bounds: object,
    *,
    figure: Figure | None = None,
    grid_relative_step_size: float = 0.01,
    contour_levels: int | Sequence[float] = 10,
    design_variable_names: tuple[str, str] | None = None,
    contour_options: Mapping[str, Any] | None = None,
) -> PlotResult:
    """Plot a bounded two-dimensional scalar objective contour."""

    from transparent_optimization.problem import Bounds

    if not isinstance(bounds, Bounds) or bounds.dimension != 2:
        raise ValueError("bounds must be a two-dimensional Bounds instance.")
    if not 0.0 < grid_relative_step_size <= 1.0:
        raise ValueError("grid_relative_step_size must lie in (0, 1].")
    count = max(2, int(np.ceil(1.0 / grid_relative_step_size)) + 1)
    x_values = np.linspace(bounds.lower[0], bounds.upper[0], count)
    y_values = np.linspace(bounds.lower[1], bounds.upper[1], count)
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    points = np.column_stack((x_grid.reshape(-1), y_grid.reshape(-1)))
    values = np.asarray(objective(points), dtype=np.float64).reshape(-1)
    if values.size != points.shape[0] or not np.all(np.isfinite(values)):
        raise ValueError("objective must return one finite scalar per grid point.")
    created = plt.figure() if figure is None else figure
    axis = created.add_subplot(111)
    axis.contour(
        x_grid,
        y_grid,
        values.reshape(x_grid.shape),
        levels=contour_levels,
        **({} if contour_options is None else contour_options),
    )
    names = design_variable_names or ("x_1", "x_2")
    axis.set_xlabel(names[0])
    axis.set_ylabel(names[1])
    axis.grid(True)
    created.tight_layout()
    return PlotResult(created, (axis,))


def plot_objective_value_progress_2d(
    result: OptimizationResult,
    *,
    algorithm: str | None = None,
    show_contour: bool = True,
    contour_levels: int | Sequence[float] = 10,
    include_legend: bool = True,
    include_arrow: bool = True,
    variable_names: tuple[str, str] | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Plot a two-dimensional optimization path over its objective contour."""

    if result.problem.bounds.dimension != 2:
        raise ValueError("plot_objective_value_progress_2d requires two variables.")
    return plot_objective_value_progress_nd(
        result,
        algorithm=algorithm,
        show_contour=show_contour,
        contour_levels=contour_levels,
        include_legend=include_legend,
        include_arrow=include_arrow,
        variable_names=variable_names,
        plot_options=plot_options,
        default_filename="objective_progress_2d.png",
    )


def plot_objective_value_progress_nd(
    result: OptimizationResult,
    *,
    algorithm: str | None = None,
    show_contour: bool = True,
    contour_levels: int | Sequence[float] = 10,
    include_legend: bool = True,
    include_arrow: bool = True,
    variable_names: tuple[str, ...] | None = None,
    plot_options: PlotOptions | None = None,
    default_filename: str = "objective_progress.png",
) -> PlotResult:
    """Plot every pairwise design projection and scalar objective history."""

    dimension = result.problem.bounds.dimension
    names = variable_names or tuple(f"x_{index + 1}" for index in range(dimension))
    if len(names) != dimension:
        raise ValueError("variable_names must match the problem dimension.")
    pairs = tuple(combinations(range(dimension), 2))
    panel_count = len(pairs) + 1
    figure, axes_array = plt.subplots(
        1,
        panel_count,
        figsize=(5.0 * panel_count, 4.0),
        squeeze=False,
    )
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    path = result.point_history
    objective_history = result.objective_history
    for axis, (first, second) in zip(axes, pairs, strict=False):
        if show_contour:
            x_values = np.linspace(
                *_finite_limits(
                    result.problem.bounds.lower[first],
                    result.problem.bounds.upper[first],
                ),
                60,
            )
            y_values = np.linspace(
                *_finite_limits(
                    result.problem.bounds.lower[second],
                    result.problem.bounds.upper[second],
                ),
                60,
            )
            x_grid, y_grid = np.meshgrid(x_values, y_values)
            grid = np.repeat(result.initial_x.reshape(1, -1), x_grid.size, axis=0)
            grid[:, first] = x_grid.reshape(-1)
            grid[:, second] = y_grid.reshape(-1)
            values = np.asarray(result.problem.objective(grid), dtype=np.float64).reshape(-1)
            if values.size != grid.shape[0] or not np.all(np.isfinite(values)):
                raise ValueError("objective must return one finite scalar per contour point.")
            axis.contour(
                x_grid,
                y_grid,
                values.reshape(x_grid.shape),
                levels=contour_levels,
            )
        if isinstance(result, PopulationOptimizationResult):
            axis.scatter(
                result.final_population[:, first],
                result.final_population[:, second],
                alpha=0.3,
                label="final population",
            )
        axis.scatter(
            path[:, first],
            path[:, second],
            c=objective_history,
            label="best points",
        )
        axis.plot(
            path[:, first],
            path[:, second],
            label=algorithm or "optimization",
        )
        if include_arrow and path.shape[0] > 1:
            delta = path[-1, [first, second]] - path[-2, [first, second]]
            axis.arrow(
                path[-2, first],
                path[-2, second],
                delta[0],
                delta[1],
                length_includes_head=True,
                head_width=0.02
                * max(
                    result.problem.bounds.width[first],
                    result.problem.bounds.width[second],
                ),
                color="tab:red",
            )
        axis.set_xlabel(names[first])
        axis.set_ylabel(names[second])
        axis.grid(True)
        if include_legend:
            axis.legend()
    objective_axis = axes[-1]
    objective_axis.plot(
        np.arange(objective_history.size),
        objective_history,
        marker="o",
        label=algorithm or "objective",
    )
    objective_axis.set_xlabel("Iteration")
    objective_axis.set_ylabel("Objective")
    objective_axis.grid(True)
    if include_legend:
        objective_axis.legend()
    figure.tight_layout()
    return _finalize_plot(
        PlotResult(figure, axes),
        plot_options,
        default_filename,
    )


def plot_constraint_optimization_progress(
    result: OptimizationResult,
    *,
    optimization_method: str | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Plot objective and aggregate constraint-violation histories."""

    constraints = [
        item.constraints for item in result.history if isinstance(item, ConstrainedIteration)
    ]
    if not constraints:
        raise ValueError("result has no constrained-iteration trace.")
    figure, axes_array = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    axes[0].plot(result.objective_history[1 : len(constraints) + 1], marker="o")
    axes[0].set_ylabel("Objective")
    axes[1].plot([float(item.violation()[0]) for item in constraints], marker="o")
    axes[1].set_ylabel("Aggregate constraint violation")
    for axis in axes:
        axis.set_xlabel("Iteration")
        axis.grid(True)
    figure.suptitle(optimization_method or "Constrained optimization")
    figure.tight_layout()
    return _finalize_plot(
        PlotResult(figure, axes),
        plot_options,
        "constraint_progress.png",
    )


def plot_point_multiobjective_optimization_results(
    result: MultiobjectiveOptimizationResult,
    *,
    design_variable_names: tuple[str, ...] | None = None,
    objective_value_names: tuple[str, ...] | None = None,
    show_population: bool = True,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Plot a Pareto archive in objective space and its first design projection."""

    objective_count = result.pareto_objectives.shape[1]
    if objective_count < 2:
        raise ValueError("multiobjective plotting requires at least two objectives.")
    figure, axes_array = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    if show_population:
        axes[0].scatter(
            result.final_population_objectives[:, 0],
            result.final_population_objectives[:, 1],
            alpha=0.35,
            label="population",
        )
    order = np.argsort(result.pareto_objectives[:, 0], kind="stable")
    front = result.pareto_objectives[order]
    axes[0].plot(front[:, 0], front[:, 1], marker="o", label="Pareto front")
    objective_names = objective_value_names or tuple(
        f"f_{index + 1}" for index in range(objective_count)
    )
    if len(objective_names) != objective_count:
        raise ValueError("objective_value_names must match the objective count.")
    axes[0].set_xlabel(objective_names[0])
    axes[0].set_ylabel(objective_names[1])
    axes[0].legend()
    dimension = result.problem.bounds.dimension
    design_names = design_variable_names or tuple(f"x_{index + 1}" for index in range(dimension))
    if len(design_names) != dimension:
        raise ValueError("design_variable_names must match the design dimension.")
    if dimension == 1:
        axes[1].scatter(result.pareto_designs[:, 0], result.pareto_objectives[:, 0])
        axes[1].set_ylabel(objective_names[0])
    else:
        axes[1].scatter(result.pareto_designs[:, 0], result.pareto_designs[:, 1])
        axes[1].set_ylabel(design_names[1])
    axes[1].set_xlabel(design_names[0])
    for axis in axes:
        axis.grid(True)
    figure.tight_layout()
    return _finalize_plot(
        PlotResult(figure, axes),
        plot_options,
        "multiobjective_results.png",
    )


def plot_create_gif_video_slider(
    figure: Figure,
    frame_count: int,
    update_plot_function: Callable[[int], Sequence[Artist]],
    *,
    frames_per_second: float = 5.0,
    interactive_slider: bool = True,
    save_path: str | Path | None = None,
    save_individual_frames: str | Path | None = None,
    dpi: int = 100,
) -> AnimationController:
    """Create an animation with optional slider, GIF/video, and frame exports."""

    if isinstance(frame_count, bool) or not isinstance(frame_count, (int, np.integer)):
        raise TypeError("frame_count must be an integer.")
    if frame_count < 1:
        raise ValueError("frame_count must be positive.")
    interval = 1000.0 / frames_per_second
    slider: Slider | None = None
    if interactive_slider:
        figure.subplots_adjust(bottom=0.16)
        slider_axis = figure.add_axes((0.1, 0.04, 0.8, 0.04))
        slider = Slider(
            slider_axis,
            "Iteration",
            0,
            frame_count - 1,
            valinit=0,
            valstep=1,
        )
    animation = FuncAnimation(
        figure,
        lambda frame: tuple(update_plot_function(int(frame))),
        frames=frame_count,
        interval=interval,
        blit=False,
    )
    controller = AnimationController(
        figure=figure,
        animation=animation,
        frame_count=frame_count,
        update=update_plot_function,
        slider=slider,
    )
    if slider is not None:
        slider.on_changed(lambda value: controller.set_frame(round(value)))
    if save_individual_frames is not None:
        folder = Path(save_individual_frames)
        folder.mkdir(parents=True, exist_ok=True)
        for frame in range(frame_count):
            controller.set_frame(frame)
            figure.savefig(folder / f"frame_{frame:04d}.png", dpi=dpi)
    if save_path is not None:
        controller.save(
            save_path,
            frames_per_second=frames_per_second,
            dpi=dpi,
        )
    return controller


def plot_population_progress(
    result: PopulationOptimizationResult,
    *,
    animate: bool = False,
    frames_per_second: float = 5.0,
    save_path: str | Path | None = None,
) -> PlotResult | AnimationController:
    """Plot or animate the recorded population progress."""

    if not animate:
        return plot_population(result)
    if result.problem.bounds.dimension < 2:
        raise ValueError("animated population progress requires at least two variables.")
    frames = [item for item in result.history if isinstance(item, PopulationIteration)]
    if not frames:
        raise ValueError("result has no population history.")
    figure, axis = plt.subplots()
    scatter = axis.scatter([], [])
    axis.set_xlim(result.problem.bounds.lower[0], result.problem.bounds.upper[0])
    axis.set_ylim(result.problem.bounds.lower[1], result.problem.bounds.upper[1])
    axis.grid(True)

    def update(frame: int) -> tuple[Artist, ...]:
        scatter.set_offsets(frames[frame].population[:, :2])
        axis.set_title(f"Iteration {frames[frame].iteration}")
        return (scatter,)

    return plot_create_gif_video_slider(
        figure,
        len(frames),
        update,
        frames_per_second=frames_per_second,
        save_path=save_path,
    )


def plot_point_gradient_progress(
    result: OptimizationResult, *, plot_options: PlotOptions | None = None
) -> PlotResult:
    """Plot gradient progress with common high-level styling and export options."""

    return _finalize_plot(
        plot_gradients(result),
        plot_options,
        "gradient_progress.png",
    )


def plot_point_line_search_progress(
    result: OptimizationResult,
    iteration: int = -1,
    *,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Plot a line-search trace with common high-level styling and export options."""

    return _finalize_plot(
        plot_line_search(result, iteration),
        plot_options,
        "line_search_progress.png",
    )


def _finalize_plot(
    result: PlotResult, options: PlotOptions | None, default_filename: str
) -> PlotResult:
    """Apply local Matplotlib options and optionally save and close a figure."""

    if options is None:
        return result
    if options.figure_options is not None:
        result.figure.set(**dict(options.figure_options))
    grid_mode = options.show_grid.casefold() if isinstance(options.show_grid, str) else None
    for axis in result.axes:
        if options.axes_options is not None:
            axis.set(**dict(options.axes_options))
        for line in axis.lines:
            if options.line_options is not None:
                line.set(**dict(options.line_options))
        axis.tick_params(labelsize=options.axis_font_size)
        axis.xaxis.label.set_fontsize(options.axis_font_size)
        axis.yaxis.label.set_fontsize(options.axis_font_size)
        axis.title.set_fontsize(options.title_font_size)
        if grid_mode == "minor":
            axis.minorticks_on()
            axis.grid(True, which="both")
        else:
            axis.grid(
                options.show_grid if isinstance(options.show_grid, bool) else grid_mode == "on"
            )
        legend = axis.get_legend()
        if legend is not None and options.legend_options is not None:
            legend.remove()
            axis.legend(**dict(options.legend_options))
    result.figure.tight_layout()
    if options.save_path is not None:
        target = Path(options.save_path)
        if target.suffix == "":
            target = target / default_filename
        target.parent.mkdir(parents=True, exist_ok=True)
        result.figure.savefig(
            target, **({} if options.save_options is None else options.save_options)
        )
        if options.close_after_saving:
            plt.close(result.figure)
    return result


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
