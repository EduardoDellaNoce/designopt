"""Draw population histories and the recorded decisions of population algorithms.

Static plots show final generations. Animation frames show successive retained generations.
Coordinate projections expose population movement. Stage plots also show the operators that produced
each generation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.artist import Artist
from matplotlib.collections import PathCollection

from designopt.point.results import (
    PopulationIteration,
    PopulationOptimizationResult,
)

from .animation import plot_create_gif_video_slider
from .base import (
    AnimationController,
    AnimationOptions,
    PlotOptions,
    PlotResult,
    PopulationStage,
    ProgressStyleOptions,
    SliderOptions,
    _artist_options,
    _close_new_figures_on_error,
    _contour_sample_count,
    _finalize_plot,
    _finite_limits,
    _objective_grid,
    _plot_contour,
    _PlotWork,
    _population_iterations,
    _population_start,
    _preflight_plot,
    _set_design_axis_limits,
    _set_grid,
    _variable_names,
)
from .stages import _plot_population_stage_progress, _resolve_population_stage


@_close_new_figures_on_error
def plot_population(
    result: PopulationOptimizationResult,
    *,
    style_options: ProgressStyleOptions | None = None,
) -> PlotResult:
    """Plot initial and final populations beside best-objective history.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Population result providing initial/final populations and best-objective history.
    style_options : ProgressStyleOptions | None
        Apply ``current_population`` styles to the initial population and ``final_population`` to
        the final population.
        Apply ``objective_line`` styles to best-objective history.
        Caller labels override the defaults. Omitted styles retain Matplotlib's styles.

    Returns
    -------
    PlotResult
        Figure containing population-projection and best-objective axes.

    Notes
    -----
    For one variable, place initial and final populations on separate horizontal rows.
    Otherwise project the first two design coordinates.
    The second panel uses recorded iteration numbers and best objective values.
    """

    dimension = result.problem.bounds.dimension
    styles = style_options or ProgressStyleOptions()
    figure, axes_array = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes = tuple(np.asarray(axes_array).reshape(-1))
    if dimension == 1:
        axes[0].scatter(
            result.initial_population[:, 0],
            np.zeros(result.initial_population.shape[0]),
            **_artist_options({"label": "initial"}, styles.current_population),
        )
        axes[0].scatter(
            result.final_population[:, 0],
            np.ones(result.final_population.shape[0]),
            **_artist_options({"label": "final"}, styles.final_population),
        )
    else:
        axes[0].scatter(
            result.initial_population[:, 0],
            result.initial_population[:, 1],
            **_artist_options({"label": "initial"}, styles.current_population),
        )
        axes[0].scatter(
            result.final_population[:, 0],
            result.final_population[:, 1],
            **_artist_options({"label": "final"}, styles.final_population),
        )
    axes[0].legend()
    axes[0].grid(True)
    axes[1].plot(
        [0, *[item.iteration for item in result.history]],
        result.objective_history,
        **_artist_options({"marker": "o"}, styles.objective_line),
    )
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Best objective")
    axes[1].grid(True)
    figure.tight_layout()
    return PlotResult(figure=figure, axes=axes)


@_close_new_figures_on_error
def animate_population(
    result: PopulationOptimizationResult, *, interval: int = 200
) -> FuncAnimation:
    """Animate the first two coordinates of each retained population.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Population result whose ``PopulationIteration`` records supply animation frames.
    interval : int
        Delay between frames in milliseconds.

    Returns
    -------
    FuncAnimation
        Matplotlib animation for saving and replaying the recorded populations.

    Notes
    -----
    Project the first two coordinates of each retained population.
    Convert the millisecond interval to frames per second and disable the slider.
    Return the underlying Matplotlib animation object.
    """

    if result.problem.bounds.dimension < 2:
        raise ValueError("population animation requires at least two dimensions.")
    if isinstance(interval, bool) or not isinstance(interval, (int, np.integer)) or interval < 1:
        raise ValueError("interval must be a positive integer.")
    frames = [item for item in result.history if isinstance(item, PopulationIteration)]
    if not frames:
        raise ValueError("population animation requires recorded iterations.")
    figure, axis = plt.subplots()
    scatter = axis.scatter([], [])
    observed = np.vstack((result.initial_population, *[item.population for item in frames]))
    for coordinate, setter in ((0, axis.set_xlim), (1, axis.set_ylim)):
        low, high = _finite_limits(
            float(np.min(observed[:, coordinate])), float(np.max(observed[:, coordinate]))
        )
        lower = result.problem.bounds.lower[coordinate]
        upper = result.problem.bounds.upper[coordinate]
        setter(lower if np.isfinite(lower) else low, upper if np.isfinite(upper) else high)
    axis.grid(True)

    def update(frame: int) -> tuple[PathCollection]:
        """Draw the recorded data for one animation frame.

        Parameters
        ----------
        frame : int
            Zero-based (first index is 0) animation frame index.

        Returns
        -------
        tuple[PathCollection]
            The updated population scatter collection.

        Notes
        -----
        Project one retained generation onto the first two coordinates. Update the shared scatter.
        The record's iteration number can differ from its position in a sparse retained history.
        Keep this callback nested because it owns this figure's scatter and selected frames.
        """
        population = frames[frame].population
        scatter.set_offsets(population[:, :2])
        axis.set_title(f"Iteration {frames[frame].iteration}")
        return (scatter,)

    controller = plot_create_gif_video_slider(
        figure,
        len(frames),
        update,
        animation_options=AnimationOptions(frames_per_second=1000.0 / interval),
        interactive_slider=False,
    )
    return controller.animation


@_close_new_figures_on_error
def plot_population_progress(
    result: PopulationOptimizationResult,
    *,
    animate: bool = False,
    frames_per_second: float | None = None,
    save_path: str | Path | None = None,
    animation_options: AnimationOptions | None = None,
    slider_options: SliderOptions | None = None,
    show_contour: bool = True,
    contour_resolution: int = 100,
    include_legend: bool = True,
    variable_names: tuple[str, ...] | None = None,
    use_design_space_as_axis_limits: bool = True,
    show_grid: bool | str = True,
    stage: PopulationStage = "none",
    number_of_rows: int | None = None,
    number_of_columns: int | None = None,
    style_options: ProgressStyleOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot or animate current/next populations in every ordered projection.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result with initial population and ``PopulationIteration`` generation records.
    animate : bool
        Whether to return an animated rather than static rendering.
    frames_per_second : float | None
        Positive output animation frame rate.
    save_path : str | Path | None
        Destination path for an exported animation.
    animation_options : AnimationOptions | None
        Frame rate, export, and pause controls; explicit
        ``frames_per_second`` and ``save_path`` override corresponding fields.
    slider_options : SliderOptions | None
        Interactive slider visibility, placement, labeling, and initial frame.
    show_contour : bool
        Whether to draw the objective contour background.
    contour_resolution : int
        Number of grid samples per plotted design dimension.
    include_legend : bool
        Whether to add a legend for labeled artists.
    variable_names : tuple[str, ...] | None
        Optional labels for design variables.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    show_grid : bool | str
        Whether to display axes grid lines.
    stage : PopulationStage
        Algorithm-stage drawing routine to use.  ``'none'`` keeps the generic
        current/next projection, ``'auto'`` selects the differential-evolution,
        genetic-algorithm, or particle-swarm stage panels from the recorded
        iteration type, and the remaining values request one explicitly.
    number_of_rows : int | None
        Positive subplot-row count for the particle-swarm stage layout.
    number_of_columns : int | None
        Positive subplot-column count for the particle-swarm stage layout.
    style_options : ProgressStyleOptions | None
        Overrides for contours, current/next-population scatters, and every
        algorithm-stage artist.
    plot_options : PlotOptions | None
        Static grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult | AnimationController
        Static final current/next population projections, or a generation
        controller updating every ordered pair of design variables.

    Notes
    -----
    Generic plots use every ordered coordinate pair, so swapped axes receive separate panels.
    Each frame compares the saved starting population with the population produced by that
    generation.
    Sparse histories require enough evidence to identify the starting population.
    Stage plots instead use unordered coordinate pairs and recorded algorithm-specific decisions.
    Contours are available only for two-variable problems.
    When no generation records exist, return a static initial/final population plot.
    That fallback uses ``current_population`` styles for initial markers and ``final_population``
    styles for final markers.
    Backgrounds prefer the saved ``result.merit_function`` and otherwise evaluate the problem
    objective.
    A merit value combines objectives into one scalar and applies the saved constraint penalty
    policy.
    See :class:`~designopt.point.results.OptimizationResult` for the ``evaluation_options``
    contract.
    Recorded scalar histories follow the method's evaluation policy at the full recorded designs.
    Background evaluations can call user callbacks again; they do not alter completed solver counts.
    """

    policy = (plot_options or PlotOptions()).resource_policy
    if result.problem.bounds.dimension < 2 and animate:
        raise ValueError("animated population progress requires at least two variables.")
    frames = _population_iterations(result)
    if result.problem.bounds.dimension < 2 or not frames:
        population_rows = len(result.initial_population) + len(result.final_population)
        _preflight_plot(
            _PlotWork(
                samples=max(population_rows, len(result.history) + 1),
                panels=2,
                memory_bytes=population_rows * 2 * 8 * 2 + 2 * 500 * 400 * 4 * 2,
            ),
            policy,
            operation="population history display",
        )
        return _finalize_plot(
            plot_population(result, style_options=style_options),
            plot_options,
            "population_progress.png",
        )
    resolved_stage = _resolve_population_stage(stage, frames)
    if resolved_stage != "none":
        return _plot_population_stage_progress(
            result,
            frames,
            resolved_stage,
            animate=animate,
            frames_per_second=frames_per_second,
            save_path=save_path,
            animation_options=animation_options,
            slider_options=slider_options,
            show_contour=show_contour,
            contour_resolution=contour_resolution,
            include_legend=include_legend,
            variable_names=variable_names,
            use_design_space_as_axis_limits=use_design_space_as_axis_limits,
            show_grid=show_grid,
            number_of_rows=number_of_rows,
            number_of_columns=number_of_columns,
            style_options=style_options,
            plot_options=plot_options,
        )
    dimension = result.problem.bounds.dimension
    names = _variable_names(dimension, variable_names)
    styles = style_options or ProgressStyleOptions()
    pair_count = dimension * (dimension - 1)
    population_rows = max(
        len(result.initial_population), *(len(item.population) for item in frames)
    )
    grid_rows = _contour_sample_count(contour_resolution) if show_contour and dimension == 2 else 0
    _preflight_plot(
        _PlotWork(
            samples=max(2 * population_rows, grid_rows),
            evaluations=pair_count * grid_rows,
            pairs=pair_count,
            panels=pair_count,
            memory_bytes=pair_count * 1500 * 1300 * 4
            + pair_count * population_rows * 2 * 8 * 4
            + pair_count * grid_rows * (dimension + 3) * 8 * 2,
        ),
        policy,
        operation="population display",
    )
    pairs = tuple(
        (row, column) for row in range(dimension) for column in range(dimension) if row != column
    )
    figure, axes_array = plt.subplots(
        dimension,
        dimension - 1,
        figsize=(4.5 * max(1, dimension - 1), 4.0 * dimension),
        squeeze=False,
    )
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    current_artists: list[PathCollection] = []
    next_artists: list[PathCollection] = []
    for axis, (row, column) in zip(axes, pairs, strict=True):
        if show_contour and dimension == 2:
            x_grid, y_grid, objective_grid = _objective_grid(
                result,
                column,
                row,
                resolution=contour_resolution,
                resource_policy=(plot_options or PlotOptions()).resource_policy,
                use_design_space_limits=True,
            )
            _plot_contour(
                axis,
                x_grid,
                y_grid,
                objective_grid,
                **_artist_options({}, styles.contour),
            )
        current_artists.append(
            axis.scatter(
                [],
                [],
                label="Current population",
                **_artist_options(
                    {"marker": ".", "color": "tab:blue", "s": 100.0}, styles.current_population
                ),
            )
        )
        next_artists.append(
            axis.scatter(
                [],
                [],
                label="Next population",
                **_artist_options(
                    {"marker": "*", "color": "tab:green", "s": 100.0}, styles.next_population
                ),
            )
        )
        axis.set_xlabel(names[column])
        axis.set_ylabel(names[row])
        if use_design_space_as_axis_limits:
            _set_design_axis_limits(axis, result, column, row)
        else:
            observed = np.vstack((result.initial_population, *(item.population for item in frames)))
            axis.update_datalim(observed[:, [column, row]])
            axis.autoscale_view()
        _set_grid(axis, show_grid)
        if include_legend:
            axis.legend()

    def update(frame: int) -> tuple[Artist, ...]:
        """Draw the recorded data for one animation frame.

        Parameters
        ----------
        frame : int
            Zero-based (first index is 0) animation frame index.

        Returns
        -------
        tuple[Artist, ...]
            Current- and next-population scatter artists for every projection.

        Notes
        -----
        Compare the saved starting population with the generation's selected population.
        Apply that same transition to every coordinate projection.
        Keep this callback nested because it shares projection artists and coordinate pairs.
        """
        current = _population_start(result, frames, frame)
        following = frames[frame].population
        updated: list[Artist] = []
        for axis, current_artist, next_artist, (row, column) in zip(
            axes, current_artists, next_artists, pairs, strict=True
        ):
            current_artist.set_offsets(current[:, [column, row]])
            next_artist.set_offsets(following[:, [column, row]])
            axis.set_title(f"Iteration {frames[frame].iteration}")
            updated.extend((current_artist, next_artist))
        figure.suptitle(
            f"Iteration {frames[frame].iteration}, Population Size {following.shape[0]}"
        )
        return tuple(updated)

    if animate:
        return plot_create_gif_video_slider(
            figure,
            len(frames),
            update,
            frames_per_second=frames_per_second,
            save_path=save_path,
            animation_options=animation_options,
            slider_options=slider_options,
        )
    update(len(frames) - 1)
    return _finalize_plot(PlotResult(figure, axes), plot_options, "population_progress.png")


@_close_new_figures_on_error
def plot_differential_evolution_progress(
    result: PopulationOptimizationResult,
    *,
    animate: bool = False,
    frames_per_second: float | None = None,
    save_path: str | Path | None = None,
    animation_options: AnimationOptions | None = None,
    slider_options: SliderOptions | None = None,
    show_contour: bool = True,
    contour_resolution: int = 100,
    include_legend: bool = True,
    variable_names: tuple[str, ...] | None = None,
    use_design_space_as_axis_limits: bool = True,
    show_grid: bool | str = True,
    style_options: ProgressStyleOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot or animate the four differential-evolution stages of each generation.

    Every pair of design variables receives mutation-selection, donor-vector,
    recombination, and survivor-selection panels.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result whose history contains ``DifferentialEvolutionIteration`` records.
    animate : bool
        Whether to return an animated rather than static rendering.
    frames_per_second : float | None
        Positive output animation frame rate.
    save_path : str | Path | None
        Destination path for an exported animation.
    animation_options : AnimationOptions | None
        Frame rate, export, and pause controls.
    slider_options : SliderOptions | None
        Interactive slider visibility, placement, labeling, and initial frame.
    show_contour : bool
        Whether to draw the objective contour background in two dimensions.
    contour_resolution : int
        Number of grid samples per plotted design dimension.
    include_legend : bool
        Whether to add the legend entries of every stage panel.
    variable_names : tuple[str, ...] | None
        Optional labels for design variables.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    show_grid : bool | str
        Whether to display axes grid lines.
    style_options : ProgressStyleOptions | None
        Overrides for the contour, connector lines, and every stage marker.
    plot_options : PlotOptions | None
        Static grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult | AnimationController
        Static final-generation stage panels, or a generation controller.

    Notes
    -----
    Project every unordered coordinate pair into four stage panels.
    Saved donor indices and vectors show mutation. Each recombination mask entry selects a whole
    trial row.
    True selects the donor row; false selects the target row. Coordinates are not selected
    independently.
    This saved decision distinguishes the Python whole-row variant from coordinate-wise crossover.
    Survivor decisions distinguish retained population members from accepted or rejected trials.
    The function draws saved decisions without rerunning differential evolution.
    """

    return plot_population_progress(
        result,
        animate=animate,
        frames_per_second=frames_per_second,
        save_path=save_path,
        animation_options=animation_options,
        slider_options=slider_options,
        show_contour=show_contour,
        contour_resolution=contour_resolution,
        include_legend=include_legend,
        variable_names=variable_names,
        use_design_space_as_axis_limits=use_design_space_as_axis_limits,
        show_grid=show_grid,
        stage="differential_evolution",
        style_options=style_options,
        plot_options=plot_options,
    )


@_close_new_figures_on_error
def plot_genetic_algorithm_progress(
    result: PopulationOptimizationResult,
    *,
    animate: bool = False,
    frames_per_second: float | None = None,
    save_path: str | Path | None = None,
    animation_options: AnimationOptions | None = None,
    slider_options: SliderOptions | None = None,
    show_contour: bool = True,
    contour_resolution: int = 100,
    include_legend: bool = True,
    variable_names: tuple[str, ...] | None = None,
    use_design_space_as_axis_limits: bool = True,
    show_grid: bool | str = True,
    style_options: ProgressStyleOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot or animate the four genetic-algorithm stages of each generation.

    Every pair of design variables receives parent-selection, crossover,
    mutation, and survivor-selection panels.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result whose history contains ``GeneticIteration`` records.
    animate : bool
        Whether to return an animated rather than static rendering.
    frames_per_second : float | None
        Positive output animation frame rate.
    save_path : str | Path | None
        Destination path for an exported animation.
    animation_options : AnimationOptions | None
        Frame rate, export, and pause controls.
    slider_options : SliderOptions | None
        Interactive slider visibility, placement, labeling, and initial frame.
    show_contour : bool
        Whether to draw the objective contour background in two dimensions.
    contour_resolution : int
        Number of grid samples per plotted design dimension.
    include_legend : bool
        Whether to add the legend entries of every stage panel.
    variable_names : tuple[str, ...] | None
        Optional labels for design variables.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    show_grid : bool | str
        Whether to display axes grid lines.
    style_options : ProgressStyleOptions | None
        Overrides for the contour, connector lines, and every stage marker.
    plot_options : PlotOptions | None
        Static grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult | AnimationController
        Static final-generation stage panels, or a generation controller.

    Notes
    -----
    Project every unordered coordinate pair into four stage panels.
    Saved parent indices show selection. Offspring show crossover and mutation.
    Survivor evidence identifies which original and mutated candidates remain in the next
    population.
    The function draws saved decisions without rerunning the genetic algorithm.
    """

    return plot_population_progress(
        result,
        animate=animate,
        frames_per_second=frames_per_second,
        save_path=save_path,
        animation_options=animation_options,
        slider_options=slider_options,
        show_contour=show_contour,
        contour_resolution=contour_resolution,
        include_legend=include_legend,
        variable_names=variable_names,
        use_design_space_as_axis_limits=use_design_space_as_axis_limits,
        show_grid=show_grid,
        stage="genetic_algorithm",
        style_options=style_options,
        plot_options=plot_options,
    )


@_close_new_figures_on_error
def plot_particle_swarm_progress(
    result: PopulationOptimizationResult,
    *,
    animate: bool = False,
    frames_per_second: float | None = None,
    save_path: str | Path | None = None,
    animation_options: AnimationOptions | None = None,
    slider_options: SliderOptions | None = None,
    show_contour: bool = True,
    contour_resolution: int = 100,
    include_legend: bool = True,
    variable_names: tuple[str, ...] | None = None,
    use_design_space_as_axis_limits: bool = True,
    show_grid: bool | str = True,
    number_of_rows: int | None = None,
    number_of_columns: int | None = None,
    style_options: ProgressStyleOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot or animate swarm positions, best positions, and velocity arrows.

    Every pair of design variables receives one panel showing the current and
    next swarm, the personal- and global-best positions, and the velocity field.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result whose history contains ``ParticleSwarmIteration`` records.
    animate : bool
        Whether to return an animated rather than static rendering.
    frames_per_second : float | None
        Positive output animation frame rate.
    save_path : str | Path | None
        Destination path for an exported animation.
    animation_options : AnimationOptions | None
        Frame rate, export, and pause controls.
    slider_options : SliderOptions | None
        Interactive slider visibility, placement, labeling, and initial frame.
    show_contour : bool
        Whether to draw the objective contour background in two dimensions.
    contour_resolution : int
        Number of grid samples per plotted design dimension.
    include_legend : bool
        Whether to add the legend entries of every stage panel.
    variable_names : tuple[str, ...] | None
        Optional labels for design variables.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    show_grid : bool | str
        Whether to display axes grid lines.
    number_of_rows : int | None
        Positive subplot-row count; derived from the pair count when omitted.
    number_of_columns : int | None
        Positive subplot-column count; derived from the pair count when omitted.
    style_options : ProgressStyleOptions | None
        Overrides for the contour and every swarm marker or velocity arrow.
    plot_options : PlotOptions | None
        Static grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult | AnimationController
        Static final-generation swarm panels, or a generation controller.

    Notes
    -----
    Project every unordered coordinate pair into one panel.
    Personal and global best positions provide the recorded attraction targets.
    Velocity arrows show the displacement information retained for that generation.
    The function draws saved decisions without rerunning particle swarm optimization.
    """

    return plot_population_progress(
        result,
        animate=animate,
        frames_per_second=frames_per_second,
        save_path=save_path,
        animation_options=animation_options,
        slider_options=slider_options,
        show_contour=show_contour,
        contour_resolution=contour_resolution,
        include_legend=include_legend,
        variable_names=variable_names,
        use_design_space_as_axis_limits=use_design_space_as_axis_limits,
        show_grid=show_grid,
        stage="particle_swarm",
        number_of_rows=number_of_rows,
        number_of_columns=number_of_columns,
        style_options=style_options,
        plot_options=plot_options,
    )
