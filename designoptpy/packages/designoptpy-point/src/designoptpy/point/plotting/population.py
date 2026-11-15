# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw population histories and the recorded decisions of population algorithms.

Static plots show final generations. Animation frames show successive retained generations.
Coordinate projections expose population movement. Stage plots also show the operators that produced
each generation.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure

from designoptpy.point.results import PopulationIteration, PopulationOptimizationResult

from .animation import (
    AnimationController,
    AnimationOptions,
    SliderOptions,
    plot_create_gif_video_slider,
)
from .base import (
    PlotOptions,
    PlotResult,
    PopulationStage,
    ProgressStyleOptions,
    _artist_options,
    _close_new_figures_on_error,
    _finalize_plot,
    _finite_limits,
    _objective_grid,
    _plot_contour,
    _population_iterations,
    _population_start,
    _set_design_axis_limits,
    _set_grid,
    _variable_names,
)
from .stages import FrameUpdate, _resolve_population_stage, _stage_panels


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
        The function applies ``current_population`` styles to the initial population and
        ``final_population`` to the final population. It applies ``objective_line`` styles to
        best-objective history. Caller labels override the defaults. Omitted styles retain
        Matplotlib's styles.

    Returns
    -------
    PlotResult
        Figure containing population-projection and best-objective axes.

    Notes
    -----
    For one variable, the function places initial and final populations on separate horizontal
    rows. Otherwise it projects the first two design coordinates.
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
    The function projects the first two coordinates of each retained population.
    It converts the millisecond interval to frames per second and disables the slider.
    It returns the underlying Matplotlib animation object.
    """

    if result.problem.bounds.dimension < 2:
        raise ValueError("population animation requires at least two dimensions.")
    if isinstance(interval, bool) or not isinstance(interval, (int, np.integer)) or interval < 1:
        raise ValueError("interval must be a positive integer.")
    frames = _population_iterations(result)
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
        The callback projects one retained generation onto the first two coordinates and updates
        the shared scatter. The record's iteration number can differ from its position in a
        sparse retained history. This callback stays nested because it owns this figure's
        scatter and selected frames.
        """
        population = frames[frame].population
        scatter.set_offsets(population[:, :2])
        axis.set_title(f"Iteration {frames[frame].iteration}")
        return (scatter,)

    controller = plot_create_gif_video_slider(
        figure,
        len(frames),
        update,
        animation_options=AnimationOptions(
            frames_per_second=1000.0 / interval, slider=SliderOptions(enabled=False)
        ),
    )
    return controller.animation


@_close_new_figures_on_error
def plot_population_progress(
    result: PopulationOptimizationResult,
    *,
    stage: PopulationStage = "none",
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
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
    """Plot or animate population movement, or the recorded stages of its algorithm.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result with initial population and ``PopulationIteration`` generation records.
    stage : PopulationStage
        Panels to draw for each generation:

        - ``"none"`` shows the current and next population in every ordered coordinate pair.
        - ``"differential_evolution"`` shows mutation selection, donor vectors,
          recombination, and survivor selection for each unordered pair.
          It requires ``DifferentialEvolutionIteration`` records.
        - ``"genetic_algorithm"`` shows parent selection, crossover, mutation, and
          survivor selection for each unordered pair. It requires ``GeneticIteration`` records.
        - ``"particle_swarm"`` shows the current and next swarm, personal and global best
          positions, and velocity arrows in one panel per unordered pair.
          It requires ``ParticleSwarmIteration`` records.
        - ``"auto"`` selects the algorithm stage from the record type, or ``"none"``.
    animate : bool
        Whether to return an animated rather than static rendering.
    animation_options : AnimationOptions | None
        Frame rate, slider, export, and pause controls when animated.
    show_contour : bool
        Whether to draw the objective contour background. Contours need two variables.
    contour_resolution : int
        Number of grid samples per plotted design dimension, at least two.
    include_legend : bool
        Whether to add a legend to every panel.
    variable_names : tuple[str, ...] | None
        Optional labels for design variables.
    use_design_space_as_axis_limits : bool
        Whether to use problem bounds instead of observed data to set axis limits.
    show_grid : bool | str
        Whether to display axes grid lines.
    number_of_rows : int | None
        Positive subplot-row count for the particle-swarm stage; derived from the pair count when
        omitted. Other stages reject it.
    number_of_columns : int | None
        Positive subplot-column count for the particle-swarm stage; derived from the pair count
        when omitted. Other stages reject it.
    style_options : ProgressStyleOptions | None
        Overrides for contours, current/next-population scatters, and every
        algorithm-stage artist.
    plot_options : PlotOptions | None
        Static grid, title, figure-size, save, and close controls.
        A folder ``save_path`` receives ``population_progress.png`` or ``<stage>_progress.png``.

    Returns
    -------
    PlotResult | AnimationController
        Static panels of the last retained generation, or a generation controller.

    Notes
    -----
    Each frame compares the saved starting population with the population produced by that
    generation. Sparse histories require enough evidence to identify the starting population.
    The plot draws saved decisions; it does not rerun the algorithm.

    The generic view uses every ordered coordinate pair, so swapped axes receive separate panels.

    Differential evolution: saved donor indices and vectors show mutation. Binomial crossover
    takes each trial coordinate from the donor or from the target. The recombination panel
    draws each target, its donor, and its saved trial vector, joined by a line from target to
    trial. The saved coordinate mask and forced coordinates hold the per-coordinate decisions.
    Survivor decisions distinguish retained targets from accepted or rejected trials.

    Genetic algorithm: saved parent indices show selection. Offspring show crossover and mutation.
    Survivor evidence identifies which original and mutated candidates remain in the next
    population.

    Particle swarm: personal and global best positions provide the recorded attraction targets.
    Velocity arrows show the displacement information retained for that generation.

    When no generation records exist, or the problem has one variable, the function returns a
    static initial and final population plot from ``plot_population``. That fallback uses
    ``current_population`` styles for initial markers and ``final_population`` styles for final
    markers. Backgrounds prefer the saved
    ``result.merit_function`` and otherwise evaluate the problem objective. A merit value combines
    objectives into one scalar and applies the saved constraint penalty policy. See
    :class:`~designoptpy.point.results.OptimizationResult` for the ``evaluation_options`` contract.
    Recorded scalar histories follow the method's evaluation policy at the full recorded designs.
    Background evaluations can call user callbacks again; they do not alter completed solver counts.
    """

    if result.problem.bounds.dimension < 2 and animate:
        raise ValueError("animated population progress requires at least two variables.")
    frames = _population_iterations(result)
    if result.problem.bounds.dimension < 2 or not frames:
        return _finalize_plot(
            plot_population(result, style_options=style_options),
            plot_options,
            "population_progress.png",
        )
    resolved_stage = _resolve_population_stage(stage, frames)
    names = _variable_names(result.problem.bounds.dimension, variable_names)
    styles = style_options or ProgressStyleOptions()
    if resolved_stage == "none":
        figure, axes, update = _current_next_panels(
            result,
            frames,
            names,
            styles,
            show_contour=show_contour,
            contour_resolution=contour_resolution,
            include_legend=include_legend,
            use_design_space_as_axis_limits=use_design_space_as_axis_limits,
            show_grid=show_grid,
        )
        default_filename = "population_progress.png"
    else:
        figure, axes, update = _stage_panels(
            result,
            frames,
            resolved_stage,
            names,
            styles,
            show_contour=show_contour,
            contour_resolution=contour_resolution,
            include_legend=include_legend,
            use_design_space_as_axis_limits=use_design_space_as_axis_limits,
            show_grid=show_grid,
            number_of_rows=number_of_rows,
            number_of_columns=number_of_columns,
        )
        default_filename = f"{resolved_stage}_progress.png"
    if animate:
        return plot_create_gif_video_slider(
            figure, len(frames), update, animation_options=animation_options
        )
    update(len(frames) - 1)
    return _finalize_plot(PlotResult(figure, axes), plot_options, default_filename)


def _current_next_panels(
    result: PopulationOptimizationResult,
    frames: Sequence[PopulationIteration],
    names: tuple[str, ...],
    styles: ProgressStyleOptions,
    *,
    show_contour: bool,
    contour_resolution: int,
    include_legend: bool,
    use_design_space_as_axis_limits: bool,
    show_grid: bool | str,
) -> tuple[Figure, tuple[Axes, ...], FrameUpdate]:
    """Create current and next population panels for every ordered coordinate pair.

    An ``n``-variable problem gets an ``n``-by-``(n - 1)`` grid. Row ``i`` uses coordinate ``i`` as
    its y axis. The returned callback shows one generation's starting and resulting populations.
    A two-variable problem evaluates its contour grid once: the second panel swaps the axes, so it
    shows the transposed grid of the first panel.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result with at least two design variables and retained generation records.
    frames : Sequence[PopulationIteration]
        Retained generation records, in history order.
    names : tuple[str, ...]
        One axis label per design variable.
    styles : ProgressStyleOptions
        Population marker and contour styles.
    show_contour : bool
        True draws objective contours. Contours apply only to two-variable problems.
    contour_resolution : int
        Number of contour grid positions per coordinate, at least two.
    include_legend : bool
        True adds a legend.
    use_design_space_as_axis_limits : bool
        True uses the bounds as axis limits; False uses the observed populations.
    show_grid : bool | str
        Grid switch, or ``"minor"`` for major and minor grid lines.

    Returns
    -------
    tuple[Figure, tuple[Axes, ...], FrameUpdate]
        Figure, panel axes in row order, and the frame callback.
    """
    dimension = result.problem.bounds.dimension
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
    contour_grids: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if show_contour and dimension == 2:
        # The two panels (row, column) = (0, 1) and (1, 0) show the same grid with swapped axes.
        # Swapping the axes transposes every grid array, so one evaluation serves both panels.
        x_grid, y_grid, objective_grid, _ = _objective_grid(
            result, 1, 0, resolution=contour_resolution, use_design_space_limits=True
        )
        contour_grids[(0, 1)] = (x_grid, y_grid, objective_grid)
        contour_grids[(1, 0)] = (y_grid.T, x_grid.T, objective_grid.T)
    observed: np.ndarray | None = None
    if not use_design_space_as_axis_limits:
        # Data limits come from every observed population; the stack is the same for each panel.
        observed = np.vstack((result.initial_population, *(item.population for item in frames)))
    for axis, (row, column) in zip(axes, pairs, strict=True):
        if (row, column) in contour_grids:
            x_grid, y_grid, objective_grid = contour_grids[(row, column)]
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
            assert observed is not None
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
        The callback compares the saved starting population with the generation's selected
        population and applies that same transition to every coordinate projection. This
        callback stays nested because it shares projection artists and coordinate pairs.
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

    return figure, axes, update
