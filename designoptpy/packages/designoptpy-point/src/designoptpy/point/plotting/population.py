# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw population histories and the recorded decisions of population algorithms.

Static plots show final generations. Animation frames show successive retained generations.
Coordinate projections expose population movement. Stage plots also show the operators that produced
each generation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from designoptpy.core.plotting.style import NEUTRAL_COLOR, FigureColumn, column_layout, item_color
from designoptpy.point.results import PopulationIteration, PopulationOptimizationResult

from .animation import (
    AnimationController,
    AnimationOptions,
    SliderOptions,
    plot_create_gif_video_slider,
)
from .base import (
    DENSE_POINTS,
    PlotOptions,
    PlotResult,
    PopulationStage,
    ProgressStyleOptions,
    _artist_options,
    _close_new_figures_on_error,
    _figure_context,
    _finalize_plot,
    _finish_owned_figure,
    _finite_limits,
    _iteration_axis,
    _legend_above,
    _log_if_wide,
    _objective_grid,
    _plot_objective_contour,
    _population_iterations,
    _population_start,
    _set_design_axis_limits,
    _set_grid,
    _sync_legend_entries,
    _variable_names,
)
from .stages import (
    _STAGE_NAMES,
    HIGHLIGHT_GID,
    FrameUpdate,
    _filled,
    _fit_stack_footnote,
    _marker_area,
    _member,
    _resolve_population_stage,
    _set_stage_title,
    _stage_panels,
)

MAX_MATRIX_VARIABLES = 6
"""Largest number of design variables in the generic population scatterplot matrix."""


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
    rows. Otherwise it projects the first two design coordinates; above two variables, the legend
    note names the two shown variables and the variable count. Initial members are
    open grey circles, final members blue filled circles, and an open dark diamond around the
    returned best design, so the final members under it stay visible.
    The second panel draws the best objective value as steps over the recorded iteration
    numbers, because it changes only when a generation finds a better design. A positive history
    that spans more than two decades uses a logarithmic axis.
    """

    dimension = result.problem.bounds.dimension
    styles = style_options or ProgressStyleOptions()
    size = _marker_area(result)
    names = _variable_names(dimension, None)
    initial_options = _artist_options(
        {**_member(0.8 * size), "label": "initial population", "clip_on": False},
        styles.current_population,
    )
    final_options = _artist_options(
        {
            **_filled("o", 0.8 * size, item_color(0)),
            "label": "final population",
            "zorder": 3.0,
            # Members on a bound stay whole markers.
            "clip_on": False,
        },
        styles.final_population,
    )
    iterations = np.asarray([0, *[item.iteration for item in result.history]])
    dense = iterations.size > DENSE_POINTS
    with _figure_context(True):
        figure, axes_array = plt.subplots(1, 2, figsize=(9.4, 4.3))
        axes = tuple(np.asarray(axes_array).reshape(-1))
        if dimension == 1:
            axes[0].scatter(
                result.initial_population[:, 0],
                np.zeros(result.initial_population.shape[0]),
                **initial_options,
            )
            axes[0].scatter(
                result.final_population[:, 0],
                np.ones(result.final_population.shape[0]),
                **final_options,
            )
            axes[0].set_yticks([0.0, 1.0], ["initial", "final"])
            axes[0].set_ylim(-0.5, 1.5)
            axes[0].set_xlabel(names[0])
        else:
            axes[0].scatter(
                result.initial_population[:, 0], result.initial_population[:, 1], **initial_options
            )
            axes[0].scatter(
                result.final_population[:, 0], result.final_population[:, 1], **final_options
            )
            axes[0].set_xlabel(names[0])
            axes[0].set_ylabel(names[1])
            _set_design_axis_limits(axes[0], result, 0, 1)
        best = np.asarray(result.point, dtype=np.float64).reshape(-1)
        axes[0].plot(
            best[:1],
            best[1:2] if dimension > 1 else [1.0],
            linestyle="None",
            marker="D",
            markersize=10.0,
            markerfacecolor="none",
            markeredgecolor=NEUTRAL_COLOR,
            markeredgewidth=1.6,
            zorder=4.0,
            clip_on=False,
            in_layout=False,
            label="best design",
        )
        # The projection hides the other variables; the legend note says which two it shows.
        _legend_above(
            axes[0],
            title=f"projection on {names[0]} and {names[1]} of {dimension} variables"
            if dimension > 2
            else None,
            heading=False,
        )
        axes[1].plot(
            iterations,
            result.objective_history,
            **_artist_options(
                {
                    "color": item_color(0),
                    "drawstyle": "steps-post",
                    "linewidth": 1.1 if dense else 1.5,
                    "marker": "None" if dense else "o",
                    "markersize": 4.0,
                    "label": "best objective",
                },
                styles.objective_line,
            ),
        )
        _log_if_wide(axes[1], result.objective_history)
        axes[1].set_ylabel("best objective")
        _iteration_axis(axes[1])
    _finish_owned_figure(figure)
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
    names = _variable_names(result.problem.bounds.dimension, None)
    context = _figure_context(True)
    with context:
        figure, axis = plt.subplots()
        scatter = axis.scatter([], [], **_filled("o", 0.8 * _marker_area(result), item_color(0)))
        observed = np.vstack((result.initial_population, *[item.population for item in frames]))
        for coordinate, setter in ((0, axis.set_xlim), (1, axis.set_ylim)):
            low, high = _finite_limits(
                float(np.min(observed[:, coordinate])), float(np.max(observed[:, coordinate]))
            )
            lower = result.problem.bounds.lower[coordinate]
            upper = result.problem.bounds.upper[coordinate]
            setter(lower if np.isfinite(lower) else low, upper if np.isfinite(upper) else high)
        axis.set_xlabel(names[0])
        axis.set_ylabel(names[1])
        axis.set_title("iteration", loc="left")
    _finish_owned_figure(figure)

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
        axis.set_title(
            f"iteration {frames[frame].iteration}, population size {population.shape[0]}",
            loc="left",
        )
        return (scatter,)

    with _figure_context(True):
        controller = plot_create_gif_video_slider(
            figure,
            len(frames),
            update,
            animation_options=AnimationOptions(
                frames_per_second=1000.0 / interval, slider=SliderOptions(enabled=False)
            ),
        )
    return controller.animation


def _one_column_slider(
    figure: Figure, frame_count: int, animation_options: AnimationOptions | None
) -> AnimationOptions:
    """Fit a one-column stage animation to its frame slider.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        One-column stage figure before the animation adds its slider; its height grows here.
    frame_count : int
        Number of animation frames; one frame gets no slider.
    animation_options : AnimationOptions or None
        Caller animation options; None uses the defaults.

    Returns
    -------
    AnimationOptions
        The options to pass on. With the default slider rectangle, the slider starts at 0.16
        instead of 0.1 of the figure width (its right end stays at 0.9), so the label
        ``"frame"`` stays inside the 3.4-inch figure. A caller rectangle is kept.

    Notes
    -----
    The slider takes a band of ``bottom + height + 0.04`` of the figure height below the
    panels. The figure grows by that band, ``height / (1 - band)``, so the panels keep the
    height of the static figure instead of giving it to the slider, and the frames keep the
    room that their names and counts were placed for.
    """
    options = AnimationOptions() if animation_options is None else animation_options
    slider = options.slider
    if not slider.enabled or frame_count <= 1:
        return options
    default = SliderOptions()
    if (slider.left, slider.width) == (default.left, default.width):
        slider = replace(slider, left=0.16, width=0.74)
        options = replace(options, slider=slider)
    band = slider.bottom + slider.height + 0.04
    if band < 1.0:
        figure.set_figheight(figure.get_figheight() / (1.0 - band))
    return options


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
    selected_pairs: Sequence[tuple[int, int]] | None = None,
    column: FigureColumn = "full",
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

        - ``"none"`` shows the current and next population: one panel for two variables,
          otherwise every unordered coordinate pair once, in the lower triangle of a
          scatterplot matrix of the first six variables.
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
        when omitted. Other stages reject it. With ``column="single"``, a grid of more than two
        columns (also one that ``number_of_rows`` implies) raises ``ValueError``.
    selected_pairs : Sequence[tuple[int, int]] | None
        Zero-based coordinate pairs ``(across, up)`` that an algorithm-stage figure shows, in
        this order, instead of the first pairs. The sequence must be nonempty, and each pair
        must hold two different coordinates in ``[0, dimension)``. Each coordinate must be an
        ``int`` or a NumPy integer; a float such as ``0.7`` or a Boolean such as ``True``
        raises ``ValueError``, so no other pair is drawn silently. Repeated pairs are kept.
        One pair gives the differential-evolution and genetic-algorithm stages a two-by-two
        grid of large panels (stage order: left to right, then top to bottom), a layout for
        reports and teaching. The generic view (``stage="none"``) rejects it.
    column : {"full", "single"}
        Print width of an algorithm-stage figure. ``"full"`` (the default) sizes the figure
        for its panel grid, with 12-point text. ``"single"`` draws it 3.4 inches wide, the
        width of one column of a two-column paper, with 9-point text, so the text keeps its
        size in print. At one column, the panels form a grid of at most two columns: each
        pair of a staged figure takes a two-by-two grid of its four stages, below the stage
        legends, and particle-swarm panels take two columns. Without ``selected_pairs``, the
        figure shows four panels at most: the first pair of a staged figure, or the first four
        pairs of a particle-swarm figure; the title names how many pairs it shows. The
        generic view (``stage="none"``) and the fallback without generation records reject
        ``"single"``.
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

    The generic view of more than two variables shows every unordered coordinate pair once.
    A static figure zooms each variable whose shown designs span at most 15 percent of its
    axis range, and its title says so; an animation keeps the bounds, so frames stay
    comparable.
    Two variables give one panel, the first variable across. More variables give the lower
    triangle of a scatterplot matrix: the panel in row ``i`` and column ``j`` (``j <= i``,
    counted from zero) plots variable ``j + 1`` across and variable ``i + 2`` up, so each column
    shares one variable across and each row one variable up. Only the left column and the
    bottom row show axis labels. The upper triangle would repeat each panel with swapped axes,
    so it stays empty. Above six variables, the matrix shows the first six and the figure title
    says so. Open grey circles are the current population and blue filled
    circles the next population; large populations take smaller markers.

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

    Raises
    ------
    ValueError
        ``column`` is neither ``"full"`` nor ``"single"``, or ``"single"`` is requested for
        the generic view or the fallback without generation records. Other invalid options
        raise as documented with each option.
    """

    layout = column_layout(column)
    single_column_rejected = "column='single' applies to the algorithm-stage figures only."
    if result.problem.bounds.dimension < 2 and animate:
        raise ValueError("animated population progress requires at least two variables.")
    frames = _population_iterations(result)
    if result.problem.bounds.dimension < 2 or not frames:
        if column != "full":
            raise ValueError(single_column_rejected)
        return _finalize_plot(
            plot_population(result, style_options=style_options),
            plot_options,
            "population_progress.png",
        )
    resolved_stage = _resolve_population_stage(stage, frames)
    if resolved_stage == "none" and column != "full":
        raise ValueError(single_column_rejected)
    names = _variable_names(result.problem.bounds.dimension, variable_names)
    styles = style_options or ProgressStyleOptions()
    with _figure_context(True, column):
        figure, axes, update, default_filename = _progress_figure(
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
            selected_pairs=selected_pairs,
            column=column,
        )
        if animate:
            if column != "full":
                animation_options = _one_column_slider(figure, len(frames), animation_options)
            return plot_create_gif_video_slider(
                figure, len(frames), update, animation_options=animation_options
            )
        update(len(frames) - 1)
        # Entries of decisions without any design in this generation hide; a stage figure
        # without a stack count drops its footnote.
        _sync_legend_entries(figure, keep_slots=False)
        _fit_stack_footnote(figure)
        # Names beside rings are placed in the final panel geometry: one layout pass, then the
        # frame again.
        figure.draw_without_rendering()
        update(len(frames) - 1)
        _sync_legend_entries(figure, keep_slots=False)
        _zoom_to_designs(figure, axes)
        # The title is final here. A one-column figure breaks it into lines and grows by its
        # height before the layout pass, so the panels keep their size and take their final
        # place.
        _set_stage_title(figure, figure.get_suptitle(), layout, fit_height=True)
        # Names and counts are placed again in the zoomed panel geometry. The frame update
        # writes its own title, so the title with the zoom caption is restored.
        title = figure.get_suptitle()
        figure.draw_without_rendering()
        update(len(frames) - 1)
        _sync_legend_entries(figure, keep_slots=False)
        _fit_stack_footnote(figure)
        if title:
            figure.suptitle(title)
    return _finalize_plot(PlotResult(figure, axes), plot_options, default_filename)


def _edge_glyphs(
    axis: Axes,
    points: np.ndarray,
    x_window: tuple[float, float],
    y_window: tuple[float, float],
) -> None:
    """Mark designs outside a zoomed window with grey triangles on the nearest edge.

    Parameters
    ----------
    axis : Axes
        Zoomed panel.
    points : np.ndarray
        Marker positions outside the window, shape (n_points, 2).
    x_window, y_window : tuple[float, float]
        Shown limits of the panel.

    Returns
    -------
    None
        Each point is moved onto the window edge and drawn as a small grey triangle that
        points outward: left or right when x is outside, otherwise down or up. The glyph tells
        the direction of a design that the zoom leaves out; the figure title counts them.
    """
    if points.size == 0:
        return
    clamped = np.column_stack((np.clip(points[:, 0], *x_window), np.clip(points[:, 1], *y_window)))
    sides = (
        (points[:, 0] < x_window[0], "<"),
        (points[:, 0] > x_window[1], ">"),
        (
            (points[:, 0] >= x_window[0])
            & (points[:, 0] <= x_window[1])
            & (points[:, 1] < y_window[0]),
            "v",
        ),
        (
            (points[:, 0] >= x_window[0])
            & (points[:, 0] <= x_window[1])
            & (points[:, 1] > y_window[1]),
            "^",
        ),
    )
    for mask, marker in sides:
        if np.any(mask):
            axis.scatter(
                clamped[mask, 0],
                clamped[mask, 1],
                marker=marker,
                s=22.0,
                color=NEUTRAL_COLOR,
                linewidths=0.0,
                zorder=4.5,
                clip_on=False,
                in_layout=False,
            )


def _zoom_to_designs(figure: Figure, axes: Sequence[Axes]) -> None:
    """Zoom each variable whose shown designs fill a small part of its axis range.

    The function collects the shown marker positions of every panel by variable, through the
    axis labels. A variable whose central designs, between the 1 and 99 percent quantiles, span
    at most 15 percent of its axis range, and more than a hundred-thousandth of it, gets new
    limits around them (1.2 times that span, widened to keep every highlighted design),
    in every panel that shows it. Panels with equal
    scaling (particle swarm) are zoomed only when every variable qualifies, with one common
    window size, so they keep equal scaling and true velocity directions. The
    figure title then names the zoomed variables and the number of shown markers outside the
    new limits.

    Parameters
    ----------
    figure : Figure
        Static population figure, already drawn for its last frame.
    axes : Sequence[Axes]
        Its panels, labeled with one variable name per axis.

    Returns
    -------
    None
        The function changes the axis limits and the figure title in place.

    Notes
    -----
    A converged population sits in a tiny part of the design space, so on the full bounds
    every panel shows one dot. Zooming each variable, not each panel, keeps one scale per
    variable, so panels that share a variable stay comparable. The quantiles keep a few far
    outliers from blocking the zoom; such markers are clipped at the new limits, marked by grey
    triangles on the nearest edge (pointing outward), and counted in the title. A stage with
    more spread, such as many mutated candidates, keeps the full view, so the evidence of that
    operator stays visible. The title says so, because the zoomed limits are no longer the
    bounds.
    """
    values: dict[str, list[np.ndarray]] = {}
    highlighted: dict[str, list[np.ndarray]] = {}
    ranges: dict[str, tuple[float, float]] = {}
    for axis in axes:
        if not axis.axison:
            continue
        ranges.setdefault(axis.get_xlabel(), axis.get_xlim())
        ranges.setdefault(axis.get_ylabel(), axis.get_ylim())
        for collection in axis.collections:
            if isinstance(collection, PathCollection):
                offsets = np.asarray(collection.get_offsets(), dtype=np.float64).reshape(-1, 2)
                values.setdefault(axis.get_xlabel(), []).append(offsets[:, 0])
                values.setdefault(axis.get_ylabel(), []).append(offsets[:, 1])
                if collection.get_gid() == HIGHLIGHT_GID:
                    highlighted.setdefault(axis.get_xlabel(), []).append(offsets[:, 0])
                    highlighted.setdefault(axis.get_ylabel(), []).append(offsets[:, 1])
    zoomed: dict[str, tuple[float, float]] = {}
    for name, chunks in values.items():
        data = np.concatenate(chunks)
        data = data[np.isfinite(data)]
        low, high = ranges[name]
        span = high - low
        if data.size == 0 or not span > 0.0:
            continue
        central_low, central_high = (float(value) for value in np.quantile(data, [0.01, 0.99]))
        # The highlighted designs (rings with names) stay inside the window, so no name is
        # drawn beside a clipped design.
        traced = np.concatenate(highlighted.get(name, [np.empty(0)]))
        traced = traced[np.isfinite(traced)]
        if traced.size:
            central_low = min(central_low, float(traced.min()))
            central_high = max(central_high, float(traced.max()))
        if central_high - central_low > 0.15 * span:
            continue
        # A population collapsed to a point (spread below a hundred-thousandth of the range)
        # keeps the full view: a window that narrow would show one marker and hide the
        # operators that still reach far.
        if central_high - central_low < 1e-5 * span:
            continue
        half = 0.6 * (central_high - central_low)
        center = 0.5 * (central_low + central_high)
        zoomed[name] = (center - half, center + half)
    if not zoomed:
        return
    equal = [axis for axis in axes if axis.axison and axis.get_aspect() == 1.0]
    if equal:
        # Equal scaling shows true directions (particle velocities). It survives a zoom only
        # when every shown variable is zoomed, with one window size for all of them.
        if set(zoomed) != set(values):
            return
        common = max(0.5 * (high - low) for low, high in zoomed.values())
        zoomed = {
            name: (0.5 * (low + high) - common, 0.5 * (low + high) + common)
            for name, (low, high) in zoomed.items()
        }
    outside = 0
    for axis in axes:
        if not axis.axison:
            continue
        both = axis.get_xlabel() in zoomed and axis.get_ylabel() in zoomed
        if (axis.get_xlabel() in zoomed or axis.get_ylabel() in zoomed) and not (
            both and axis in equal
        ):
            # One zoomed and one full variable have unrelated scales: equal scaling ends.
            axis.set_aspect("auto")
        if axis.get_xlabel() in zoomed or axis.get_ylabel() in zoomed:
            x_window = zoomed.get(axis.get_xlabel(), axis.get_xlim())
            y_window = zoomed.get(axis.get_ylabel(), axis.get_ylim())
            beyond: list[np.ndarray] = []
            for collection in list(axis.collections):
                if isinstance(collection, PathCollection) and collection.get_visible():
                    # Markers outside the window are clipped at the axes; an edge glyph shows
                    # where each one lies.
                    collection.set_clip_on(True)
                    offsets = np.asarray(collection.get_offsets(), dtype=np.float64)
                    offsets = offsets.reshape(-1, 2)
                    mask = (
                        (offsets[:, 0] < x_window[0])
                        | (offsets[:, 0] > x_window[1])
                        | (offsets[:, 1] < y_window[0])
                        | (offsets[:, 1] > y_window[1])
                    )
                    outside += int(np.count_nonzero(mask))
                    beyond.append(offsets[mask])
            _edge_glyphs(
                axis, np.vstack(beyond) if beyond else np.empty((0, 2)), x_window, y_window
            )
        for name, coordinate_axis, set_limits in (
            (axis.get_xlabel(), axis.xaxis, axis.set_xlim),
            (axis.get_ylabel(), axis.yaxis, axis.set_ylim),
        ):
            if name in zoomed:
                set_limits(*zoomed[name])
                # Few ticks with full numbers: long numbers of a narrow window need room, and
                # an offset text (a power of ten) would collide with the legend above.
                coordinate_axis.set_major_locator(MaxNLocator(3))
                formatter = coordinate_axis.get_major_formatter()
                if isinstance(formatter, ScalarFormatter):
                    formatter.set_useOffset(False)
                    formatter.set_scientific(False)
    unequal = any(axis.axison and axis.get_aspect() != 1.0 for axis in equal)
    notes = [
        f"axes zoomed to the designs in {', '.join(sorted(zoomed))} (not the bounds)",
        f"{outside} markers outside the views in total (grey triangles at the edges)"
        if outside
        else "",
        "some panels not to scale" if unequal else "",
    ]
    figure.suptitle(f"{figure.get_suptitle()}\n" + ", ".join(note for note in notes if note))


def _progress_figure(
    result: PopulationOptimizationResult,
    frames: Sequence[PopulationIteration],
    resolved_stage: PopulationStage,
    names: tuple[str, ...],
    styles: ProgressStyleOptions,
    *,
    show_contour: bool,
    contour_resolution: int,
    include_legend: bool,
    use_design_space_as_axis_limits: bool,
    show_grid: bool | str,
    number_of_rows: int | None,
    number_of_columns: int | None,
    selected_pairs: Sequence[tuple[int, int]] | None = None,
    column: FigureColumn = "full",
) -> tuple[Figure, tuple[Axes, ...], FrameUpdate, str]:
    """Create the generic or algorithm-stage population figure and its frame callback.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result with at least two design variables and retained generation records.
    frames : Sequence[PopulationIteration]
        Retained generation records, in history order.
    resolved_stage : PopulationStage
        ``"none"`` or an algorithm stage, as resolved by ``_resolve_population_stage``.
    names : tuple[str, ...]
        One axis label per design variable.
    styles : ProgressStyleOptions
        Marker, line, arrow, and contour styles.
    show_contour : bool
        True draws objective contours behind two-variable panels.
    contour_resolution : int
        Number of contour grid positions per coordinate, at least two.
    include_legend : bool
        True adds legends.
    use_design_space_as_axis_limits : bool
        True uses the bounds as axis limits; False uses the observed populations.
    show_grid : bool | str
        Grid switch, or ``"minor"`` for major and minor grid lines.
    number_of_rows, number_of_columns : int | None
        Particle-swarm panel grid.
    selected_pairs : Sequence[tuple[int, int]] | None
        Coordinate pairs of an algorithm-stage figure, or None for the first pairs.
    column : {"full", "single"}
        Print width of an algorithm-stage figure; the generic view supports ``"full"`` only.
        Call the function inside ``_figure_context(True, column)``.

    Returns
    -------
    tuple[Figure, tuple[Axes, ...], FrameUpdate, str]
        Figure, panel axes, frame callback, and the default file name.
    """
    if resolved_stage == "none":
        if selected_pairs is not None:
            raise ValueError("selected_pairs applies to the algorithm-stage figures only.")
        if column != "full":
            raise ValueError("column='single' applies to the algorithm-stage figures only.")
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
            selected_pairs=selected_pairs,
            column=column,
        )
        default_filename = f"{resolved_stage}_progress.png"
    _finish_owned_figure(figure)
    return figure, axes, update, default_filename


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
    """Create current and next population panels for every unordered coordinate pair.

    Two variables give one panel, the first variable across. Otherwise the panels form the
    lower triangle of a scatterplot matrix of the first :data:`MAX_MATRIX_VARIABLES` variables:
    the cell in row ``i`` and column ``j`` (``j <= i``) plots coordinate ``j`` across and
    coordinate ``i + 1`` up. Every panel keeps its axis labels, but only the left column and
    the bottom row show them. The returned callback shows one generation's starting and
    resulting populations.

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
        Figure, panel axes in row order without the empty upper-triangle cells, and the frame
        callback.
    """
    full_dimension = result.problem.bounds.dimension
    dimension = min(full_dimension, MAX_MATRIX_VARIABLES)
    shown = (
        "" if dimension == full_dimension else f", first {dimension} of {full_dimension} variables"
    )
    # Each pair (row, column) plots variable ``column`` across and variable ``row`` up, with
    # column < row: the swapped panel would repeat the same designs.
    pairs = tuple((row, column) for row in range(1, dimension) for column in range(row))
    if dimension == 2:
        figure, axis = plt.subplots(figsize=(5.6, 5.0))
        axes = (axis,)
    else:
        cell = 2.6
        cells = dimension - 1
        figure, axes_array = plt.subplots(
            cells,
            cells,
            figsize=(cell * cells + 0.6, cell * cells + 1.0),
            squeeze=False,
        )
        grid = np.asarray(axes_array, dtype=object)
        for row in range(cells):
            for column in range(row + 1, cells):
                grid[row, column].set_axis_off()
        axes = tuple(grid[row - 1, column] for row, column in pairs)
    size = _marker_area(result)
    # The record type names the method; a generic population record keeps the generic name.
    method = _STAGE_NAMES.get(str(_resolve_population_stage("auto", frames)), "Population")
    current_artists: list[PathCollection] = []
    next_artists: list[PathCollection] = []
    contour_grids: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if show_contour and dimension == 2:
        x_grid, y_grid, objective_grid, _ = _objective_grid(
            result, 0, 1, resolution=contour_resolution, use_design_space_limits=True
        )
        contour_grids[(1, 0)] = (x_grid, y_grid, objective_grid)
    observed: np.ndarray | None = None
    if not use_design_space_as_axis_limits:
        # Data limits come from every observed population; the stack is the same for each panel.
        observed = np.vstack((result.initial_population, *(item.population for item in frames)))
    for axis, (row, column) in zip(axes, pairs, strict=True):
        if (row, column) in contour_grids:
            x_grid, y_grid, objective_grid = contour_grids[(row, column)]
            _plot_objective_contour(
                axis,
                x_grid,
                y_grid,
                objective_grid,
                levels=6,
                options=styles.contour,
                light=True,
            )
        current_artists.append(
            axis.scatter(
                [],
                [],
                label="current population",
                **_stage_options(_member(size), styles.current_population),
            )
        )
        next_artists.append(
            axis.scatter(
                [],
                [],
                label="next population",
                **_stage_options(
                    {**_filled("o", 0.8 * size, item_color(0)), "zorder": 3.0},
                    styles.next_population,
                ),
            )
        )
        axis.set_xlabel(names[column])
        axis.set_ylabel(names[row])
        if dimension > 2:
            # Inner panels share the labels and tick labels of the outer row and column: each
            # column plots one variable across and each row one variable up, with equal limits.
            bottom = row == dimension - 1
            left = column == 0
            axis.xaxis.label.set_visible(bottom)
            axis.yaxis.label.set_visible(left)
            axis.tick_params(labelbottom=bottom, labelleft=left)
        if use_design_space_as_axis_limits:
            _set_design_axis_limits(axis, result, column, row)
        else:
            assert observed is not None
            axis.update_datalim(observed[:, [column, row]])
            axis.autoscale_view()
        _set_grid(axis, show_grid)
    if include_legend:
        _legend_above(axes[0], [current_artists[0], next_artists[0]], max_columns=1)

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
        for current_artist, next_artist, (row, column) in zip(
            current_artists, next_artists, pairs, strict=True
        ):
            current_artist.set_offsets(current[:, [column, row]])
            next_artist.set_offsets(following[:, [column, row]])
            updated.extend((current_artist, next_artist))
        figure.suptitle(
            f"{method}, iteration {frames[frame].iteration}, "
            f"population size {following.shape[0]}{shown}"
        )
        return tuple(updated)

    return figure, axes, update


def _stage_options(
    defaults: dict[str, Any], override: Mapping[str, object] | None
) -> dict[str, Any]:
    """Merge population marker defaults with caller options.

    Parameters
    ----------
    defaults : dict[str, Any]
        Default scatter options; Matplotlib defines their mixed value types.
    override : Mapping[str, object] | None
        Caller scatter options; a caller ``color`` replaces the default face and edge colors.

    Returns
    -------
    dict[str, Any]
        Merged scatter options.
    """
    # Members on a bound stay whole markers; see _set_marker_offsets for empty sets.
    merged: dict[str, Any] = {"clip_on": False, "in_layout": False, **defaults}
    if override and ("color" in override or "c" in override):
        for key in ("facecolors", "edgecolors"):
            merged.pop(key, None)
    merged.update(dict(override or {}))
    return merged
