# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw population histories and the recorded decisions of population algorithms.

The plots draw the saved decisions of a run; they never rerun the algorithm. Each frame
compares the starting population of one retained generation with the population that the
generation produced. A sparse history needs enough evidence to identify each starting
population.

Projections. A panel shows two design coordinates of every member: a coordinate projection.
Designs that differ only in the other coordinates fall on one point. The generic view shows
each unordered coordinate pair once, in the lower triangle of a scatterplot matrix, because
the upper triangle would repeat each panel with swapped axes. Each matrix column shares one
variable across and each row one variable up, so the left column and the bottom row carry the
axis labels of all panels.

Zoom. A converged population fills a tiny part of the design space, so on the full bounds
every panel shows one dot. A static figure therefore zooms each variable whose designs fill a
small part of its axis range. It zooms by variable, not by panel, so panels that share a
variable keep one scale. The central designs set the window, so a few far outliers of a large
population do not block the zoom; such markers are clipped, marked by small triangles on the
nearest edge in the color of their marker, and counted in the footnote. A variable whose
designs have collapsed to a point keeps the full view, so operators that still reach far stay
visible. Panels with equal scaling keep true arrow directions, so they zoom only when every
shown variable zooms. The stages of
one coordinate pair then zoom on their own, so the parents and children of a converged genetic
algorithm fill their panels; there, the candidates of other couples do not count, because far
mutated candidates would hide the decision of the highlighted couple in one glyph. A figure of
several pairs keeps one window per variable, so the highlighted design keeps its place along a
row. An animation keeps the bounds, so its frames stay comparable.

:mod:`designoptpy.point.plotting.stages` explains the algorithm-stage views. Objective
backgrounds are the landscapes of :mod:`designoptpy.point.plotting.base`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.contour import ContourSet
from matplotlib.figure import Figure
from matplotlib.ticker import Locator, MultipleLocator, ScalarFormatter
from matplotlib.transforms import Bbox

from designoptpy.core.choices import parse_choice
from designoptpy.core.plotting.figures import (
    ExactDecimalFormatter,
    ItemCount,
    set_omission_note,
    tick_locator,
)
from designoptpy.core.plotting.style import (
    COLUMN_LAYOUTS,
    NEUTRAL_COLOR,
    NOTE_LINE_SPACING,
    FigureColumn,
    figure_size,
    item_color,
    nearest_shape_size,
    text_size,
)
from designoptpy.point.results import PopulationIteration, PopulationOptimizationResult

from .animation import (
    AnimationController,
    AnimationOptions,
    SliderOptions,
    plot_create_gif_video_slider,
)
from .base import (
    DEFAULT_MAX_LANDSCAPE_EVALUATIONS,
    DENSE_POINTS,
    DESIGN_MARGIN,
    LandscapeGrid,
    PlotOptions,
    PlotResult,
    PopulationStage,
    ProgressStyleOptions,
    _artist_options,
    _check_landscape_budget,
    _close_new_figures_on_error,
    _design_limits,
    _figure_context,
    _finalize_plot,
    _finish_owned_figure,
    _finite_limits,
    _iteration_axis,
    _landscape_settings,
    _LandscapeSettings,
    _legend_above,
    _log_if_wide,
    _objective_grid,
    _plot_objective_contour,
    _population_iterations,
    _population_start,
    _set_design_axis_limits,
    _set_grid,
    _sync_legend_entries,
    _unavailable_symbols,
    _variable_names,
)
from .stages import (
    _CANDIDATES,
    _FOOTNOTE_LINES,
    _STAGE_NAMES,
    _UNTITLED_HEIGHTS,
    HIGHLIGHT_GID,
    ONE_BAND_NOTE,
    STACK_FOOTNOTE_GID,
    STACK_TOLERANCE,
    TITLE_LINES,
    FrameUpdate,
    _add_footnote,
    _contour_note,
    _filled,
    _fit_stack_footnote,
    _marker_area,
    _member,
    _move_crowded_names,
    _resolve_population_stage,
    _set_stage_title,
    _stage_height,
    _stage_panels,
    _style_size,
    _title_height,
)

ZOOM_SPAN = 1.0 / 3.0
"""Largest spread of the central designs at which a variable zooms, as a fraction of its axis range.

A third keeps a population that spreads over a fair part of the bounds in the full view, and
zooms a swarm or a converged population that would otherwise fill a small corner of each panel.
"""

LAYOUT_PASSES = 4
"""Largest number of name placements of a static stage figure.

The layout can move the panels after a placement, because a frame changes the footnote and the
legend. The names are placed again until the panels stay in place, or this many times.
"""

MAX_MATRIX_VARIABLES = 6
"""Default number of design variables in the generic population scatterplot matrix (the matrix cap).

The generic view shows the first ``MAX_MATRIX_VARIABLES`` variables unless ``selected_variables``
of :func:`plot_population_progress` chooses others, without an upper limit.
"""


@_close_new_figures_on_error
def plot_population(
    result: PopulationOptimizationResult,
    *,
    style_options: ProgressStyleOptions | None = None,
) -> PlotResult:
    """Plot the initial and final populations beside the best-objective history.

    For one variable, the initial and final populations lie on two horizontal rows over the
    bounds, each labeled with its population size, and the second panel takes the larger width.
    Otherwise the first panel projects the first two design coordinates; above two variables, the
    legend names them. Initial members are open grey circles and final members blue filled
    circles. An open dark diamond, larger than the markers, marks the returned best design; a note
    counts the final members on it. The title names the method, the last iteration, and the
    population size. The second panel draws the best objective as
    steps over the recorded iteration numbers, because it changes only when a generation finds a
    better design. Its axis is logarithmic when its positive values span more than two decades.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Population result.
    style_options : ProgressStyleOptions | None
        ``current_population`` styles the initial members, ``final_population`` the final
        members, and ``objective_line`` the history. Caller options replace the defaults.

    Returns
    -------
    PlotResult
        The figure and its two axes: population projection, then best objective. An omission
        note below the panels counts the best-objective records without a finite value and the
        population members without finite projected coordinates
        (:func:`~designoptpy.core.plotting.figures.set_omission_note`).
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
    frames = _population_iterations(result)
    # The record type names the method; a result without generation records keeps the generic
    # name.
    method = _STAGE_NAMES.get(
        str(_resolve_population_stage("auto", frames)) if frames else "none", "Population"
    )
    best = np.asarray(result.point, dtype=np.float64).reshape(-1)
    with _figure_context(True):
        figure, axes_array = plt.subplots(
            1,
            2,
            figsize=figure_size("double_landscape"),
            # The strip of one variable needs little width; the history takes the rest.
            gridspec_kw={"width_ratios": (1.0, 1.5)} if dimension == 1 else None,
        )
        axes = tuple(np.asarray(axes_array).reshape(-1))
        figure.suptitle(
            f"{method}, iteration {result.n_iterations}, "
            f"population size {result.final_population.shape[0]}"
        )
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
            axes[0].set_yticks(
                [0.0, 1.0],
                [
                    f"initial\n{result.initial_population.shape[0]} members",
                    f"final\n{result.final_population.shape[0]} members",
                ],
            )
            axes[0].set_ylim(-0.5, 1.5)
            axes[0].set_xlabel(names[0])
            # The strip spans the bounds, as the projections of more variables do.
            low, high = _design_limits(result, 0)
            margin = DESIGN_MARGIN * (high - low)
            axes[0].set_xlim(low - margin, high + margin)
            # Final members on the best design hide under the diamond; a note counts them,
            # within the stack tolerance of the stage figures.
            final = result.final_population[:, 0]
            on_best = int(
                np.count_nonzero(np.abs(final - best[0]) <= STACK_TOLERANCE * (high - low))
            )
            if on_best > 1:
                axes[0].annotate(
                    f"{on_best} final members here",
                    xy=(float(best[0]), 1.0),
                    xytext=(0.0, -16.0),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=text_size("text"),
                    color=NEUTRAL_COLOR,
                )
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
        axes[0].plot(
            best[:1],
            best[1:2] if dimension > 1 else [1.0],
            linestyle="None",
            marker="D",
            markersize=13.0,
            markerfacecolor="none",
            markeredgecolor=NEUTRAL_COLOR,
            markeredgewidth=1.4,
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
        # A barrier merit can be +inf and a denied evaluation NaN; such a record has no step.
        # The logarithmic axis needs positive values only, so it omits no finite record.
        projected = slice(0, min(dimension, 2))
        members = np.vstack((result.initial_population, result.final_population))[:, projected]
        set_omission_note(
            figure,
            [
                ItemCount.of("records", ~np.isfinite(result.objective_history)),
                ItemCount.of("population members", ~np.isfinite(members).all(axis=1)),
            ],
        )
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
        Population result of at least two design variables, with retained generation records.
    interval : int
        Positive delay between frames, in milliseconds.

    Returns
    -------
    FuncAnimation
        Matplotlib animation without a frame slider, for saving and replaying.

    Raises
    ------
    ValueError
        The problem has fewer than two variables, ``interval`` is not a positive integer, or the
        result has no retained generation records.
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
        """Show the population of frame ``frame``, titled with its recorded iteration number."""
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


def _stage_slider(
    figure: Figure, frame_count: int, animation_options: AnimationOptions | None, full: bool
) -> AnimationOptions:
    """Fit a stage animation to its footnote and its frame slider.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Stage figure before the animation adds its slider; its height changes here.
    frame_count : int
        Number of animation frames; one frame gets no slider.
    animation_options : AnimationOptions or None
        Caller animation options; None uses the defaults.
    full : bool
        Whether the figure has the full print width.

    Returns
    -------
    AnimationOptions
        The options to pass on. At one column, a slider with the default rectangle starts at
        0.16 of the figure width and ends at 0.9, so the label ``"frame"`` stays inside the
        figure. A caller rectangle is kept.

    Notes
    -----
    The frames keep one figure size, so a full-width figure takes the notes that the footnote
    gained after the figure was made and a title of ``TITLE_LINES`` lines. The slider takes a
    band of ``bottom + height + 0.04`` of the figure height below the panels. A figure that
    keeps the height of its content (one column, or a staged figure) grows to the tall-figure
    shape of ``height / (1 - band)`` (:func:`~designoptpy.core.plotting.style.nearest_shape_size`),
    so the panels keep about the height of the static figure and the room that their names and
    counts were placed for.
    """
    options = AnimationOptions() if animation_options is None else animation_options
    limited = True
    if full and figure in _UNTITLED_HEIGHTS:
        untitled, limited = _UNTITLED_HEIGHTS[figure]
        title = _title_height(TITLE_LINES, _style_size("figure.titlesize"))
        figure.set_figheight(_stage_height(figure.get_figwidth(), untitled + title, limited))
    slider = options.slider
    if not slider.enabled or frame_count <= 1:
        return options
    default = SliderOptions()
    if not full and (slider.left, slider.width) == (default.left, default.width):
        slider = replace(slider, left=0.16, width=0.74)
        options = replace(options, slider=slider)
    if full and limited:
        return options
    band = slider.bottom + slider.height + 0.04
    if band < 1.0:
        grown = figure.get_figheight() / (1.0 - band)
        figure.set_figheight(
            nearest_shape_size(figure.get_figwidth(), grown, minimum_height=grown)[1]
        )
    return options


@_close_new_figures_on_error
def plot_population_progress(
    result: PopulationOptimizationResult,
    *,
    stage: PopulationStage = "none",
    animate: bool | None = None,
    animation_options: AnimationOptions | None = None,
    show_contour: bool = True,
    contour_resolution: int = 100,
    max_landscape_evaluations: int | None = DEFAULT_MAX_LANDSCAPE_EVALUATIONS,
    landscape_batch_size: int | None = None,
    landscape_grid: LandscapeGrid | None = None,
    include_legend: bool = True,
    variable_names: tuple[str, ...] | None = None,
    use_design_space_as_axis_limits: bool = True,
    show_grid: bool | str = True,
    number_of_rows: int | None = None,
    number_of_columns: int | None = None,
    selected_pairs: Sequence[tuple[int, int]] | None = None,
    selected_variables: Sequence[int] | None = None,
    column: FigureColumn = "full",
    style_options: ProgressStyleOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot or animate population movement, or the recorded stages of the population algorithm.

    Each frame shows one retained generation. The generic view (``stage="none"``) draws the
    current population as open grey circles and the next population as blue filled circles;
    large populations take smaller markers. Two variables give one panel, the first variable
    across. More variables give the lower triangle of a scatterplot matrix (see the module
    docstring). A static figure zooms variables whose designs fill a small part of their axis
    range, and its footnote says so. Without retained generation records, or for one variable, a
    static call returns the figure of :func:`plot_population`.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Population result.
    stage : PopulationStage
        Stage panels count stacks with at least three designs and at least 5% of the counted rows.

        - ``"none"``: the generic view.
        - ``"differential_evolution"``: donor selection, donor vectors, recombination, and
          survivor selection for each pair. It requires ``DifferentialEvolutionIteration``
          records. The title gives the source of each highlighted trial coordinate.
        - ``"genetic_algorithm"``: parent selection, crossover, mutation, and survivor selection
          for each pair. It requires ``GeneticIteration`` records.
        - ``"particle_swarm"``: the current and next swarm, the personal and global best
          positions, and the velocity arrows, in one panel per pair. It requires
          ``ParticleSwarmIteration`` records.
        - ``"auto"``: the algorithm stage of the record type, or ``"none"``.
    animate : bool or None
        None animates unless you supply only ``plot_options``. False gives a static plot.
        One variable or no recorded generations gives a static view by default.
        True returns an animation; False draws the last retained generation.
    animation_options : AnimationOptions | None
        Frame rate, slider, export, and pause controls of an animation.
    show_contour : bool
        True draws the objective landscape behind the panels of a two-variable problem.
    contour_resolution : int
        Grid points per plotted coordinate, at least 2. A ``landscape_grid`` replaces it.
    max_landscape_evaluations : int | None
        Largest number of landscape grid points, nonnegative, checked before any callback:
        ``contour_resolution**2`` for each distinct ordered coordinate pair with a contour
        (``(0, 1)`` and ``(1, 0)`` are two grids), or the points of ``landscape_grid``. None
        removes the cap.
    landscape_batch_size : int | None
        Largest number of grid rows per callback call, positive. The values do not depend on it.
        None evaluates each grid in one call.
    landscape_grid : LandscapeGrid | None
        Prepared landscape of coordinates ``(0, 1)`` with values, from
        :func:`objective_landscape`, drawn instead of evaluating the objective. A panel with
        variable 1 across uses its transpose. It requires a two-variable problem. None evaluates
        the grids.
    include_legend : bool
        True adds the legends.
    variable_names : tuple[str, ...] | None
        One label per design variable; None gives ``$x_{1}$``, ``$x_{2}$``, and so on.
    use_design_space_as_axis_limits : bool
        True uses the bounds as axis limits; False uses the observed populations.
    show_grid : bool | str
        True shows the major grid, False hides it, and ``"minor"`` also shows minor grid lines.
    number_of_rows, number_of_columns : int | None
        Positive panel grid of the particle-swarm stage; None derives it from the pair count.
        Other stages reject them. With ``column="single"``, a grid of more than two columns
        raises ``ValueError``.
    selected_pairs : Sequence[tuple[int, int]] | None
        Zero-based coordinate pairs ``(across, up)`` that an algorithm-stage figure shows, in
        this order, instead of the first pairs. The sequence is nonempty. Each pair holds two
        different coordinates in ``[0, dimension)``, each an ``int`` or a NumPy integer; a float
        such as ``0.7`` or a Boolean raises ``ValueError``, so no other pair is drawn silently.
        Repeated pairs are kept. One pair gives the differential-evolution and genetic-algorithm
        stages a two-by-two grid of large panels (stages left to right, then top to bottom). The
        generic view rejects it.
    selected_variables : Sequence[int] | None
        Zero-based variable indices that the generic view shows, in this order, instead of the
        first :data:`MAX_MATRIX_VARIABLES`: at least two distinct indices below the problem
        dimension, with no upper limit on their count. ``k`` variables give ``k(k - 1) / 2``
        panels. The title notes ``", k of n variables"`` when variables are left out. Algorithm
        stages reject it.
    column : {"full", "single"}
        Print width of an algorithm-stage figure (see
        :data:`~designoptpy.core.plotting.style.COLUMN_LAYOUTS`). ``"single"`` arranges the
        panels in at most two columns: each pair of a staged figure takes a two-by-two grid of
        its four stages. Without ``selected_pairs``, a one-column figure shows at most four
        panels, and its title names how many pairs it shows. The generic view and the fallback
        without generation records accept ``"full"`` only.
    style_options : ProgressStyleOptions | None
        Overrides of the contour, the population markers, and every algorithm-stage artist.
    plot_options : PlotOptions | None
        Styling and export of a static figure. A folder ``save_path`` receives
        ``population_progress.png`` or ``<stage>_progress.png``.

    Returns
    -------
    PlotResult | AnimationController
        The static figure and its panel axes, or a controller with one frame per retained
        generation.

    Raises
    ------
    TypeError
        ``selected_variables`` holds a value that is not an integer (a Boolean is not one), an
        explicit stage does not match the record type, or a landscape keyword has the wrong type.
    ValueError
        ``animate`` is True for one variable or without retained generation records;
        ``landscape_grid`` is given for other than two variables; ``stage`` or ``column`` is not
        a listed name;
        ``"single"`` is requested for the generic view or the fallback; ``selected_variables``
        has fewer than two entries, repeats an index, holds an index outside the dimension, or
        comes with an algorithm stage or for the fallback, which would ignore it; the contours
        need more grid points than ``max_landscape_evaluations``; ``landscape_grid`` describes
        other coordinates than ``(0, 1)`` or has no values; or a landscape value is NaN or
        ``-inf``, or no value is finite. Other invalid options raise as stated with each option.
    """

    column = parse_choice(column, ("full", "single"), name="column")
    single_column_rejected = "column='single' applies to the algorithm-stage figures only."
    if result.problem.bounds.dimension < 2 and animate:
        raise ValueError("animated population progress requires at least two variables.")
    landscape = _landscape_settings(
        contour_resolution, max_landscape_evaluations, landscape_batch_size, landscape_grid
    )
    if landscape_grid is not None and result.problem.bounds.dimension != 2:
        # Only the panels of a two-variable problem draw a landscape, in every view.
        raise ValueError("landscape_grid requires a two-variable problem.")
    selection = _selected_variables(selected_variables, result.problem.bounds.dimension)
    frames = _population_iterations(result)
    if animate is None:
        animate = (
            result.problem.bounds.dimension >= 2
            and bool(frames)
            and (plot_options is None or animation_options is not None)
        )
    if animate and not frames:
        raise ValueError("animated population progress requires retained generation records.")
    if result.problem.bounds.dimension < 2 or not frames:
        if column != "full":
            raise ValueError(single_column_rejected)
        if selection is not None:
            # The fallback figure shows no matrix, so a selection would be ignored.
            raise ValueError("selected_variables requires retained generation records.")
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
            animate=animate,
            show_contour=show_contour,
            landscape=landscape,
            include_legend=include_legend,
            use_design_space_as_axis_limits=use_design_space_as_axis_limits,
            show_grid=show_grid,
            number_of_rows=number_of_rows,
            number_of_columns=number_of_columns,
            selected_pairs=selected_pairs,
            selected_variables=selection,
            column=column,
        )
        if animate:
            animation_options = _stage_slider(
                figure, len(frames), animation_options, column == "full"
            )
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
        _zoom_to_designs(
            figure,
            axes,
            # The four stages of the one pair are the four panels, in stage order. A figure of
            # several pairs keeps one window per variable in every stage, so the highlighted
            # design keeps its place along each row.
            [axes[number::4] for number in range(4)]
            if resolved_stage in ("differential_evolution", "genetic_algorithm") and len(axes) == 4
            else [],
            equal_scale=resolved_stage in ("none", "particle_swarm"),
        )
        _label_unshared_ticks(axes)
        # The title is final here. A one-column figure breaks it into lines and grows by its
        # height before the layout pass, so the panels keep their size and take their final
        # place.
        _set_stage_title(figure, figure.get_suptitle(), fit_height=True)
        # Names and counts are placed again in the zoomed panel geometry. The frame update
        # writes its own title, so the fitted title is restored. The layout can move the
        # panels after a placement, so the names are placed until the panels stay where the
        # placement measured them.
        title = figure.get_suptitle()
        figure.draw_without_rendering()
        for _ in range(LAYOUT_PASSES):
            measured = np.array([axis.get_position().bounds for axis in figure.axes])
            update(len(frames) - 1)
            _sync_legend_entries(figure, keep_slots=False)
            _fit_stack_footnote(figure)
            if title:
                figure.suptitle(title)
            figure.draw_without_rendering()
            drawn = np.array([axis.get_position().bounds for axis in figure.axes])
            if drawn.shape == measured.shape and np.allclose(drawn, measured, atol=1e-4):
                break
        # A name without a free position would cover a mark or a link; its legend entry
        # carries it instead.
        _move_crowded_names(figure, column)
    return _finalize_plot(PlotResult(figure, axes), plot_options, default_filename)


def _edge_glyphs(
    axis: Axes,
    groups: Sequence[tuple[np.ndarray, PathCollection]],
    x_window: tuple[float, float],
    y_window: tuple[float, float],
) -> None:
    """Mark designs outside a zoomed window with small triangles on the nearest edge.

    Each point moves onto the window edge and shows as a small triangle that points outward: left
    or right when x is outside, otherwise down or up. A triangle takes the color of its marker:
    filled for a filled marker, open for an open marker, so each counted legend entry keeps a
    visible mark.

    Parameters
    ----------
    axis : Axes
        Zoomed panel.
    groups : Sequence[tuple[np.ndarray, PathCollection]]
        Marker positions outside the window, shape (n_points, 2), and the marker set that draws
        them.
    x_window, y_window : tuple[float, float]
        Shown limits of the panel.
    """
    for points, collection in groups:
        if points.size == 0:
            continue
        faces = np.asarray(collection.get_facecolor(), dtype=np.float64).reshape(-1, 4)
        edges = np.asarray(collection.get_edgecolor(), dtype=np.float64).reshape(-1, 4)
        filled = faces.shape[0] > 0 and faces[0, 3] > 0.0
        color = faces[0] if filled else edges[0] if edges.shape[0] else NEUTRAL_COLOR
        clamped = np.column_stack(
            (np.clip(points[:, 0], *x_window), np.clip(points[:, 1], *y_window))
        )
        inside_x = (points[:, 0] >= x_window[0]) & (points[:, 0] <= x_window[1])
        sides = (
            (points[:, 0] < x_window[0], "<"),
            (points[:, 0] > x_window[1], ">"),
            (inside_x & (points[:, 1] < y_window[0]), "v"),
            (inside_x & (points[:, 1] > y_window[1]), "^"),
        )
        for mask, marker in sides:
            if np.any(mask):
                axis.scatter(
                    clamped[mask, 0],
                    clamped[mask, 1],
                    marker=marker,
                    s=22.0,
                    facecolors=color if filled else "white",
                    edgecolors=color,
                    linewidths=0.0 if filled else 0.9,
                    zorder=4.5,
                    clip_on=False,
                    in_layout=False,
                )


def _central_span(values: np.ndarray) -> tuple[float, float]:
    """Return the range of the central designs of one variable.

    Parameters
    ----------
    values : np.ndarray
        Finite marker coordinates, at least one.

    Returns
    -------
    tuple[float, float]
        The smallest and largest value after the ``floor(0.01 n)`` smallest and largest of the
        ``n`` values are left out. Up to 99 values, every value counts, so no design of a small
        population lies outside its window; a few far outliers of a large population do not block
        the zoom.
    """
    ordered = np.sort(values)
    trim = int(0.01 * ordered.size)
    return float(ordered[trim]), float(ordered[ordered.size - 1 - trim])


def _zoom_windows(
    axes: Sequence[Axes],
    equal_scale: bool = True,
    shown: Mapping[str, tuple[float, float]] | None = None,
    leave_out: Iterable[PathCollection] = (),
) -> tuple[dict[str, tuple[float, float]], set[str]]:
    """Return the zoom windows of the variables that qualify in a set of panels.

    Parameters
    ----------
    axes : Sequence[Axes]
        Panels, labeled with one variable name per axis.
    equal_scale : bool
        True keeps the equal scaling of equal-scaled panels (see :func:`_zoom_to_designs`).
    shown : Mapping[str, tuple[float, float]] | None
        Windows that replace the axis limits of their variables as the shown ranges, such as
        those of a zoom of the whole figure; None uses the axis limits.
    leave_out : Iterable[PathCollection]
        Marker sets that do not count for the windows, such as the genetic-algorithm candidates
        outside the highlighted couple; empty counts every marker set.

    Returns
    -------
    tuple[dict[str, tuple[float, float]], set[str]]
        The window of each zoomed variable, and the names of every shown variable. See
        :func:`_zoom_to_designs` for the rule.
    """
    left_out = set(leave_out)
    values: dict[str, list[np.ndarray]] = {}
    highlighted: dict[str, list[np.ndarray]] = {}
    ranges: dict[str, tuple[float, float]] = {}
    for axis in axes:
        if not axis.axison:
            continue
        ranges.setdefault(axis.get_xlabel(), axis.get_xlim())
        ranges.setdefault(axis.get_ylabel(), axis.get_ylim())
        ranges.update({name: window for name, window in (shown or {}).items() if name in ranges})
        for collection in axis.collections:
            if isinstance(collection, PathCollection) and collection not in left_out:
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
        central_low, central_high = _central_span(data)
        # The highlighted designs (rings with names) stay inside the window, so no name is
        # drawn beside a clipped design.
        traced = np.concatenate(highlighted.get(name, [np.empty(0)]))
        traced = traced[np.isfinite(traced)]
        if traced.size:
            central_low = min(central_low, float(traced.min()))
            central_high = max(central_high, float(traced.max()))
        if central_high - central_low > ZOOM_SPAN * span:
            continue
        # A population collapsed to a point (spread below a hundred-thousandth of the range)
        # keeps the full view: a window that narrow would show one marker and hide the
        # operators that still reach far.
        if central_high - central_low < 1e-5 * span:
            continue
        half = 0.6 * (central_high - central_low)
        center = 0.5 * (central_low + central_high)
        zoomed[name] = (center - half, center + half)
    if zoomed and equal_scale and any(axis.axison and axis.get_aspect() == 1.0 for axis in axes):
        # Equal scaling shows true directions (particle velocities). It survives a zoom only
        # when every shown variable is zoomed, with one window size for all of them.
        if set(zoomed) != set(values):
            return {}, set(values)
        common = max(0.5 * (high - low) for low, high in zoomed.values())
        zoomed = {
            name: (0.5 * (low + high) - common, 0.5 * (low + high) + common)
            for name, (low, high) in zoomed.items()
        }
    return zoomed, set(values)


def _apply_zoom(
    figure: Figure,
    axes: Sequence[Axes],
    zoomed: Mapping[str, tuple[float, float]],
    equal_scale: bool = True,
) -> tuple[int, bool]:
    """Set the zoom windows of a set of panels and mark the designs outside them.

    Parameters
    ----------
    figure : Figure
        Static population figure.
    axes : Sequence[Axes]
        Panels whose variables zoom.
    zoomed : Mapping[str, tuple[float, float]]
        Window of each zoomed variable, from :func:`_zoom_windows`.
    equal_scale : bool
        True keeps the equal scaling of a panel whose two variables zoom; False gives every
        zoomed panel automatic scaling.

    Returns
    -------
    tuple[int, bool]
        The number of markers outside the windows, and whether an equal-scaled panel lost its
        equal scaling.
    """
    equal = [axis for axis in axes if equal_scale and axis.axison and axis.get_aspect() == 1.0]
    outside = 0
    for axis in axes:
        if not axis.axison:
            continue
        both = axis.get_xlabel() in zoomed and axis.get_ylabel() in zoomed
        if (axis.get_xlabel() in zoomed or axis.get_ylabel() in zoomed) and not (
            both and axis in equal
        ):
            # A zoomed panel without equal scaling uses automatic scaling. An equal-scaled panel
            # keeps equal scaling, because _zoom_windows zooms it only together with every
            # shown variable and with one window size.
            axis.set_aspect("auto")
        if axis.get_xlabel() in zoomed or axis.get_ylabel() in zoomed:
            x_window = zoomed.get(axis.get_xlabel(), axis.get_xlim())
            y_window = zoomed.get(axis.get_ylabel(), axis.get_ylim())
            beyond: list[tuple[np.ndarray, PathCollection]] = []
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
                    beyond.append((offsets[mask], collection))
            _edge_glyphs(axis, beyond, x_window, y_window)
        for name, coordinate_axis, set_limits in (
            (axis.get_xlabel(), axis.xaxis, axis.set_xlim),
            (axis.get_ylabel(), axis.yaxis, axis.set_ylim),
        ):
            if name in zoomed:
                set_limits(*zoomed[name])
                # Few ticks with full numbers: long numbers of a narrow window need room, and
                # an offset text (a power of ten) would collide with the legend above. A
                # full-width panel takes at least three ticks, the small panels of a one-column
                # figure two.
                coordinate_axis.set_major_locator(
                    tick_locator(2)
                    if figure in _UNTITLED_HEIGHTS
                    else tick_locator(3, min_n_ticks=3)
                )
                if isinstance(coordinate_axis.get_major_formatter(), ScalarFormatter):
                    formatter = ExactDecimalFormatter(useOffset=False)
                    formatter.set_scientific(False)
                    coordinate_axis.set_major_formatter(formatter)
    return outside, any(axis.axison and axis.get_aspect() != 1.0 for axis in equal)


def _label_unshared_ticks(axes: Sequence[Axes]) -> None:
    """Show the hidden tick and axis labels of a panel whose limits differ from its neighbor.

    A one-column stage grid hides the y tick labels of its right column and the x tick labels of
    the upper row of each pair, because these panels read their values on the left or lower
    panel. A zoom of one stage gives the panel its own limits; it then labels its own ticks and
    names its axis, so no reader takes the values of the neighbor.

    Parameters
    ----------
    axes : Sequence[Axes]
        Panels of one grid, in any order.
    """
    cells: dict[tuple[int, int], Axes] = {}
    for axis in axes:
        spec = axis.get_subplotspec()
        if spec is not None and axis.axison:
            cells[spec.rowspan.start, spec.colspan.start] = axis
    for (row, column), axis in cells.items():
        left = cells.get((row, 0))
        if (
            column
            and left is not None
            and not np.allclose(axis.get_ylim(), left.get_ylim(), rtol=1e-9, atol=0.0)
        ):
            axis.tick_params(labelleft=True)
            axis.yaxis.label.set_visible(True)
        below = cells.get((row + 1, column))
        if below is not None and not np.allclose(
            axis.get_xlim(), below.get_xlim(), rtol=1e-9, atol=0.0
        ):
            axis.tick_params(labelbottom=True)
            axis.xaxis.label.set_visible(True)


def _joined_names(names: Iterable[str]) -> str:
    """Join variable names in sorted order; mathtext names join inside one expression."""
    shown = sorted(names)
    if all(len(name) > 1 and name[0] == name[-1] == "$" for name in shown):
        # One expression never breaks between names.
        return "$" + r",\,".join(name[1:-1] for name in shown) + "$"
    return ", ".join(shown)


def _zoom_to_designs(
    figure: Figure,
    axes: Sequence[Axes],
    stage_groups: Sequence[Sequence[Axes]] = (),
    equal_scale: bool = True,
) -> None:
    """Zoom each variable whose shown designs fill a small part of its axis range.

    The function collects the shown marker positions of every panel by variable, through the axis
    labels. A variable zooms when its central designs (:func:`_central_span`) span at most
    :data:`ZOOM_SPAN` of its axis range and more than 1e-5 of it. The highlighted designs always
    count as central. The new limits are 1.2 times that span, in every panel that shows the
    variable. With ``equal_scale``, a figure with equal-scaling panels zooms only when every shown
    variable zooms, with one common window size; otherwise each zoomed variable takes its own
    window and the zoomed panels lose equal scaling. Then each stage of ``stage_groups`` tries
    the same rule on its own panels, in the ranges that the first zoom leaves, without the marker
    sets of the genetic-algorithm candidates. The footnote then names the
    zoomed variables (and stages) and counts the markers outside the new limits. The module
    docstring explains the reasons.

    Parameters
    ----------
    figure : Figure
        Static population figure, already drawn for its last frame, with a footnote of
        :func:`~designoptpy.point.plotting.stages._add_footnote`.
    axes : Sequence[Axes]
        Its panels, labeled with one variable name per axis.
    stage_groups : Sequence[Sequence[Axes]]
        The panels of each stage, in stage order, for a staged figure; empty otherwise.
    equal_scale : bool
        True for views whose arrows need true directions (particle velocities) and for the
        generic view. The stage operators of differential evolution and the genetic algorithm
        keep parallel lines parallel under any axis scaling, so their panels zoom each variable
        to its own window and fill their grid cells.
    """
    zoomed, _ = _zoom_windows(axes, equal_scale)
    # A stage whose marks stay close (the parents and children of a converged genetic
    # algorithm) zooms further on its own, in the ranges that the zoom of the whole figure
    # leaves. The candidates of the genetic algorithm outside the highlighted couple do not
    # count there: far mutated candidates would hide the decision of the couple in one glyph.
    extra = [_zoom_windows(group, equal_scale, zoomed, _CANDIDATES)[0] for group in stage_groups]
    without_candidates = [
        any(collection in _CANDIDATES for axis in group for collection in axis.collections)
        for group in stage_groups
    ]
    if not zoomed and not any(extra):
        return
    outside = 0
    unequal = False
    if stage_groups:
        for group, windows in zip(stage_groups, extra, strict=True):
            if zoomed or windows:
                count, lost = _apply_zoom(figure, group, {**zoomed, **windows}, equal_scale)
                outside += count
                unequal = unequal or lost
    else:
        outside, unequal = _apply_zoom(figure, axes, zoomed, equal_scale)
    # One statement per group of stages that zoom in the same variables: a panel of a stage
    # with its own window shows the designs of that stage, and the others the designs of the
    # figure.
    if not stage_groups or not any(extra):
        zoom_notes = [f"axes zoomed to the designs in {_joined_names(zoomed)} (not the bounds)"]
    else:
        groups: dict[str, list[int]] = {}
        for number, windows in enumerate(extra, start=1):
            merged = {**zoomed, **windows}
            if merged:
                groups.setdefault(_joined_names(merged), []).append(number)
        zoom_notes = []
        for names, numbers in groups.items():
            own = all(extra[number - 1] for number in numbers)
            lead = (
                "each panel"
                if len(groups) == 1
                else f"{'stage' if len(numbers) == 1 else 'stages'} "
                f"{', '.join(map(str, numbers))}: each panel"
            )
            zoom_notes.append(
                f"{lead} zoomed in {names} to the designs of "
                f"{'its stage' if own else 'the figure'} (not the bounds)"
            )
        without = [
            str(number)
            for number, (windows, partial) in enumerate(
                zip(extra, without_candidates, strict=True), start=1
            )
            if windows and partial
        ]
        if without:
            # "and" before the last number, so a line break never splits the list.
            stages = (
                f"stage {without[0]}"
                if len(without) == 1
                else f"stages {', '.join(without[:-1])} and {without[-1]}"
            )
            zoom_notes[-1] += f"; the zoom of {stages} does not use the candidates of other couples"
    # One sentence per line. The count of markers outside the views comes first: it is the
    # truthful signal of the note.
    notes = [
        f"{outside} markers outside the views: triangles at the edges, in the marker color"
        if outside
        else "",
        *zoom_notes,
        "some panels not to scale" if unequal else "",
    ]
    _add_footnote(figure, "\n".join(note for note in notes if note))
    _note_single_band(
        figure,
        [
            axis
            for group, windows in zip(stage_groups or [axes], extra or [zoomed], strict=True)
            if zoomed or windows
            for axis in group
        ],
    )


def _note_single_band(figure: Figure, axes: Sequence[Axes]) -> None:
    """Say in the contour footnote when every zoomed panel shows one band of the shading.

    A zoomed window can lie inside one contour band, so the shading that the footnote explains
    is not visible there. The contour line of the footnote then says so, so a reader does not
    look for level boundaries.

    Parameters
    ----------
    figure : Figure
        Static population figure.
    axes : Sequence[Axes]
        Its zoomed panels.
    """
    filled = [
        (axis, collection)
        for axis in axes
        for collection in axis.collections
        if isinstance(collection, ContourSet) and collection.filled
    ]
    if not filled:
        return
    for axis, contours in filled:
        (x_low, x_high), (y_low, y_high) = axis.get_xlim(), axis.get_ylim()
        window = Bbox.from_extents(
            min(x_low, x_high), min(y_low, y_high), max(x_low, x_high), max(y_low, y_high)
        )
        # Each path is one filled band. A level line can cross the window with no band vertex
        # inside it, so the test counts the bands whose area meets the window.
        bands = len(
            [
                path
                for path in contours.get_paths()
                if np.asarray(path.vertices).size and path.intersects_bbox(window, filled=True)
            ]
        )
        if bands >= 2:
            # A level boundary crosses the window, so two or more bands show.
            return
    notes, stack = _FOOTNOTE_LINES.get(figure, ("", ""))
    lines = [
        ONE_BAND_NOTE if line.startswith("shaded bands") else line for line in notes.split("\n")
    ]
    _FOOTNOTE_LINES[figure] = ("\n".join(lines), stack)


def _progress_figure(
    result: PopulationOptimizationResult,
    frames: Sequence[PopulationIteration],
    resolved_stage: PopulationStage,
    names: tuple[str, ...],
    styles: ProgressStyleOptions,
    *,
    animate: bool,
    show_contour: bool,
    landscape: _LandscapeSettings,
    include_legend: bool,
    use_design_space_as_axis_limits: bool,
    show_grid: bool | str,
    number_of_rows: int | None,
    number_of_columns: int | None,
    selected_pairs: Sequence[tuple[int, int]] | None = None,
    selected_variables: tuple[int, ...] | None = None,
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
        ``"none"`` or an algorithm stage, as resolved by :func:`_resolve_population_stage`.
    animate : bool
        True uses one panel layout for all frames.
    names : tuple[str, ...]
        One axis label per design variable.
    styles : ProgressStyleOptions
        Marker, line, arrow, and contour styles.
    show_contour : bool
        True draws objective contours behind two-variable panels.
    landscape : _LandscapeSettings
        Checked contour resolution, cap, batch size, and prepared grid.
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
    selected_variables : tuple[int, ...] | None
        Checked variables of the generic matrix, or None for the first
        :data:`MAX_MATRIX_VARIABLES` variables.
    column : {"full", "single"}
        Print width of an algorithm-stage figure. Call the function inside
        ``_figure_context(True, column)``.

    Returns
    -------
    tuple[Figure, tuple[Axes, ...], FrameUpdate, str]
        Figure, panel axes, frame callback, and the default file name.

    Raises
    ------
    ValueError
        ``selected_pairs`` or ``column="single"`` is given for the generic view, or
        ``selected_variables`` for an algorithm stage.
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
            landscape=landscape,
            include_legend=include_legend,
            use_design_space_as_axis_limits=use_design_space_as_axis_limits,
            show_grid=show_grid,
            selected_variables=selected_variables,
        )
        default_filename = "population_progress.png"
    else:
        if selected_variables is not None:
            raise ValueError(
                "selected_variables applies to the generic population view only; "
                "use selected_pairs for an algorithm stage."
            )
        figure, axes, update = _stage_panels(
            result,
            frames,
            resolved_stage,
            names,
            styles,
            animate=animate,
            show_contour=show_contour,
            landscape=landscape,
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


def _selected_variables(
    selected_variables: Sequence[int] | None, dimension: int
) -> tuple[int, ...] | None:
    """Check the variable selection of the generic population matrix.

    Parameters
    ----------
    selected_variables : Sequence[int] | None
        Caller selection of zero-based variable indices, or None.
    dimension : int
        Problem dimension.

    Returns
    -------
    tuple[int, ...] | None
        The selection as built-in integers in the given order, or None.

    Raises
    ------
    TypeError
        An entry is not a Python or NumPy integer (a Boolean is not one), or the selection is
        not iterable.
    ValueError
        The selection has fewer than two entries, repeats an index, or holds an index outside
        ``[0, dimension)``.
    """
    if selected_variables is None:
        return None
    message = "selected_variables must contain integers."
    try:
        entries = tuple(selected_variables)
    except TypeError:
        raise TypeError(message) from None
    if any(
        isinstance(entry, (bool, np.bool_)) or not isinstance(entry, (int, np.integer))
        for entry in entries
    ):
        raise TypeError(message)
    chosen = tuple(int(entry) for entry in entries)
    if (
        len(chosen) < 2
        or len(set(chosen)) != len(chosen)
        or any(not 0 <= entry < dimension for entry in chosen)
    ):
        raise ValueError(
            "selected_variables must contain at least two distinct zero-based variable indices "
            "below the problem dimension."
        )
    return chosen


def _population_matrix(
    dimension: int, selected_variables: Sequence[int] | None
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...], str]:
    """Return the panels of the generic current and next population matrix.

    Parameters
    ----------
    dimension : int
        Problem dimension, at least 2.
    selected_variables : Sequence[int] | None
        Checked variables to show, in order, or None for the first
        :data:`MAX_MATRIX_VARIABLES` variables.

    Returns
    -------
    pairs : tuple[tuple[int, int], ...]
        Zero-based ``(across, up)`` variable pairs, one per panel, in panel order.
    cells : tuple[tuple[int, int], ...]
        Zero-based ``(row, column)`` matrix cell of each panel. ``k`` shown variables
        ``s_0, ..., s_{k-1}`` give the lower triangle of a ``(k - 1) x (k - 1)`` matrix: cell
        ``(i - 1, j)`` with ``1 <= i < k`` and ``0 <= j < i`` plots ``s_j`` across and ``s_i``
        up, in row-major order. Two variables give the one cell ``(0, 0)``.
    note : str
        Title note: ``""`` when every variable is shown (in any order),
        ``", first {k} of {n} variables"`` for the capped default, and
        ``", {k} of {n} variables"`` for a selection of ``k < n`` variables.
    """
    if selected_variables is None:
        variables = tuple(range(min(dimension, MAX_MATRIX_VARIABLES)))
        note = f", first {len(variables)} of {dimension} variables"
    else:
        variables = tuple(selected_variables)
        note = f", {len(variables)} of {dimension} variables"
    if len(variables) == dimension:
        note = ""
    cells = tuple((row - 1, column) for row in range(1, len(variables)) for column in range(row))
    pairs = tuple((variables[column], variables[row + 1]) for row, column in cells)
    return pairs, cells, note


def _current_next_panels(
    result: PopulationOptimizationResult,
    frames: Sequence[PopulationIteration],
    names: tuple[str, ...],
    styles: ProgressStyleOptions,
    *,
    show_contour: bool,
    landscape: _LandscapeSettings,
    include_legend: bool,
    use_design_space_as_axis_limits: bool,
    show_grid: bool | str,
    selected_variables: tuple[int, ...] | None = None,
) -> tuple[Figure, tuple[Axes, ...], FrameUpdate]:
    """Create the current and next population panels of the generic view.

    The panels follow :func:`_population_matrix`. Every panel keeps its axis labels for the zoom,
    but only the left column and the bottom row show them.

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
        True draws the objective contour. It applies only to a two-variable problem: the problem
        dimension decides, not the shown count.
    landscape : _LandscapeSettings
        Checked contour resolution, cap, batch size, and prepared grid.
    include_legend : bool
        True adds a legend.
    use_design_space_as_axis_limits : bool
        True uses the bounds as axis limits; False uses the observed populations.
    show_grid : bool | str
        Grid switch, or ``"minor"`` for major and minor grid lines.
    selected_variables : tuple[int, ...] | None
        Checked variables to show, or None for the first variables.

    Returns
    -------
    tuple[Figure, tuple[Axes, ...], FrameUpdate]
        Figure, panel axes in row order without the empty upper-triangle cells, and the frame
        callback.
    """
    full_dimension = result.problem.bounds.dimension
    pairs, cells, shown = _population_matrix(full_dimension, selected_variables)
    matrix_size = cells[-1][0] + 1
    if matrix_size == 1:
        # One panel with equal scaling: the square shape leaves no empty side bands.
        figure, axis = plt.subplots(figsize=figure_size("square"))
        axes = (axis,)
    else:
        # A square figure: the matrix is square, and the title and legend take the band that
        # the tick labels leave free at the left. It has at most the full print width, so
        # more variables make the panels smaller.
        side = min(2.6 * matrix_size + 1.0, COLUMN_LAYOUTS["full"].width)
        figure, axes_array = plt.subplots(
            matrix_size,
            matrix_size,
            figsize=(side, side),
            squeeze=False,
        )
        grid = np.asarray(axes_array, dtype=object)
        for row in range(matrix_size):
            for column in range(row + 1, matrix_size):
                grid[row, column].set_axis_off()
        axes = tuple(grid[row, column] for row, column in cells)
    size = _marker_area(result)
    # The record type names the method; a generic population record keeps the generic name.
    method = _STAGE_NAMES.get(str(_resolve_population_stage("auto", frames)), "Population")
    current_artists: list[PathCollection] = []
    next_artists: list[PathCollection] = []
    if show_contour and full_dimension == 2:
        # A two-variable problem has one panel. Its grid follows the panel orientation, so a
        # selection (1, 0) evaluates variable 1 across (or transposes a prepared grid).
        across, up = pairs[0]
        _check_landscape_budget(landscape, 1)
        x_grid, y_grid, objective_grid, _ = _objective_grid(
            result, across, up, landscape=landscape, use_design_space_limits=True
        )
        _plot_objective_contour(
            axes[0],
            x_grid,
            y_grid,
            objective_grid,
            levels=6,
            options=styles.contour,
            light=True,
        )
    # The footnote holds the contour note and the notes of a zoom (_add_footnote).
    contour_note = _contour_note(styles.contour) if show_contour and full_dimension == 2 else ""
    _FOOTNOTE_LINES[figure] = (contour_note, "")
    figure.supxlabel(
        contour_note,
        fontsize=text_size("note"),
        color=NEUTRAL_COLOR,
        linespacing=NOTE_LINE_SPACING,
        gid=STACK_FOOTNOTE_GID,
        visible=bool(contour_note),
        in_layout=bool(contour_note),
    )
    observed: np.ndarray | None = None
    if not use_design_space_as_axis_limits:
        # Data limits come from every observed population; the stack is the same for each panel.
        observed = np.vstack((result.initial_population, *(item.population for item in frames)))
    for axis, (across, up), (row, column) in zip(axes, pairs, cells, strict=True):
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
        axis.set_xlabel(names[across])
        axis.set_ylabel(names[up])
        if matrix_size > 1:
            # Inner panels share the labels and tick labels of the outer row and column: each
            # column plots one variable across and each row one variable up, with equal limits.
            bottom = row == matrix_size - 1
            left = column == 0
            axis.xaxis.label.set_visible(bottom)
            axis.yaxis.label.set_visible(left)
            axis.tick_params(labelbottom=bottom, labelleft=left)
        if use_design_space_as_axis_limits:
            _set_design_axis_limits(axis, result, across, up)
            if matrix_size >= 4:
                # Panels of about 1.4 inches keep their tick labels apart with at most three
                # intervals; equal scaling keeps one tick step on both axes.
                if axis.get_aspect() == 1.0:
                    span = max(np.ptp(axis.get_xlim()), np.ptp(axis.get_ylim()))
                    ticks = tick_locator(3).tick_values(0.0, span)
                    step = float(ticks[1] - ticks[0]) if len(ticks) > 1 else span
                    locators: tuple[Locator, Locator] = (
                        MultipleLocator(step),
                        MultipleLocator(step),
                    )
                else:
                    locators = (tick_locator(3), tick_locator(3))
                axis.xaxis.set_major_locator(locators[0])
                axis.yaxis.set_major_locator(locators[1])
        else:
            assert observed is not None
            axis.update_datalim(observed[:, [across, up]])
            axis.autoscale_view()
        _set_grid(axis, show_grid)
    if include_legend:
        _legend_above(
            axes[0],
            [current_artists[0], next_artists[0], *_unavailable_symbols(axes[:1])],
            max_columns=1,
        )

    def update(frame: int) -> tuple[Artist, ...]:
        """Show the starting and resulting populations of frame ``frame`` in every panel."""
        current = _population_start(result, frames, frame)
        following = frames[frame].population
        updated: list[Artist] = []
        for current_artist, next_artist, (across, up) in zip(
            current_artists, next_artists, pairs, strict=True
        ):
            current_artist.set_offsets(current[:, [across, up]])
            next_artist.set_offsets(following[:, [across, up]])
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
