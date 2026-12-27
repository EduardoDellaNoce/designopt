# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw objective and constraint histories beside the recorded design path.

A design panel projects the recorded path onto two design coordinates. Its background is an
objective landscape (see :mod:`designoptpy.point.plotting.base`). The plots draw recorded
progress; they run no solver.

Order colors. Each recorded design is a point whose color gives its iteration, from light
(early) to dark (late). The objective history uses the same colors, so a point of a
projection can be found in the history.

Panel layout. At full width, the default view of three or more variables shows every
unordered pair in the lower triangle of a scatterplot matrix. Each column shares one
horizontal variable. Each row shares one vertical variable. The objective history fills
the upper-right corner. A selection of pairs or a reduced panel budget uses a grid.

Constraint violation. The largest raw violation of a design is its largest positive
inequality residual or absolute equality residual, with no tolerance allowance
(``ConstraintValues.violation``). Feasibility uses the tolerances of the constraint sources
(``ConstraintValues.feasible``), so a design with a small positive raw violation can be
feasible. The violation is in residual units, so the scaling of the residuals changes it. It
need not equal the solver merit or the objective of a feasibility recovery. Solvers record
constraint values for the designs that they accept, not for the start design. One constraint
evaluation at the start lets the violation history start where the objective history starts.

Animation. A frame index selects a stored state. The iteration axes and captions use the saved
iteration numbers, so sparse retention does not renumber completed solver work.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations, islice
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure, SubFigure
from matplotlib.font_manager import FontProperties
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from matplotlib.ticker import FixedLocator, MaxNLocator

from designoptpy.core.choices import parse_choice
from designoptpy.core.plotting.figures import ExactDecimalFormatter, ItemCount, set_omission_note
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    COLUMN_LAYOUTS,
    GOOD_COLOR,
    ISO_RATIO,
    NEUTRAL_COLOR,
    PHASE_COLOR,
    FigureColumn,
    darker_color,
    figure_size,
    item_color,
    nearest_shape_size,
    text_size,
)
from designoptpy.point.problem import DEFAULT_CONSTRAINT_TOLERANCE
from designoptpy.point.results import (
    ConstrainedIteration,
    OptimizationResult,
    PopulationOptimizationResult,
)

from .animation import AnimationController, AnimationOptions, plot_create_gif_video_slider
from .base import (
    BOUNDS_GID,
    DEFAULT_MAX_LANDSCAPE_EVALUATIONS,
    DENSE_POINTS,
    LANDMARK_COUNT,
    ORDER_COLORMAP,
    ORDER_EDGE_COLOR,
    HistoryRenderer,
    LandscapeGrid,
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    _add_legend_entry,
    _artist_options,
    _background_note,
    _check_landscape_budget,
    _close_new_figures_on_error,
    _current_ring,
    _design_limits,
    _draw_constraint_slice,
    _draw_design_path,
    _figure_context,
    _figure_legend_above,
    _finalize_plot,
    _finish_owned_figure,
    _history_omissions,
    _history_renderer,
    _iteration_axis,
    _landscape_settings,
    _legend_above,
    _mark_end_of_run_entries,
    _number,
    _objective_grid,
    _order_norm,
    _place_legend_in_column,
    _plot_objective_contour,
    _plot_objective_history,
    _population_iterations,
    _scalar_name,
    _set_design_axis_limits,
    _set_grid,
    _set_marker_offsets,
    _unavailable_symbols,
    _variable_names,
)


def _panel_grid(panel_count: int, max_columns: int = 3) -> tuple[int, int]:
    """Return the rows and columns of a panel grid, filled row by row.

    Parameters
    ----------
    panel_count : int
        Positive number of panels.
    max_columns : int
        Largest number of columns.

    Returns
    -------
    tuple[int, int]
        Rows and columns; one row holds up to ``max_columns`` panels.
    """
    columns = min(max_columns, panel_count)
    return int(np.ceil(panel_count / columns)), columns


def _fit_corner_history(
    figure: Figure,
    corner_grid: GridSpecFromSubplotSpec,
    axis: Axes,
    pair_axes: Sequence[Axes],
    pairs: Sequence[tuple[int, int]],
) -> None:
    """Give the decorations of the corner history the outer cells of its corner grid.

    The tick labels, the axis labels, and the legend of the history stay out of the constrained
    layout, so they do not widen the gaps between the pair panels. One layout pass places the
    pair panels. The corner spans from the column of the first corner panel to the last column,
    and from the top of the first row to the bottom of the last corner row. The function measures
    the decorations and sets the ratios of ``corner_grid``: the legend takes the top row, the x
    decorations the bottom row, and the y decorations the left column.

    Parameters
    ----------
    figure : Figure
        Owned figure with a constrained layout.
    corner_grid : GridSpecFromSubplotSpec
        3 x 2 grid of the corner, with the history in its middle-right cell.
    axis : Axes
        History axes.
    pair_axes : Sequence[Axes]
        Pair panels of the lower triangle, in the order of ``pairs``.
    pairs : Sequence[tuple[int, int]]
        Coordinate pairs ``(first, second)``; the panel of a pair sits in row ``second - 1`` and
        column ``first``.
    """
    legend = axis.get_legend()
    for artist in (axis.xaxis, axis.yaxis, legend):
        if artist is not None:
            artist.set_in_layout(False)
    engine = figure.get_layout_engine()
    if engine is None:
        return
    engine.execute(figure)
    renderer = figure.canvas.get_renderer()  # type: ignore[attr-defined]
    cells = max(second for _, second in pairs)
    corner = max(1, cells // 2)
    boxes = {
        pair: panel.get_window_extent(renderer)
        for pair, panel in zip(pairs, pair_axes, strict=True)
    }
    left = min(box.x0 for (first, _), box in boxes.items() if first == corner)
    right = max(box.x1 for (first, _), box in boxes.items() if first == cells - 1)
    top = max(box.y1 for (_, second), box in boxes.items() if second == 1)
    bottom = min(box.y0 for (_, second), box in boxes.items() if second == corner)
    box = axis.get_window_extent(renderer)
    pad = 6.0
    y_decorations = axis.yaxis.get_tightbbox(renderer)
    x_decorations = axis.xaxis.get_tightbbox(renderer)
    room_left = box.x0 - (box.x0 if y_decorations is None else y_decorations.x0) + pad
    room_bottom = box.y0 - (box.y0 if x_decorations is None else x_decorations.y0) + pad
    room_top = 0.0 if legend is None else legend.get_window_extent(renderer).height + pad
    height = top - bottom - room_top - room_bottom
    if height < 0.4 * (top - bottom):
        # A tall legend in a small corner stays in the layout, which reserves its height.
        if legend is not None:
            legend.set_in_layout(True)
        room_top = 0.0
        height = top - bottom - room_bottom
    corner_grid.set_width_ratios([room_left, max(right - left - room_left, 1.0)])
    corner_grid.set_height_ratios([max(room_top, 1e-3), max(height, 1.0), room_bottom])


@_close_new_figures_on_error
def plot_design_matrix(
    result: OptimizationResult,
    *,
    selected_variables: Sequence[int] | None = None,
    variable_names: tuple[str, ...] | None = None,
    animate: bool | None = None,
    animation_options: AnimationOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Trace each design variable against iteration and against every other variable.

    Read across a row to keep the vertical variable and scale fixed. The shaded
    diagonal shows iteration on the horizontal axis. Other cells use the column
    variable. Arrows mark up to four large early moves. The limits stay fixed during playback.

    Parameters
    ----------
    result : OptimizationResult
        Initial design and retained steps. Population runs trace the recorded best design.
    selected_variables : sequence of int or None
        Distinct zero-based indices in display order. None includes all variables.
        Select a subset for large problems. The panel count grows quadratically.
    variable_names : tuple of str or None
        One name per problem variable. None uses numbered coordinates.
    animate : bool or None
        False shows the full path. None animates unless only plot_options is supplied.
    animation_options : AnimationOptions or None
        Slider, playback and export settings.
    plot_options : PlotOptions or None
        Static display and export settings.

    Returns
    -------
    PlotResult or AnimationController
        Static axes in row order, or one frame per recorded design, including the start.

    Raises
    ------
    ValueError
        The selection is empty, repeated or out of range, or the name count is wrong.
    """
    dimension = result.problem.bounds.dimension
    names = _variable_names(dimension, variable_names)
    indices = tuple(range(dimension)) if selected_variables is None else tuple(selected_variables)
    if (
        not indices
        or any(
            isinstance(index, (bool, np.bool_))
            or not isinstance(index, (int, np.integer))
            or not 0 <= index < dimension
            for index in indices
        )
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("selected_variables must contain distinct valid variable indices.")
    if animate is None:
        animate = plot_options is None or animation_options is not None

    history = result.point_history
    iterations = np.array([0, *(step.iteration for step in result.history)])
    n = len(indices)
    # Select the same early moves in every projection. Ignore roundoff near convergence.
    path_values = history[:, indices]
    span = np.ptp(path_values, axis=0)
    lengths = np.linalg.norm(np.diff(path_values, axis=0) / np.where(span, span, 1), axis=1)
    long_steps = np.flatnonzero(lengths > 0.35)[:4]
    side = max(7.6, 2.6 * n, 5 + len(str(len(iterations))))
    with _figure_context(True):
        figure, panels = plt.subplots(n, n, sharey="row", squeeze=False, figsize=(side, side + 0.9))
        title = figure.suptitle(f"Design path, iterations 0 to {iterations[-1]}")
        arrows: list[tuple[int, Artist]] = []
        curves: list[tuple[Line2D, Line2D, np.ndarray, np.ndarray]] = []
        for row, i in enumerate(indices):
            y = history[:, i]
            for column, j in enumerate(indices):
                axis = panels[row, column]
                x = iterations if i == j else history[:, j]
                if i == j:
                    axis.set_facecolor("#EDF4FA")
                    _iteration_axis(axis, 5, iterations)
                else:
                    axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
                axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
                axis.margins(x=0.1, y=0.1)
                _set_grid(axis, plot_options is None or plot_options.show_grid)
                if column == 0:
                    axis.set_ylabel(names[i])
                axis.set_xlabel("iteration" if i == j else names[j])
                (path,) = axis.plot(
                    x, y, color=item_color(0), marker="o", markersize=3, linewidth=1.3
                )
                (start,) = axis.plot(
                    x[:1], y[:1], "o", ms=8, mfc="white", mec=item_color(0), mew=1.5
                )
                (current,) = axis.plot(x[-1:], y[-1:], "D", ms=6, color="#A44708", mec="white")
                start.set_zorder(4)
                current.set_zorder(5)
                curves.append((path, current, x, y))
                if i != j:
                    for k in long_steps:
                        # Two arrows on a retraced line must point in opposite directions.
                        fraction = 0.21 if k == long_steps[0] else 0.48
                        dx, dy = x[k + 1] - x[k], y[k + 1] - y[k]
                        head = (x[k] + fraction * dx, y[k] + fraction * dy)
                        arrow = axis.annotate(
                            "",
                            head,
                            (head[0] - 0.16 * dx, head[1] - 0.16 * dy),
                            arrowprops=dict(
                                arrowstyle="-|>",
                                color="#091D30",
                                shrinkA=0,
                                shrinkB=0,
                                mutation_scale=11,
                            ),
                        )
                        arrows.append((int(k + 1), arrow))
        figure.align_ylabels(panels[:, 0])
        figure.legend(
            [start, path, Line2D([], [], color="#091D30", marker=">", markersize=6), current],
            [
                "start",
                "recorded design",
                "direction",
                "current design" if animate else "last recorded design",
            ],
            loc="outside lower center" if not animate else "upper center",
            ncols=4,
            columnspacing=1.2,
            frameon=False,
            bbox_to_anchor=(0.5, 0.056) if animate else None,
        )
        for axis in panels.flat:
            axis.autoscale_view()
            axis.set_autoscale_on(False)
        if not animate:
            return _finalize_plot(
                PlotResult(figure, tuple(panels.flat)), plot_options, "design_matrix.png"
            )

        def update(frame: int) -> tuple[Artist, ...]:
            """Reveal the retained path through one design."""
            title.set_text(f"Design path through iteration {iterations[frame]}")
            changed: list[Artist] = [title]
            for step, arrow in arrows:
                arrow.set_visible(step <= frame)
                changed.append(arrow)
            for line, marker, horizontal, vertical in curves:
                line.set_data(horizontal[: frame + 1], vertical[: frame + 1])
                marker.set_data(horizontal[frame : frame + 1], vertical[frame : frame + 1])
                changed.extend((line, marker))
            return tuple(changed)

        return plot_create_gif_video_slider(
            figure, len(iterations), update, animation_options=animation_options
        )


@_close_new_figures_on_error
def plot_objective_value_progress_nd(
    result: OptimizationResult,
    *,
    algorithm: str | None = None,
    show_contour: bool = True,
    contour_levels: int | Sequence[float] = 10,
    contour_resolution: int = 100,
    contour_use_design_space_limits: bool = True,
    max_landscape_evaluations: int | None = DEFAULT_MAX_LANDSCAPE_EVALUATIONS,
    landscape_batch_size: int | None = None,
    include_legend: bool = True,
    include_arrow: bool = True,
    arrow_scale: float = 0.01,
    line_type: HistoryRenderer = "line",
    use_design_space_as_axis_limits: bool = True,
    show_grid: bool | str = True,
    variable_names: tuple[str, ...] | None = None,
    style_options: ProgressStyleOptions | None = None,
    animate: bool | None = None,
    animation_options: AnimationOptions | None = None,
    plot_options: PlotOptions | None = None,
    selected_pairs: Sequence[tuple[int, int]] | None = None,
    panel_budget: int | None = None,
    column: FigureColumn = "full",
) -> PlotResult | AnimationController:
    """Plot projections of the recorded design path beside the objective history.

    A result of ``n`` variables shows ``n(n - 1) / 2`` design panels, unless ``selected_pairs``
    or ``panel_budget`` chooses fewer. The panels fill a grid of up to three columns, design
    panels first and the objective history last, or a matrix (see the module docstring). An open
    circle marks the start and an open diamond the final design. Above 40 recorded designs, only
    about ten evenly spaced designs and the last one carry a marker, and the legend names the
    stride. The objective axis is logarithmic when its positive values span more than two
    decades. A population result also shows its final population, and its path joins the best
    design of each generation. The static view of a population result draws the earlier
    populations (the initial population and the retained generations before the final
    population) as small light grey dots under the path, so the panels show the population
    converge. A thin grey outline marks finite design bounds.

    Parameters
    ----------
    result : OptimizationResult
        Scalar result.
    algorithm : str | None
        Figure title. No solver runs.
    show_contour : bool
        True draws the objective landscape behind each design panel.
    contour_levels : int | Sequence[float]
        Positive number of contour levels, placed at evenly spaced quantiles of the sampled
        values, or the level values in increasing order.
    contour_resolution : int
        Grid points per plotted coordinate, at least 2. Each shown pair costs
        ``contour_resolution**2`` callback rows.
    contour_use_design_space_limits : bool
        True evaluates the landscapes over the bounds; False over the history limits.
    max_landscape_evaluations : int | None
        Largest number of landscape grid points, summed over the shown pairs, nonnegative,
        checked before any callback. None removes the cap.
    landscape_batch_size : int | None
        Largest number of grid rows per callback call, positive. The values do not depend on it.
        None evaluates each grid in one call.
    include_legend : bool
        True adds keys for the design and objective panels. A static grid with several
        rows at full width has one key above the panels.
    include_arrow : bool
        True draws an arrow along the last recorded step.
    arrow_scale : float
        Finite nonnegative arrowhead width, as a fraction of the larger display span.
    line_type : HistoryRenderer
        Renderer of the objective history.
    use_design_space_as_axis_limits : bool
        True uses the bounds as axis limits; False uses the observed data.
    show_grid : bool | str
        True shows the major grid, False hides it, and ``"minor"`` also shows minor grid lines.
    variable_names : tuple[str, ...] | None
        One label per design variable; None gives ``$x_{1}$``, ``$x_{2}$``, and so on.
    style_options : ProgressStyleOptions | None
        Overrides of the contour, path, recorded-design, population, arrow, and objective-line
        artists.
    animate : bool or None
        None animates unless you supply only ``plot_options``. False gives a static plot.
        True returns an animation that reveals the path, the history, and the retained
        populations of a population result, one recorded design per frame.
    animation_options : AnimationOptions | None
        Frame rate, slider, export, and pause controls of an animation.
    plot_options : PlotOptions | None
        Styling and export of a static figure. A folder ``save_path`` receives
        ``objective_progress.png``.
    selected_pairs : Sequence[tuple[int, int]] | None
        Zero-based coordinate pairs to draw, in order; None draws every unordered pair.
    panel_budget : int | None
        Positive largest number of panels, the objective history included, or None for no
        limit. Extra pairs are left out, and the title names how many pairs the figure shows.
    column : {"full", "single"}
        Print width (:data:`~designoptpy.core.plotting.style.COLUMN_LAYOUTS`). ``"single"``
        stacks the panels in one column of 3.4 inches, with the text sizes of that width, as
        DesignOptRs does: two panels take a 1:2 portrait, and more panels a taller figure.
        At full width, a complete matrix of more than six variables grows beyond the
        print width to keep tick labels apart. Use ``panel_budget`` to limit its size.

    Returns
    -------
    PlotResult | AnimationController
        The static figure and its axes, the objective axes last, or an animation controller.
        An omission note below the panels counts the records and population members that a panel
        leaves out (:func:`~designoptpy.core.plotting.figures.set_omission_note`).

    Raises
    ------
    TypeError
        A landscape keyword has the wrong type.
    ValueError
        ``arrow_scale`` is negative or not finite; ``panel_budget`` is not a positive integer;
        ``selected_pairs`` holds a pair that is not two distinct valid zero-based indices;
        ``line_type`` or ``column`` is not a listed name; the landscapes need more grid points than
        ``max_landscape_evaluations``; or a landscape value is NaN or ``-inf``, or no value is
        finite.
    """

    if animate is None:
        animate = plot_options is None or animation_options is not None

    dimension = result.problem.bounds.dimension
    names = _variable_names(dimension, variable_names)
    renderer = _history_renderer(line_type)
    column = parse_choice(column, ("full", "single"), name="column")
    landscape = _landscape_settings(
        contour_resolution, max_landscape_evaluations, landscape_batch_size
    )
    if not np.isfinite(arrow_scale) or arrow_scale < 0.0:
        raise ValueError("arrow_scale must be finite and nonnegative.")
    styles = style_options or ProgressStyleOptions()
    if panel_budget is not None and (
        isinstance(panel_budget, bool)
        or not isinstance(panel_budget, (int, np.integer))
        or panel_budget < 1
    ):
        raise ValueError("panel_budget must be a positive integer.")
    available_pairs = (
        dimension * (dimension - 1) // 2 if selected_pairs is None else len(selected_pairs)
    )
    pair_count = available_pairs
    if panel_budget is not None:
        pair_count = min(pair_count, int(panel_budget) - 1)
    if any(
        len(pair) != 2
        or pair[0] == pair[1]
        or any(
            isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0 or i >= dimension
            for i in pair
        )
        for pair in (() if selected_pairs is None else selected_pairs)
    ):
        raise ValueError("selected_pairs must contain distinct valid zero-based coordinate pairs.")
    panel_count = pair_count + 1
    population_result = result if isinstance(result, PopulationOptimizationResult) else None
    population_frames = (
        _population_iterations(population_result) if population_result and animate else ()
    )
    # The static view draws every retained population before the final one in light grey.
    earlier_populations = (
        np.empty((0, dimension))
        if population_result is None or animate
        else np.vstack(
            [
                population_result.initial_population,
                *(
                    item.population
                    for item in _population_iterations(population_result)
                    if not np.array_equal(item.population, population_result.final_population)
                ),
            ]
        )
    )
    pairs = (
        tuple(islice(combinations(range(dimension), 2), pair_count))
        if selected_pairs is None
        else tuple(islice(selected_pairs, pair_count))
    )
    if show_contour:
        # Every shown pair evaluates its own grid; their sum is checked before the first call.
        _check_landscape_budget(landscape, len(pairs))
    path = result.point_history
    objective_history = result.objective_history
    iteration_coordinates = np.asarray([0, *(item.iteration for item in result.history)])
    order = np.arange(path.shape[0], dtype=np.float64)
    order_norm = _order_norm(path.shape[0])
    dense = path.shape[0] > DENSE_POINTS
    # A dense path shows about ten landmark designs instead of one marker per design, so the
    # path line stays thin and readable; the landmarks keep the iteration order visible.
    stride = int(np.ceil((path.shape[0] - 1) / LANDMARK_COUNT)) if dense else 1
    # Pair-panel path width in points; a dense path is thinner, so its zig-zags stay apart.
    path_width = 1.3 if dense else 1.5
    marked_rows = np.unique(np.append(np.arange(0, path.shape[0], stride), path.shape[0] - 1))
    # A population result records the best design of each generation.
    recorded = "recorded design" if population_result is None else "best design of an iteration"
    marker_label = f"{recorded}, 1 of every {stride}" if stride > 1 else recorded
    # With populations, only the best designs carry the iteration color; the population points
    # are gray (earlier) or white (final).
    color_key = (
        "point color: iteration (light early, dark late)"
        if population_result is None
        else "best-design color: light early, dark late"
    )
    arrow_color = darker_color(item_color(0), 0.6)
    arrow_options = _artist_options(
        {"color": arrow_color, "linewidth": 0.0, "zorder": 4.0}, styles.direction_arrow
    )
    title = algorithm or ""
    if pair_count < available_pairs:
        shown = f"first {pair_count} of {available_pairs} coordinate pairs"
        title = f"{title}, {shown}" if title else shown

    def step_arrow(axis: Axes, first: int, second: int, end: int) -> Artist:
        """Draw the recorded step that ends at path row ``end`` in one projection.

        Parameters
        ----------
        axis : Axes
            Projection axes.
        first, second : int
            Zero-based coordinates of the x and y directions.
        end : int
            Path row with ``1 <= end < len(path)``; the arrow runs from row ``end - 1`` to it.

        Returns
        -------
        Artist
            Arrow in design units; its head width scales with the current display span.
        """
        delta = path[end, [first, second]] - path[end - 1, [first, second]]
        return axis.arrow(
            path[end - 1, first],
            path[end - 1, second],
            delta[0],
            delta[1],
            length_includes_head=True,
            head_width=arrow_scale * max(np.ptp(axis.get_xlim()), np.ptp(axis.get_ylim())),
            **arrow_options,
        )

    # All pairs of three or more variables form the lower triangle of a scatterplot matrix:
    # the panel of (first, second) sits in row second - 1 and column first, so each column
    # shares one variable across and each row one variable up. The objective history fills
    # the empty upper-right corner.
    triangle = (
        column == "full"
        and selected_pairs is None
        and pair_count == available_pairs
        and dimension >= 3
    )
    wide_matrix = triangle and dimension > 6
    # A key above one of three narrow panels can consume the space of its neighbors.
    # Static grids share one key across the figure, as in the triangular layout.
    shared_key = include_legend and not animate and column == "full" and panel_count > 3
    corner_grid: GridSpecFromSubplotSpec | None = None
    with _figure_context(True, column):
        if triangle:
            cells = dimension - 1
            corner = max(1, cells // 2)
            # Beyond five cells the print width leaves too little room for tick labels.
            # Each additional column needs space for a square panel and its margins.
            width = COLUMN_LAYOUTS["full"].width
            if wide_matrix:
                width = 1.65 * cells
            cell = (width - 0.8) / cells
            height = cell * cells + 0.9 + (0.4 if title else 0.0) + (0.4 if shared_key else 0.0)
            figure = plt.figure(figsize=nearest_shape_size(width, min(height, ISO_RATIO * width)))
            engine = figure.get_layout_engine()
            if cells > 5 and isinstance(engine, ConstrainedLayoutEngine):
                # The history has no neighboring axes to reserve its outer margin.
                engine.set(rect=(0.0, 0.0, 0.99, 1.0))
            # A static key spans the figure under its title. The panels then sit in a subfigure,
            # whose layout reserves the key height above all of them, the corner included.
            panels: Figure | SubFigure = (
                cast(SubFigure, figure.subfigures(1, 1)) if shared_key else figure
            )
            grid = panels.add_gridspec(cells, cells)
            # The history sits in the middle cell of a 3 x 2 grid in the corner. Its axis
            # decorations and the animation key stay out of the constrained layout and take the
            # outer rows and the left column (_fit_corner_history), so the key takes height from
            # the history only and the pair panels keep their size and equal gaps. The first
            # ratios are near the final ones, so the animation key chooses its columns for about
            # the final history width. An animation key beside one row of panels (three or four
            # variables) is too tall for that corner, so there the history and its decorations
            # take part in the layout.
            corner_cell = grid[0:corner, corner:cells]
            corner_grid = (
                corner_cell.subgridspec(
                    3, 2, wspace=0.0, hspace=0.0, width_ratios=(1, 7), height_ratios=(3, 6, 1)
                )
                if corner >= 2 or not animate
                else None
            )
            axes = (
                *(panels.add_subplot(grid[second - 1, first]) for first, second in pairs),
                panels.add_subplot(corner_grid[1, 1] if corner_grid is not None else corner_cell),
            )
        else:
            if column == "single":
                # One panel per row. A panel takes about 0.85 of the width in height and its
                # legend about 0.9 inches; two panels fit a 1:2 portrait, more panels make the
                # figure taller.
                rows, columns = panel_count, 1
                width = COLUMN_LAYOUTS["single"].width
                figure = plt.figure(
                    figsize=nearest_shape_size(
                        width,
                        rows * (0.85 * width + 0.9) + (0.3 if title else 0.0),
                        minimum_height=rows * (0.6 * width + 0.9),
                    )
                )
            else:
                rows, columns = _panel_grid(panel_count)
                # Each row needs space for square projections and their coordinate labels.
                # A tall grid can exceed a page. A fixed page height would collapse the axes.
                width = COLUMN_LAYOUTS["full"].width
                height = 0.95 * width / columns * rows + 1.3 + (0.4 if title else 0.0)
                figure = plt.figure(
                    figsize=nearest_shape_size(width, height, minimum_height=1.9 * rows)
                )
            panels = cast(SubFigure, figure.subfigures(1, 1)) if shared_key else figure
            grid = panels.add_gridspec(rows, columns)
            # The objective history takes the rest of the last row, so no cell stays empty.
            last = pair_count % columns if rows > 1 else pair_count
            axes = (
                *(
                    panels.add_subplot(grid[index // columns, index % columns])
                    for index in range(pair_count)
                ),
                panels.add_subplot(grid[rows - 1, last if rows > 1 else pair_count :]),
            )
            # An equal-scaled pair panel is lower than its cell. It sits at the bottom of the
            # cell, so its x axis lies on the line of the x axis of the history beside it.
            for axis in axes[:-1]:
                axis.set_anchor("S")
            if animate and rows > 1 and columns > 1:
                # The animation rebuilds the legends of the two axes on every frame.
                # Reserve their height without reducing the panel widths.
                _place_legend_in_column(axes[0], 0.01)
                _place_legend_in_column(axes[-1], last / columns)
        path_scatters: list[PathCollection] = []
        path_lines: list[Line2D] = []
        end_markers: list[Line2D] = []
        population_scatters: list[PathCollection | None] = []
        arrow_artists: list[Artist | None] = []
        for panel_index, (axis, (first, second)) in enumerate(zip(axes, pairs, strict=False)):
            if show_contour:
                x_grid, y_grid, values, _ = _objective_grid(
                    result,
                    first,
                    second,
                    landscape=landscape,
                    use_design_space_limits=contour_use_design_space_limits,
                )
                _plot_objective_contour(
                    axis,
                    x_grid,
                    y_grid,
                    values,
                    levels=contour_levels,
                    options=styles.contour,
                    # Population results show many markers; a lighter field keeps them apart.
                    light=population_result is not None,
                )
            if population_result is not None:
                population_scatter = axis.scatter(
                    population_result.final_population[:, first],
                    population_result.final_population[:, second],
                    label="final population",
                    **_artist_options(
                        {
                            "facecolors": "none",
                            "edgecolors": NEUTRAL_COLOR,
                            "s": 18.0,
                            "linewidths": 0.7,
                            # Above the path and its white casing, so the casing does not cut
                            # the open circles; below the start ring and the recorded designs.
                            "zorder": 3.05,
                            "clip_on": False,
                            "in_layout": False,
                        },
                        styles.final_population,
                    ),
                )
            else:
                population_scatter = None
            population_scatters.append(population_scatter)
            earlier_scatter = (
                axis.scatter(
                    earlier_populations[:, first],
                    earlier_populations[:, second],
                    label="earlier populations",
                    color=PHASE_COLOR,
                    s=5.0,
                    linewidths=0.0,
                    # Under the path and its casing, above the contour.
                    zorder=1.9,
                    clip_on=False,
                    in_layout=False,
                )
                if earlier_populations.shape[0]
                else None
            )
            line, start, end = _draw_design_path(
                axis,
                path[:, [first, second]],
                path_options=_artist_options(
                    {
                        "marker": "None",
                        "color": item_color(0),
                        "linewidth": path_width,
                        # A white casing keeps the path apart from the grey contour lines, also
                        # in the small pair panels of the triangle.
                        "path_effects": [
                            withStroke(linewidth=path_width + 1.8, foreground="white", alpha=0.9)
                        ],
                    },
                    styles.path,
                ),
                # A population result records the best design of each generation, not the
                # movement of one member.
                label="best-design path" if population_result is not None else "design path",
            )
            end.set_label("final design")
            # The start ring lies below the recorded markers, so the first recorded design
            # stays visible inside the ring.
            start.set_zorder(3.1)
            path_lines.append(cast(Line2D, line))
            end_markers.append(cast(Line2D, end))
            path_scatters.append(
                axis.scatter(
                    path[marked_rows, first],
                    path[marked_rows, second],
                    **_artist_options(
                        {
                            "c": order[marked_rows],
                            "cmap": ORDER_COLORMAP,
                            "norm": order_norm,
                            "label": marker_label,
                            "s": 26.0,
                            "edgecolors": ORDER_EDGE_COLOR,
                            "linewidths": 0.5,
                            "zorder": 3.2,
                            "clip_on": False,
                            "in_layout": False,
                        },
                        styles.optimum_candidate,
                    ),
                )
            )
            axis.set_xlabel(names[first])
            axis.set_ylabel(names[second])
            if triangle:
                # Inner panels share the labels of the bottom row and the left column.
                bottom, left = second == dimension - 1, first == 0
                axis.xaxis.label.set_visible(bottom)
                axis.yaxis.label.set_visible(left)
                axis.tick_params(labelbottom=bottom, labelleft=left)
            if use_design_space_as_axis_limits:
                _set_design_axis_limits(axis, result, first, second)
            # The arrow head scales with the final display limits.
            arrow_artists.append(
                step_arrow(axis, first, second, path.shape[0] - 1)
                if include_arrow and path.shape[0] > 1
                else None
            )
            _set_grid(axis, show_grid)
            if include_legend and panel_index == 0:
                handles: list[Artist] = [line, path_scatters[-1], start, end]
                if population_scatter is not None:
                    handles.append(population_scatter)
                if earlier_scatter is not None:
                    handles.append(earlier_scatter)
                background = None
                if show_contour:
                    background = (
                        _background_note(
                            _scalar_name(result),
                            ", slice through the initial design" if dimension > 2 else "",
                        )
                        + f"\n{color_key}"
                    )
                elif triangle or shared_key:
                    background = color_key
        if include_legend and pairs:
            # One entry names the bounds outline when a shown pair panel draws one.
            bounds = next(
                (
                    patch
                    for axis in axes[: len(pairs)]
                    for patch in axis.patches
                    if patch.get_gid() == BOUNDS_GID
                ),
                None,
            )
            if bounds is not None:
                bounds.set_label("design bounds")
                handles.append(bounds)
            # Every background is drawn now, so one entry can name unavailable values of any pair.
            handles.extend(_unavailable_symbols(axes[: len(pairs)]))
            if not (triangle or shared_key):
                _legend_above(axes[0], handles, title=background, max_columns=3, heading=False)
        objective_axis = axes[-1]
        _plot_objective_history(
            objective_axis,
            iteration_coordinates,
            objective_history,
            label="objective",
            line_type=renderer,
            options=_artist_options(
                {"color": item_color(0), "marker": "None", "alpha": 0.85 if dense else 1.0},
                styles.objective_line,
            ),
        )
        objective_line = next(
            (artist for artist in objective_axis.lines if artist.get_label() == "objective"),
            objective_axis.lines[0],
        )
        # A large matrix shares a key. Distinguish the objective from a solid design path.
        if (
            wide_matrix
            and renderer != "stem"
            and path_lines[0].get_linestyle() == "-"
            and {"linestyle", "ls", "dashes"}.isdisjoint(styles.objective_line or {})
        ):
            objective_line.set_linestyle("--")
        objective_points = objective_axis.scatter(
            iteration_coordinates[marked_rows],
            objective_history[marked_rows],
            c=order[marked_rows],
            cmap=ORDER_COLORMAP,
            norm=order_norm,
            s=26.0,
            edgecolors=ORDER_EDGE_COLOR,
            linewidths=0.5,
            zorder=3.0,
            clip_on=False,
            in_layout=False,
            label=marker_label,
        )
        _set_grid(objective_axis, show_grid)
        if include_legend and (triangle or shared_key):
            # The objective panel legend adds its own lines to the path symbols; one recorded
            # design symbol serves both panels.
            history_handles, _ = objective_axis.get_legend_handles_labels()
            extra = [
                item
                for item in history_handles
                if item is not objective_points and item is not objective_line
            ]
            key_handles = [handles[0], objective_line, *handles[1:], *extra]
            key_labels = [
                str(handles[0].get_label()),
                "objective",
                *(str(item.get_label()) for item in handles[1:]),
                *(str(item.get_label()) for item in extra),
            ]
            if animate:
                # A frame adds its ring entry to the legend of the history (in the corner).
                _legend_above(
                    objective_axis,
                    key_handles,
                    key_labels,
                    # Two lines keep the title within the narrow corner column.
                    title=(
                        background
                        if background is None or "\n" in background
                        else background.replace(" (", "\n(", 1)
                    ),
                    max_columns=3,
                    heading=False,
                    # The legend chooses its columns before the layout pass, when the history is
                    # narrower than its final width. A wider limit keeps two columns, so the key
                    # does not push the first row of pair panels down.
                    width_factor=1.4,
                )
            else:
                # The static key lies under the title, centered on the figure, so the history
                # keeps the whole corner cell.
                # Large matrices have room to separate the two-line note from the key.
                with plt.rc_context({"legend.labelspacing": 0.55} if wide_matrix else {}):
                    key = _figure_legend_above(panels, key_handles, key_labels, max_columns=3)
                if background is not None:
                    key.set_title(background, prop=FontProperties(size=text_size("note")))
                    key.get_title().set_color(NEUTRAL_COLOR)
                    if wide_matrix:
                        key.get_title().set_linespacing(1.5)
        elif include_legend:
            _legend_above(objective_axis)
        if title:
            figure.suptitle(title)

        def omission_counts(frame: int) -> list[ItemCount]:
            """Return the records of rows ``0..frame`` and the members of the shown populations.

            The objective panel omits a record that its axes cannot show; a pair panel omits a
            member with a nonfinite coordinate of its pair.
            """
            stop = frame + 1
            counts = [
                ItemCount.of(
                    "records",
                    *_history_omissions(
                        iteration_coordinates[:stop], objective_history[:stop], renderer
                    ),
                    shared=True,
                )
            ]
            if population_result is not None:
                members: np.ndarray
                if not animate:
                    members = np.vstack([population_result.final_population, earlier_populations])
                elif frame == 0 or not population_frames:
                    members = population_result.initial_population
                else:
                    members = population_frames[
                        min(frame - 1, len(population_frames) - 1)
                    ].population
                columns = sorted({coordinate for pair in pairs for coordinate in pair})
                missing = ~np.isfinite(members[:, columns]).all(axis=1)
                counts.append(ItemCount.of("population members", missing, shared=len(pairs) > 1))
            return counts

        last = objective_history.size - 1
        bound = omission_counts(last)
        if animate:
            for frame in range(last):
                bound = [a.largest(b) for a, b in zip(bound, omission_counts(frame), strict=True)]
        set_omission_note(figure, omission_counts(last), bound=bound)
    _finish_owned_figure(figure)
    if triangle and corner_grid is not None:
        _fit_corner_history(figure, corner_grid, objective_axis, axes[: len(pairs)], pairs)
    if not animate:
        return _finalize_plot(PlotResult(figure, axes), plot_options, "objective_progress.png")
    # Each frame shows the first values of the plotted color data, which are the iteration
    # order by default or caller values; a fixed caller color has no color data.
    scatter_colors = [
        None if scatter.get_array() is None else np.asarray(scatter.get_array())
        for scatter in path_scatters
    ]

    def update(frame: int) -> tuple[Artist, ...]:
        """Reveal the path, the history, and the population through frame ``frame``."""
        stop = frame + 1
        shown_marks = marked_rows < stop
        updated: list[Artist] = []
        for index, ((first, second), scatter, line, population_scatter) in enumerate(
            zip(pairs, path_scatters, path_lines, population_scatters, strict=True)
        ):
            scatter.set_offsets(path[marked_rows[shown_marks]][:, [first, second]])
            colors = scatter_colors[index]
            if colors is not None:
                scatter.set_array(colors[shown_marks])
            line.set_data(path[:stop, first], path[:stop, second])
            # The final-design marker appears with the last recorded design.
            end_markers[index].set_visible(stop == path.shape[0])
            updated.extend((scatter, line, end_markers[index]))
            if population_scatter is not None:
                assert population_result is not None
                population = (
                    population_result.initial_population
                    if frame == 0 or not population_frames
                    else population_frames[min(frame - 1, len(population_frames) - 1)].population
                )
                population_scatter.set_offsets(population[:, [first, second]])
                updated.append(population_scatter)
            existing_arrow = arrow_artists[index]
            if existing_arrow is not None:
                existing_arrow.remove()
                arrow_artists[index] = None
            if include_arrow and stop > 1:
                new_arrow = step_arrow(axes[index], first, second, stop - 1)
                arrow_artists[index] = new_arrow
                updated.append(new_arrow)
        objective_line.set_data(iteration_coordinates[:stop], objective_history[:stop])
        visible_rows = marked_rows[shown_marks]
        objective_points.set_offsets(
            np.column_stack((iteration_coordinates[visible_rows], objective_history[visible_rows]))
        )
        objective_points.set_array(order[visible_rows])
        updated.extend((objective_line, objective_points))
        for artist in objective_axis.collections:
            if isinstance(artist, LineCollection):
                artist.set_segments(
                    [
                        [
                            (iteration_coordinates[i], 0.0),
                            (iteration_coordinates[i], objective_history[i]),
                        ]
                        for i in range(stop)
                    ]
                )
                updated.append(artist)
        figure.suptitle(f"{algorithm or 'Optimization'}, iteration {iteration_coordinates[frame]}")
        set_omission_note(figure, omission_counts(frame), bound=bound)
        return tuple(updated)

    def ringed_update(frame: int) -> tuple[Artist, ...]:
        """Draw one frame and ring its current design in every panel."""
        updated = update(frame)
        for ring, (first, second) in zip(rings, pairs, strict=False):
            _set_marker_offsets(ring, path[frame : frame + 1, [first, second]])
        _set_marker_offsets(rings[-1], [[iteration_coordinates[frame], objective_history[frame]]])
        return (*updated, *rings)

    with _figure_context(True):
        _mark_end_of_run_entries(figure)
        rings = [_current_ring(axis) for axis in axes]
        # One legend entry names the ring, in the objective-history legend.
        _add_legend_entry(axes[-1], rings[-1], "current design")
        return plot_create_gif_video_slider(
            figure, objective_history.size, ringed_update, animation_options=animation_options
        )


def _feasibility(result: OptimizationResult) -> np.ndarray:
    """Return the recorded feasibility of each path row, with unknown rows marked.

    Parameters
    ----------
    result : OptimizationResult
        Result whose path row ``k + 1`` belongs to history record ``k``.

    Returns
    -------
    np.ndarray
        Integer flags, shape (n_path_rows,): 1 feasible, 0 infeasible, -1 unknown. The initial
        row and the rows of records without constraint evidence are unknown.
    """
    flags = np.full(len(result.history) + 1, -1, dtype=np.int64)
    for index, item in enumerate(result.history):
        if isinstance(item, ConstrainedIteration):
            flags[index + 1] = int(bool(np.asarray(item.constraints.feasible()).reshape(-1)[0]))
    return flags


_FEASIBLE_MARKER: dict[str, Any] = {
    "marker": "o",
    "s": 34.0,
    "color": GOOD_COLOR,
    "edgecolors": "white",
    "linewidths": 0.5,
    "zorder": 3.3,
    "clip_on": False,
    "in_layout": False,
}
"""Scatter style of a feasible design: a green filled circle, drawn whole also at an axis limit."""

_INFEASIBLE_MARKER: dict[str, Any] = {
    "marker": "X",
    "s": 34.0,
    "color": BAD_COLOR,
    "edgecolors": darker_color(BAD_COLOR, 0.6),
    "linewidths": 0.5,
    "zorder": 3.3,
    "clip_on": False,
    "in_layout": False,
}
"""Scatter style of an infeasible design: a red cross, a second cue besides the color."""


def _common_tolerance(records: Sequence[ConstrainedIteration]) -> float | None:
    """Return the one feasibility tolerance of every constraint, when they share it.

    Parameters
    ----------
    records : Sequence[ConstrainedIteration]
        Nonempty constraint records; the last one supplies the source tolerances.

    Returns
    -------
    float | None
        The shared tolerance, ``DEFAULT_CONSTRAINT_TOLERANCE`` for sources without one, or None
        when constraints have different tolerances.
    """
    constraints = records[-1].constraints
    values: list[float] = []
    for tolerance, count in (
        (constraints.inequality_tolerance, constraints.inequality.shape[1]),
        (constraints.equality_tolerance, constraints.equality.shape[1]),
    ):
        if count == 0:
            continue
        if tolerance is None:
            values.append(DEFAULT_CONSTRAINT_TOLERANCE)
        else:
            values.extend(float(value) for value in np.asarray(tolerance).reshape(-1))
    unique = set(values)
    return unique.pop() if len(unique) == 1 else None


def _feasibility_note(tolerance: float | None) -> str:
    """Describe the feasibility test of the plotted markers in a legend note.

    Parameters
    ----------
    tolerance : float | None
        Shared tolerance, or None when constraints have their own.

    Returns
    -------
    str
        For example ``"feasible: largest violation at most 1.00e-06"`` in math text.
    """
    if tolerance is None:
        return "feasible: each constraint within its own tolerance"
    return f"feasible: largest violation at most {_number(tolerance, trailing_zeros=False)}"


def _start_constraint_state(
    result: OptimizationResult,
    records: Sequence[ConstrainedIteration],
    evaluate: bool,
) -> tuple[float, bool] | None:
    """Evaluate the constraints at the start design, when the history does not record them.

    Parameters
    ----------
    result : OptimizationResult
        Result whose ``initial_point`` is the start design.
    records : Sequence[ConstrainedIteration]
        Nonempty constraint records; a record of iteration 0 already holds the start.
    evaluate : bool
        False returns None without a constraint evaluation.

    Returns
    -------
    tuple[float, bool] | None
        Largest raw violation and feasibility of the start, or None when ``evaluate`` is False,
        the problem has no constraint sources, or a record of iteration 0 exists.
    """
    if not evaluate or not result.problem.has_constraints or records[0].iteration == 0:
        return None
    values = result.problem.evaluate_constraints(result.initial_point)
    return (
        float(np.asarray(values.violation()).reshape(-1)[0]),
        bool(np.asarray(values.feasible()).reshape(-1)[0]),
    )


def _violation_panel(
    axis: Axes,
    iterations: np.ndarray,
    violation: np.ndarray,
    feasible: np.ndarray,
    styles: ProgressStyleOptions,
    tolerance: float | None,
    *,
    tolerance_label: str,
) -> tuple[Line2D, PathCollection, PathCollection]:
    """Draw the largest constraint violation with feasible and infeasible markers.

    Parameters
    ----------
    axis : Axes
        Target axes.
    iterations : np.ndarray
        Iteration numbers of the constraint records.
    violation : np.ndarray
        Largest raw violation of each record, nonnegative.
    feasible : np.ndarray
        Boolean feasibility of each record under the source tolerances.
    styles : ProgressStyleOptions
        ``violation_history`` styles the line.
    tolerance : float | None
        Shared feasibility tolerance, drawn as a dotted reference line when it is visible, or
        None.
    tolerance_label : str
        Legend entry of the tolerance line. A figure that states the tolerance value elsewhere
        uses a short entry, so the value appears once.

    Returns
    -------
    tuple[Line2D, PathCollection, PathCollection]
        Violation line (the first line of the axes), feasible markers, infeasible markers.

    Notes
    -----
    When the positive violations span more than two decades above the tolerance (or above the
    smallest positive violation), the axis is symmetric logarithmic: linear from zero to that
    threshold and logarithmic above it. Small violations of infeasible designs then stay apart
    from zero.
    """
    (line,) = axis.plot(
        iterations,
        violation,
        **_artist_options(
            {
                "color": NEUTRAL_COLOR,
                "linewidth": 1.1,
                "zorder": 2.0,
                "label": "largest violation",
            },
            styles.violation_history,
        ),
    )
    feasible_points = axis.scatter(
        iterations[feasible],
        violation[feasible],
        label="feasible design",
        **_FEASIBLE_MARKER,
    )
    infeasible_points = axis.scatter(
        iterations[~feasible],
        violation[~feasible],
        label="infeasible design",
        **_INFEASIBLE_MARKER,
    )
    top = float(np.max(violation)) if violation.size else 0.0
    positive = violation[violation > 0.0]
    # Small positive violations of infeasible designs vanish on a linear axis next to large
    # ones. A symmetric logarithmic axis (linear up to the tolerance, logarithmic above it)
    # separates zero, the tolerance, and small violations; its ticks name the decades.
    threshold = tolerance if tolerance is not None and tolerance > 0.0 else None
    if threshold is None and positive.size:
        threshold = float(np.min(positive))
    symmetric_log = bool(
        positive.size and threshold is not None and float(np.max(positive)) > 100.0 * threshold
    )
    if symmetric_log:
        assert threshold is not None
        axis.set_yscale("symlog", linthresh=threshold, linscale=0.6)
        axis.text(
            0.98,
            0.97,
            f"scale: linear up to {_number(threshold, trailing_zeros=False)},\nlogarithmic above",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=text_size("note"),
            color=NEUTRAL_COLOR,
            path_effects=[withStroke(linewidth=2.5, foreground="white")],
        )
    # A tolerance line within one percent of a linear axis lies on the zero line; the note
    # above the panels names the tolerance instead.
    if tolerance is not None and tolerance > 0.0 and (symmetric_log or tolerance > 0.01 * top):
        axis.axhline(
            tolerance,
            color=NEUTRAL_COLOR,
            linestyle=":",
            linewidth=1.0,
            zorder=1.0,
            label=tolerance_label,
        )
    # On the logarithmic axis, one and a half decades of head room keep the scale note clear
    # of the largest value. Without a positive violation, twice the tolerance keeps the
    # tolerance line apart from the zero line.
    if top > 0.0:
        upper = (30.0 if symmetric_log else 1.05) * max(top, tolerance or 0.0)
    else:
        upper = 2.0 * tolerance if tolerance is not None and tolerance > 0.0 else 1.0
        if tolerance is not None and tolerance > 0.0:
            # Ticks at zero and the tolerance, with one shared power of ten at the axis top, as
            # in the other progress views. The top stays free of a tick label, so the factor
            # can end at the axis line, clear of the legend.
            axis.yaxis.set_major_locator(FixedLocator([0.0, tolerance]))
            formatter = ExactDecimalFormatter(useMathText=True)
            formatter.set_powerlimits((-2, 4))
            axis.yaxis.set_major_formatter(formatter)
            axis.yaxis.get_offset_text().set_horizontalalignment("right")
    # A margin below zero keeps the markers and the line at zero apart from the axis line; zero
    # stays the lowest tick. On both scales the margin is 4 % of the drawn span from zero to the
    # top. On the symmetric logarithmic axis it stays in the linear part, so no negative decade
    # gets a tick.
    lower = -0.04 * upper
    if symmetric_log and threshold is not None:
        scale = axis.yaxis.get_transform()
        height = float(scale.transform([upper])[0] - scale.transform([0.0])[0])
        margin = float(scale.inverted().transform([-0.04 * height])[0])
        lower = max(margin, -threshold)
    axis.set_ylim(lower, upper)
    axis.set_ylabel("largest constraint\nviolation")
    _iteration_axis(axis)
    # Empty marker sets stay hidden; see _set_marker_offsets.
    feasible_points.set_visible(bool(np.any(feasible)))
    infeasible_points.set_visible(bool(np.any(~feasible)))
    return line, feasible_points, infeasible_points


@_close_new_figures_on_error
def plot_constraint_optimization_progress(
    result: OptimizationResult,
    *,
    optimization_method: str | None = None,
    design_variable_names: tuple[str, str] | None = None,
    show_contour: bool = True,
    show_constraint_boundaries: bool = True,
    contour_levels: int | Sequence[float] = 10,
    contour_resolution: int = 100,
    contour_use_design_space_limits: bool = True,
    max_landscape_evaluations: int | None = DEFAULT_MAX_LANDSCAPE_EVALUATIONS,
    landscape_batch_size: int | None = None,
    landscape_grid: LandscapeGrid | None = None,
    use_design_space_as_axis_limits: bool = True,
    arrow_scale: float = 0.01,
    include_legend: bool = True,
    evaluate_start_constraints: bool = True,
    style_options: ProgressStyleOptions | None = None,
    animate: bool | None = None,
    animation_options: AnimationOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot the constrained design path beside the objective and violation histories.

    For two variables, the figure has three panels: the design space on the left, and the objective
    history above the largest raw violation on the right (see the module docstring), from zero
    upward. Green filled circles mark feasible designs and red crosses infeasible ones, in all
    three panels. The start is an open circle; an evaluated start has its feasibility marker
    inside it. Optional boundaries are the zero contours of the constraint residuals, and a
    hatched red region shows where an inequality residual is positive on the grid. Other
    dimensions get the two history panels only.

    Parameters
    ----------
    result : OptimizationResult
        Result whose history holds ``ConstrainedIteration`` records.
    optimization_method : str | None
        Figure title. No solver runs.
    design_variable_names : tuple[str, str] | None
        Labels of the two design coordinates; None gives ``$x_{1}$`` and ``$x_{2}$``.
    show_contour : bool
        True draws the objective landscape behind the design panel.
    show_constraint_boundaries : bool
        True draws the zero contour of every inequality and equality residual and shades the
        region where an inequality is violated. The module docstring of
        :mod:`designoptpy.point.plotting.base` states the cost.
    contour_levels : int | Sequence[float]
        Positive number of contour levels, placed at evenly spaced quantiles of the sampled
        values, or the level values in increasing order.
    contour_resolution : int
        Grid points per plotted coordinate, at least 2. A ``landscape_grid`` replaces it.
    contour_use_design_space_limits : bool
        True evaluates the landscape over the bounds; False over the history limits. A
        ``landscape_grid`` replaces it.
    max_landscape_evaluations : int | None
        Largest number of landscape grid points, nonnegative, checked before any callback:
        ``contour_resolution**2``, or the points of ``landscape_grid``. None removes the cap.
    landscape_batch_size : int | None
        Largest number of grid rows per objective, merit, or constraint call, positive. The
        values do not depend on it. None evaluates the grid in one call.
    landscape_grid : LandscapeGrid | None
        Prepared landscape of coordinates ``(0, 1)`` from :func:`objective_landscape`. The
        objective background needs its ``values``; the constraint boundaries are evaluated on its
        points. It requires a two-variable problem. None evaluates the grid.
    use_design_space_as_axis_limits : bool
        True uses the bounds as axis limits; False uses the observed data.
    arrow_scale : float
        Finite nonnegative length of the schematic reference arrow, as a fraction of each
        display span (see Notes).
    include_legend : bool
        True adds legends above the panels, with one entry per constraint kind.
    evaluate_start_constraints : bool
        True evaluates the constraint sources once at the start design, which can run user
        callbacks once more. The violation history then starts at iteration 0, and the start
        gets a feasibility marker. False evaluates nothing, and the violation history starts at
        the first record.
    style_options : ProgressStyleOptions | None
        Overrides of the contour, path, point, and constraint artists.
    animate : bool or None
        None animates unless you supply only ``plot_options``. False gives a static plot.
        Only two-variable problems animate by default.
        True returns an animation that reveals the path one recorded design per frame. It
        requires two variables.
    animation_options : AnimationOptions | None
        Frame rate, slider, export, and pause controls of an animation.
    plot_options : PlotOptions | None
        Styling and export of a static figure. A folder ``save_path`` receives
        ``constraint_progress.png``.

    Returns
    -------
    PlotResult | AnimationController
        The static figure with its design, objective, and violation axes, in that order (the
        design axes only for two variables), or an animation controller.
        An omission note below the panels counts the records that a panel leaves out
        (:func:`~designoptpy.core.plotting.figures.set_omission_note`).

    Raises
    ------
    TypeError
        A landscape keyword has the wrong type.
    ValueError
        The history has no ``ConstrainedIteration`` record; ``animate`` is True or
        ``landscape_grid`` is given for other than two variables; ``arrow_scale`` is negative or
        not finite; the landscape needs more grid
        points than ``max_landscape_evaluations``; ``landscape_grid`` describes other coordinates
        than ``(0, 1)``, or has no values for the objective background; or a landscape value is
        NaN or ``-inf``, or no value is finite.

    Notes
    -----
    The reference arrow is a schematic direction cue, fixed across animation frames; it does not
    join recorded designs. It starts 10 percent of each display span above and right of the lower
    display corner. Let ``d`` run from that corner to the second recorded design and let ``s``
    hold the display spans. The arrow displacement is ``arrow_scale * s * d / ||d||``, so unequal
    spans can change its direction in design units. A zero ``d`` or an ``arrow_scale`` below 0.03
    draws no arrow, because a shorter arrow reads as a stray dash.
    """

    if animate is None:
        animate = result.problem.bounds.dimension == 2 and (
            plot_options is None or animation_options is not None
        )

    landscape = _landscape_settings(
        contour_resolution, max_landscape_evaluations, landscape_batch_size, landscape_grid
    )
    if not np.isfinite(arrow_scale) or arrow_scale < 0.0:
        raise ValueError("arrow_scale must be finite and nonnegative.")
    if landscape_grid is not None and result.problem.bounds.dimension != 2:
        # Only the design panel of a two-variable problem draws a landscape.
        raise ValueError("landscape_grid requires a two-variable problem.")
    records = tuple(item for item in result.history if isinstance(item, ConstrainedIteration))
    if not records:
        raise ValueError("result has no constrained-iteration trace.")
    styles = style_options or ProgressStyleOptions()
    if result.problem.bounds.dimension != 2:
        if animate:
            raise ValueError("animated constrained progress requires exactly two variables.")
        return _constraint_history_plot(
            records,
            optimization_method,
            styles,
            plot_options,
            float(np.asarray(result.objective_history, dtype=np.float64)[0]),
            _start_constraint_state(result, records, evaluate_start_constraints),
        )
    if show_contour or show_constraint_boundaries:
        # The grid size is checked before the first callback, also before the start-constraint
        # call. Without an objective background and without constraints, the grid calls
        # nothing and costs nothing.
        _check_landscape_budget(landscape, int(show_contour or result.problem.has_constraints))
    names = _variable_names(2, design_variable_names)
    path = result.point_history
    flags = _feasibility(result)
    tolerance = _common_tolerance(records)
    objective_values = result.objective_history
    iteration_coordinates = np.asarray([0, *(item.iteration for item in result.history)])
    violation_values = np.asarray([float(item.constraints.violation()[0]) for item in records])
    violation_iterations = np.asarray([item.iteration for item in records])
    violation_feasible = np.asarray(
        [bool(np.asarray(item.constraints.feasible()).reshape(-1)[0]) for item in records],
        dtype=bool,
    )
    record_objectives = np.asarray([item.objective_value for item in records], dtype=np.float64)
    # Path row k + 1 belongs to history record k. Violation values use the same row numbers.
    constrained_frames = np.asarray(
        [
            index + 1
            for index, item in enumerate(result.history)
            if isinstance(item, ConstrainedIteration)
        ]
    )
    start_state = _start_constraint_state(result, records, evaluate_start_constraints)
    if start_state is not None:
        # The evaluated start is path row 0 at iteration 0.
        flags[0] = int(start_state[1])
        violation_values = np.concatenate(([start_state[0]], violation_values))
        violation_iterations = np.concatenate(([0], violation_iterations))
        violation_feasible = np.concatenate(([start_state[1]], violation_feasible))
        record_objectives = np.concatenate(([float(objective_values[0])], record_objectives))
        constrained_frames = np.concatenate(([0], constrained_frames))

    with _figure_context(True):
        # The design space spans the left column; the two histories stack on the right. A 1 x 3
        # strip would be about 2.6:1, wider than the widest figure shape. A square figure gives
        # each history, under its legend, the height of its two-line axis name.
        width = COLUMN_LAYOUTS["full"].width
        figure = plt.figure(figsize=(width, width))
        grid = figure.add_gridspec(2, 2, width_ratios=(1.1, 1.0))
        spatial_axis = figure.add_subplot(grid[:, 0])
        history_axis = figure.add_subplot(grid[0, 1])
        violation_axis = figure.add_subplot(grid[1, 1])
        # The equal-scaled design panel sits at the top of its column, so its note and legend
        # start on the line of the legend of the objective history; the free height stays below.
        spatial_axis.set_anchor("N")
        axes = (spatial_axis, history_axis, violation_axis)
        if show_contour or show_constraint_boundaries:
            # The boundaries use the constraint values that the merit batch of the grid observes.
            x_grid, y_grid, objective_grid, grid_constraints = _objective_grid(
                result,
                0,
                1,
                landscape=landscape,
                use_design_space_limits=contour_use_design_space_limits,
                evaluate_objective=show_contour,
                include_constraints=show_constraint_boundaries and result.problem.has_constraints,
            )
        if show_contour:
            _plot_objective_contour(
                spatial_axis,
                x_grid,
                y_grid,
                objective_grid,
                levels=contour_levels,
                options=styles.contour,
            )
        boundary_symbols: list[Artist] = []
        if show_constraint_boundaries and result.problem.has_constraints:
            assert grid_constraints is not None
            boundary_symbols = _draw_constraint_slice(
                spatial_axis,
                x_grid,
                y_grid,
                grid_constraints.inequality,
                grid_constraints.equality,
                inequality_options=styles.inequality_constraint,
                equality_options=styles.equality_constraint,
            )
        path_line, initial, final_marker = _draw_design_path(
            spatial_axis,
            path[:, :2],
            path_options=_artist_options(
                {"color": item_color(0), "linewidth": 1.3, "marker": "None"},
                styles.path,
            ),
            label="design path",
        )
        final_marker.set_label("final design")
        initial.set(**_artist_options({}, styles.initial_point))
        final = cast(Line2D, final_marker)
        final.set(**_artist_options({}, styles.final_point))
        feasible_points = spatial_axis.scatter(
            path[flags == 1, 0],
            path[flags == 1, 1],
            label="feasible design",
            **_artist_options(_FEASIBLE_MARKER, styles.intermediate_point),
        )
        infeasible_points = spatial_axis.scatter(
            path[flags == 0, 0],
            path[flags == 0, 1],
            label="infeasible design",
            **_INFEASIBLE_MARKER,
        )
        # Designs close to the end overlap; the feasibility of the latest design lies on top,
        # so the marker inside the final diamond tells the final status.
        latest_feasible = spatial_axis.scatter([], [], **{**_FEASIBLE_MARKER, "zorder": 3.45})
        latest_infeasible = spatial_axis.scatter([], [], **{**_INFEASIBLE_MARKER, "zorder": 3.45})

        def show_latest(row: int) -> None:
            """Draw the feasibility marker of path row ``row`` above the earlier markers."""
            point = path[row : row + 1, :2]
            empty_point = np.empty((0, 2))
            _set_marker_offsets(latest_feasible, point if flags[row] == 1 else empty_point)
            _set_marker_offsets(latest_infeasible, point if flags[row] == 0 else empty_point)

        show_latest(path.shape[0] - 1)
        if flags[0] >= 0:
            # A smaller feasibility marker of the evaluated start lies inside its open circle.
            spatial_axis.scatter(
                path[:1, 0],
                path[:1, 1],
                **{**(_FEASIBLE_MARKER if flags[0] == 1 else _INFEASIBLE_MARKER), "s": 18.0}
                | {"zorder": 3.55},
            )
        lower = np.asarray([_design_limits(result, coordinate)[0] for coordinate in range(2)])
        span = np.asarray([np.ptp(_design_limits(result, coordinate)) for coordinate in range(2)])
        start = lower + 0.1 * span
        reference = path[min(1, path.shape[0] - 1)] - lower
        reference_norm = float(np.linalg.norm(reference))
        direction = np.zeros(2) if reference_norm == 0.0 else reference / reference_norm
        # An arrow shorter than three percent of the spans reads as a stray dash, so it is
        # not drawn.
        show_reference = bool(np.any(direction)) and arrow_scale >= 0.03
        reference_arrow = spatial_axis.quiver(
            start[0],
            start[1],
            *(arrow_scale * span * direction),
            angles="xy",
            scale_units="xy",
            scale=1.0,
            label="reference direction (schematic)",
            visible=show_reference,
            **_artist_options({"color": NEUTRAL_COLOR}, styles.direction_arrow),
        )
        feasible_points.set_visible(bool(np.any(flags == 1)))
        infeasible_points.set_visible(bool(np.any(flags == 0)))
        spatial_axis.set_xlabel(names[0])
        spatial_axis.set_ylabel(names[1])
        if use_design_space_as_axis_limits:
            _set_design_axis_limits(spatial_axis, result, 0, 1)
        _set_grid(spatial_axis, True)
        legend_handles: list[Artist] = []
        if include_legend:
            legend_handles = [
                path_line,
                initial,
                feasible_points,
                infeasible_points,
                final,
                *boundary_symbols,
                *_unavailable_symbols((spatial_axis,)),
            ]
            # A static figure lists only the marker kinds that it draws; an animation keeps
            # every entry and fades the absent ones.
            if not animate:
                legend_handles = [
                    artist
                    for artist in legend_handles
                    if artist.get_visible() or artist not in (feasible_points, infeasible_points)
                ]
            if show_reference:
                legend_handles.append(reference_arrow)
            _legend_above(
                spatial_axis,
                legend_handles,
                title=(f"{_background_note(_scalar_name(result))}\n" if show_contour else "")
                + _feasibility_note(tolerance),
                max_columns=3,
                heading=False,
            )

        _plot_objective_history(
            history_axis,
            iteration_coordinates,
            objective_values,
            label="objective",
            options=styles.objective_line,
        )
        objective_line = history_axis.lines[0]
        # Red crosses mark objective values of infeasible designs, which can lie below the
        # final value only because they violate a constraint; green circles mark feasible
        # designs, as in the other two panels.
        objective_good = history_axis.scatter(
            violation_iterations[violation_feasible],
            record_objectives[violation_feasible],
            label="feasible design" if np.any(violation_feasible) else None,
            **_FEASIBLE_MARKER,
        )
        objective_bad = history_axis.scatter(
            violation_iterations[~violation_feasible],
            record_objectives[~violation_feasible],
            label="infeasible design" if np.any(~violation_feasible) else None,
            **_INFEASIBLE_MARKER,
        )
        _set_grid(history_axis, True)
        # The two histories share one iteration axis, so their points line up.
        violation_axis.sharex(history_axis)
        violation_line, violation_good, violation_bad = _violation_panel(
            violation_axis,
            violation_iterations,
            violation_values,
            violation_feasible,
            styles,
            tolerance,
            tolerance_label=(
                "feasibility tolerance"
                if tolerance is None
                else f"feasibility tolerance, {_number(tolerance, trailing_zeros=False)}"
            ),
        )
        _set_grid(violation_axis, True)
        if include_legend:
            _legend_above(history_axis)
            violation_handles, _ = violation_axis.get_legend_handles_labels()
            _legend_above(
                violation_axis,
                [
                    artist
                    for artist in violation_handles
                    if animate
                    or artist.get_visible()
                    or artist not in (violation_good, violation_bad)
                ],
                max_columns=3,
            )
        figure.suptitle(optimization_method or "Constrained optimization")
        # A record is omitted from a history panel when its objective or its violation is not
        # finite. The records only grow with the frame, so the last frame bounds the note.
        record_missing = ~np.isfinite(np.asarray(objective_values, dtype=np.float64))
        record_missing[constrained_frames.astype(int)[~np.isfinite(violation_values)]] = True
        bound = [ItemCount.of("records", record_missing, shared=True)]
        set_omission_note(figure, bound, bound=bound)
    _finish_owned_figure(figure)
    if not animate:
        return _finalize_plot(
            PlotResult(figure, axes),
            plot_options,
            "constraint_progress.png",
            legend_handles={spatial_axis: legend_handles} if include_legend else None,
        )

    def update(frame: int) -> tuple[Artist, ...]:
        """Reveal the path, the objective, and the constraint records through frame ``frame``."""
        stop = frame + 1
        cast(Line2D, path_line).set_data(path[:stop, 0], path[:stop, 1])
        revealed = np.arange(path.shape[0]) < stop
        _set_marker_offsets(feasible_points, path[(flags == 1) & revealed, :2])
        _set_marker_offsets(infeasible_points, path[(flags == 0) & revealed, :2])
        show_latest(stop - 1)
        last = frame == path.shape[0] - 1
        final.set_data(path[-1:, 0] if last else np.empty(0), path[-1:, 1] if last else np.empty(0))
        objective_line.set_data(iteration_coordinates[:stop], objective_values[:stop])
        violation_stop = int(np.count_nonzero(constrained_frames <= frame))
        violation_line.set_data(
            violation_iterations[:violation_stop], violation_values[:violation_stop]
        )
        shown = np.arange(violation_values.size) < violation_stop
        _set_marker_offsets(
            violation_good,
            np.column_stack(
                (
                    violation_iterations[shown & violation_feasible],
                    violation_values[shown & violation_feasible],
                )
            ),
        )
        _set_marker_offsets(
            violation_bad,
            np.column_stack(
                (
                    violation_iterations[shown & ~violation_feasible],
                    violation_values[shown & ~violation_feasible],
                )
            ),
        )
        _set_marker_offsets(
            objective_bad,
            np.column_stack(
                (
                    violation_iterations[shown & ~violation_feasible],
                    record_objectives[shown & ~violation_feasible],
                )
            ),
        )
        _set_marker_offsets(
            objective_good,
            np.column_stack(
                (
                    violation_iterations[shown & violation_feasible],
                    record_objectives[shown & violation_feasible],
                )
            ),
        )
        figure.suptitle(
            f"{optimization_method or 'Constrained optimization'}, "
            f"iteration {iteration_coordinates[frame]}"
        )
        set_omission_note(
            figure,
            [ItemCount.of("records", record_missing[:stop], shared=True)],
            bound=bound,
        )
        return (
            latest_feasible,
            latest_infeasible,
            initial,
            feasible_points,
            infeasible_points,
            final,
            path_line,
            objective_line,
            violation_line,
            violation_good,
            violation_bad,
            objective_bad,
            objective_good,
        )

    with _figure_context(True):
        _mark_end_of_run_entries(figure)
        constraint_rings = (
            _current_ring(spatial_axis),
            _current_ring(history_axis),
            _current_ring(violation_axis),
        )
        _add_legend_entry(history_axis, constraint_rings[1], "current design")

        def ringed_update(frame: int) -> tuple[Artist, ...]:
            """Draw one frame and ring its current design in all three panels."""
            updated = update(frame)
            _set_marker_offsets(constraint_rings[0], path[frame : frame + 1, :2])
            _set_marker_offsets(
                constraint_rings[1],
                [[iteration_coordinates[frame], objective_values[frame]]],
            )
            # The violation panel rings the newest record already reached.
            reached = np.flatnonzero(constrained_frames <= frame)
            _set_marker_offsets(
                constraint_rings[2],
                [[violation_iterations[reached[-1]], violation_values[reached[-1]]]]
                if reached.size
                else np.empty((0, 2)),
            )
            return (*updated, *constraint_rings)

        return plot_create_gif_video_slider(
            figure, path.shape[0], ringed_update, animation_options=animation_options
        )


def _constraint_history_plot(
    records: Sequence[ConstrainedIteration],
    optimization_method: str | None,
    styles: ProgressStyleOptions,
    plot_options: PlotOptions | None,
    start_objective: float,
    start_state: tuple[float, bool] | None,
) -> PlotResult:
    """Plot the objective values and the largest violations of the constraint records.

    Both panels use the stored iteration number of each record, so each value stays attached to
    its design. Green circles mark feasible designs and red crosses infeasible ones.

    Parameters
    ----------
    records : Sequence[ConstrainedIteration]
        Retained constraint records.
    optimization_method : str | None
        Optional method label of the figure.
    styles : ProgressStyleOptions
        ``objective_line`` and ``violation_history`` style the two histories.
    plot_options : PlotOptions | None
        Styling and export of the figure.
    start_objective : float
        Objective of the start design, drawn at iteration 0 as an open circle. On a linear axis,
        a start more than three paddings outside the finite recorded range would flatten the
        history; it is then an open triangle on the axis edge with its value written beside it,
        and a dashed link joins it to the first record. A start at or below zero keeps the
        objective axis linear.
    start_state : tuple[float, bool] | None
        Largest violation and feasibility of the start design, drawn at iteration 0 of the
        violation panel, or None to start the violation history at the first record.

    Returns
    -------
    PlotResult
        The figure with its objective and violation axes, which share the iteration axis.
    """
    iterations = np.asarray([item.iteration for item in records])
    violation = np.asarray([float(item.constraints.violation()[0]) for item in records])
    feasible = np.asarray(
        [bool(np.asarray(item.constraints.feasible()).reshape(-1)[0]) for item in records],
        dtype=bool,
    )
    with _figure_context(True):
        figure, axes_array = plt.subplots(
            1, 2, figsize=figure_size("double_landscape"), sharex=True
        )
        axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
        objectives = np.asarray([item.objective_value for item in records], dtype=np.float64)
        _plot_objective_history(
            axes[0], iterations, objectives, label="objective", options=styles.objective_line
        )
        if np.any(feasible):
            axes[0].scatter(
                iterations[feasible],
                objectives[feasible],
                label="feasible design",
                **_FEASIBLE_MARKER,
            )
        if np.any(~feasible):
            axes[0].scatter(
                iterations[~feasible],
                objectives[~feasible],
                label="infeasible design",
                **_INFEASIBLE_MARKER,
            )
        # A logarithmic axis cannot show a start objective at or below zero.
        if (
            axes[0].get_yscale() == "log"
            and np.isfinite(start_objective)
            and start_objective <= 0.0
        ):
            axes[0].set_yscale("linear")
        finite = objectives[np.isfinite(objectives)]
        low, high = (float(np.min(finite)), float(np.max(finite))) if finite.size else (0.0, 0.0)
        pad = 0.1 * (high - low) if high > low else 0.1 * max(1.0, abs(high))
        # A start far outside the recorded range would flatten a linear history; it then sits
        # on the axis edge with its value written beside it. A logarithmic axis keeps it.
        # Without a finite record or a finite start there is no range to compare.
        off_scale = (
            axes[0].get_yscale() == "linear"
            and finite.size > 0
            and bool(np.isfinite(start_objective))
            and not low - 3.0 * pad <= start_objective <= high + 3.0 * pad
        )
        start_name = (
            "infeasible start" if start_state is not None and not start_state[1] else "start"
        )
        shown_start = start_objective
        if off_scale:
            axes[0].set_ylim(low - pad, high + pad)
            shown_start = high + pad if start_objective > high else low - pad
        axes[0].plot(
            [0],
            [shown_start],
            linestyle="None",
            marker=("^" if start_objective > high else "v") if off_scale else "o",
            markersize=8.0,
            markerfacecolor="white",
            # An infeasible start carries the infeasible color, as in the violation panel.
            markeredgecolor=(
                BAD_COLOR if start_state is not None and not start_state[1] else NEUTRAL_COLOR
            ),
            markeredgewidth=1.5,
            zorder=3.5,
            clip_on=False,
            # The value of an off-scale start stands beside its edge mark (below).
            label=(
                f"{start_name}, {_number(start_objective, trailing_zeros=False)} "
                f"({'above' if start_objective > high else 'below'} scale)"
            )
            if off_scale
            else start_name,
        )
        if off_scale:
            # The value stands beside the edge mark, so the first change reads in the panel.
            axes[0].annotate(
                _number(start_objective, trailing_zeros=False),
                (0.0, shown_start),
                # Inside the panel, beside the edge mark, clear of the tick labels.
                xytext=(9.0, -3.0 if start_objective > high else 3.0),
                textcoords="offset points",
                ha="left",
                va="top" if start_objective > high else "bottom",
                fontsize=text_size("text"),
                color=NEUTRAL_COLOR,
                annotation_clip=False,
            )
        if off_scale and finite.size:
            # A dashed link from the edge mark to the first record keeps the first change
            # visible; the axis break is the dash pattern. Long dashes keep it apart from the
            # dotted final-value line.
            axes[0].plot(
                [0.0, float(iterations[0])],
                [shown_start, float(objectives[0])],
                color=NEUTRAL_COLOR,
                linestyle=(0.0, (5.0, 3.0)),
                linewidth=1.0,
                zorder=2.0,
                clip_on=False,
            )
        tolerance = _common_tolerance(records)
        if start_state is not None:
            iterations = np.concatenate(([0], iterations))
            violation = np.concatenate(([start_state[0]], violation))
            feasible = np.concatenate(([start_state[1]], feasible))
        tolerance_label = (
            "feasibility tolerance"
            if tolerance is None
            else f"feasibility tolerance, {_number(tolerance, trailing_zeros=False)}"
        )
        _violation_panel(
            axes[1],
            iterations,
            violation,
            feasible,
            styles,
            tolerance,
            tolerance_label=tolerance_label,
        )
        _legend_above(axes[0])
        # A drawn tolerance line names the feasibility test; otherwise a note states it.
        tolerance_drawn = any(line.get_label() == tolerance_label for line in axes[1].lines)
        _legend_above(
            axes[1],
            title=None if tolerance_drawn else _feasibility_note(tolerance),
            max_columns=3,
            heading=False,
        )
        figure.suptitle(
            f"{optimization_method or 'Constrained optimization'}, "
            f"{np.asarray(records[-1].point).size} variables: "
            "history panels only"
        )
        # The start and each constraint record; a panel omits one whose objective or violation
        # is not finite.
        start_missing = not np.isfinite(start_objective) or (
            start_state is not None and not np.isfinite(start_state[0])
        )
        record_violation = violation[violation.size - len(records) :]
        missing = np.concatenate(
            ([start_missing], ~(np.isfinite(objectives) & np.isfinite(record_violation)))
        )
        set_omission_note(figure, [ItemCount.of("records", missing, shared=True)])
    _finish_owned_figure(figure)
    return _finalize_plot(PlotResult(figure, axes), plot_options, "constraint_progress.png")
