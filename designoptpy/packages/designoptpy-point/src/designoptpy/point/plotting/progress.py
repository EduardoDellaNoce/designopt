# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw objective and constraint histories beside recorded design trajectories.

Each design panel projects the recorded path onto two design coordinates.
Optional contours evaluate objective or constraint callbacks on coordinate slices.
Animations reveal retained points and population states in sequence.
The plots show recorded optimization progress without executing a solver.

Here, feasible means that the configured optimization constraints are satisfied.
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
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke

from designoptpy.core.plotting.style import (
    BAD_COLOR,
    GOOD_COLOR,
    NEUTRAL_COLOR,
    darker_color,
    item_color,
)
from designoptpy.point.problem import DEFAULT_CONSTRAINT_TOLERANCE
from designoptpy.point.results import (
    ConstrainedIteration,
    OptimizationResult,
    PopulationOptimizationResult,
)

from .animation import AnimationController, AnimationOptions, plot_create_gif_video_slider
from .base import (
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
    _check_landscape_budget,
    _close_new_figures_on_error,
    _current_ring,
    _design_limits,
    _draw_constraint_slice,
    _draw_design_path,
    _figure_context,
    _finalize_plot,
    _finish_owned_figure,
    _history_renderer,
    _iteration_axis,
    _landscape_settings,
    _legend_above,
    _mark_end_of_run_entries,
    _number,
    _objective_grid,
    _order_norm,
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

MAX_TRIANGLE_VARIABLES = 6
"""Largest number of variables whose coordinate pairs form a triangular panel matrix."""


def _panel_grid(panel_count: int, max_columns: int = 3) -> tuple[int, int]:
    """Return the rows and columns of a near-square panel grid.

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
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
    plot_options: PlotOptions | None = None,
    selected_pairs: Sequence[tuple[int, int]] | None = None,
    panel_budget: int | None = None,
) -> PlotResult | AnimationController:
    """Plot pairwise design projections of the recorded path beside the objective history.

    A two-variable result shows one design panel; an ``n``-variable result shows ``n(n-1)/2``.

    Parameters
    ----------
    result : OptimizationResult
        Scalar result providing ``point_history``, ``objective_history``,
        problem bounds, and an objective callback for optional contours.
    algorithm : str | None
        Algorithm label displayed as the figure title. No solver is executed.
    show_contour : bool
        Whether to draw the objective contour background.
    contour_levels : int | Sequence[float]
        Positive number of contour levels, placed at evenly spaced quantiles of the sampled
        values, or the level values in increasing order.
    contour_resolution : int
        Number of grid samples per plotted design dimension, at least two. Each shown pair
        costs ``contour_resolution**2`` callback rows.
    contour_use_design_space_limits : bool
        Whether to evaluate contours over problem bounds instead of history limits.
    max_landscape_evaluations : int | None
        Largest number of landscape grid points, summed over the shown pairs
        (``pairs * contour_resolution**2``), nonnegative, checked before any objective call.
        Default 1,000,000; None removes the cap.
    landscape_batch_size : int | None
        Largest number of grid rows per objective call, positive. Rows are evaluated in
        consecutive blocks; the values do not depend on the block size. None (the default)
        evaluates each pair grid in one call.
    include_legend : bool
        Whether to add a legend above the first design panel and above the objective panel.
    include_arrow : bool
        Whether to draw a direction arrow on the last recorded step.
    arrow_scale : float
        Arrowhead width as a fraction of the larger coordinate display span.
    line_type : HistoryRenderer
        Requested Matplotlib line or trajectory representation.
    use_design_space_as_axis_limits : bool
        Whether to use problem bounds instead of observed data to set axis limits.
    show_grid : bool | str
        Whether to display axes grid lines.
    variable_names : tuple[str, ...] | None
        Optional labels for design variables; default ``$x_{1}$``, ``$x_{2}$``, and so on.
    style_options : ProgressStyleOptions | None
        Per-artist contour, path, point, population, arrow, and objective-line overrides.
    animate : bool
        Whether to return an animated rather than static rendering.
    animation_options : AnimationOptions | None
        Frame rate, slider, export, and pause controls when animated.
    plot_options : PlotOptions | None
        Static grid, title, figure-size, save, and close controls.
        A folder ``save_path`` receives ``objective_progress.png``.
    selected_pairs : sequence of pairs, optional
        Zero-based (first index is 0) coordinate projections to draw; defaults to every unordered
        pair.
    panel_budget : int | None
        Positive maximum of total panels, including objective history, or None for no limit.
        Extra pairs are omitted, and the figure title names how many pairs it shows.

    Returns
    -------
    PlotResult | AnimationController
        Static pairwise projections plus objective history, or a controller
        revealing path, population, arrows, and history through time. The objective axes are
        the last axes.

    Notes
    -----
    The panels fill a grid of up to three columns, design projections first and the objective
    history last. The function uses unordered coordinate pairs unless explicit pairs select
    other projections. It holds coordinates outside each contour pair at their initial values.
    Each background is a fixed coordinate slice; the path projects full recorded designs onto
    that pair. When omitted coordinates change, recorded scalar values generally differ from the
    background at the same projected coordinates.

    Each recorded design is a point whose color gives its iteration, from light (early) to dark
    (late); the objective history uses the same colors, so a point in a projection can be found
    in the history. An open circle marks the start and a dark diamond the final design. Above
    40 recorded designs the path drops its per-point outline. Backgrounds prefer the saved
    ``result.merit_function`` and otherwise evaluate the problem
    objective. A merit value combines objectives into one scalar and applies the saved constraint
    penalty policy. See :class:`~designoptpy.point.results.OptimizationResult` for the
    ``evaluation_options`` contract. Recorded scalar histories follow the method's evaluation policy
    at the full recorded designs. Background evaluations can call user callbacks again; they do not
    alter completed solver counts. The objective panel uses retained iteration numbers and a
    logarithmic axis when its positive values span more than two decades. A panel
    budget limits coordinate views while keeping the objective history. Animation reveals the
    trajectory and, for population results, the corresponding retained populations. Frame indices
    select stored states; axes and iteration captions use the saved completed-iteration identifiers.
    Sparse retention therefore does not renumber completed solver work.
    Unavailable landscape values (``+inf``) are masked and hatched in grey, with the legend entry
    "objective unavailable"; NaN, ``-inf``, or a landscape without a finite value raises
    ``ValueError``. Landscapes larger than ``max_landscape_evaluations`` raise ``ValueError``
    before any objective call.
    """

    dimension = result.problem.bounds.dimension
    names = _variable_names(dimension, variable_names)
    renderer = _history_renderer(line_type)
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
    marked_rows = np.unique(np.append(np.arange(0, path.shape[0], stride), path.shape[0] - 1))
    marker_label = f"recorded design, 1 of every {stride}" if stride > 1 else "recorded design"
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

        The head width scales with the larger of the current x and y display spans.

        Parameters
        ----------
        axis : Axes
            Projection axes receiving the arrow.
        first, second : int
            Zero-based path-coordinate indices for the displayed x and y directions.
        end : int
            Path-row index with 1 <= end < len(path). The arrow runs from row end - 1 to row end.

        Returns
        -------
        Artist
            Arrow in path-coordinate units. Its head width scales with the current display span.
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

    # All pairs of three to six variables form the lower triangle of a scatterplot matrix:
    # the panel of (first, second) sits in row second - 1 and column first, so each column
    # shares one variable across and each row one variable up. The objective history fills
    # the empty upper-right corner.
    triangle = (
        selected_pairs is None
        and pair_count == available_pairs
        and 3 <= dimension <= MAX_TRIANGLE_VARIABLES
    )
    with _figure_context(True):
        if triangle:
            cells = dimension - 1
            corner = max(1, cells // 2)
            figure = plt.figure(
                figsize=(2.7 * cells + 0.8, 2.7 * cells + 0.9 + (0.4 if title else 0.0))
            )
            grid = figure.add_gridspec(cells, cells)
            axes = (
                *(figure.add_subplot(grid[second - 1, first]) for first, second in pairs),
                figure.add_subplot(grid[0:corner, corner:cells]),
            )
        else:
            rows, columns = _panel_grid(panel_count)
            figure = plt.figure(figsize=(4.3 * columns, 4.1 * rows + (0.4 if title else 0.0)))
            grid = figure.add_gridspec(rows, columns)
            # The objective history takes the rest of the last row, so no cell stays empty.
            last = pair_count % columns if rows > 1 else pair_count
            axes = (
                *(
                    figure.add_subplot(grid[index // columns, index % columns])
                    for index in range(pair_count)
                ),
                figure.add_subplot(grid[rows - 1, last if rows > 1 else pair_count :]),
            )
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
                            "zorder": 2.8,
                            "clip_on": False,
                            "in_layout": False,
                        },
                        styles.final_population,
                    ),
                )
            else:
                population_scatter = None
            population_scatters.append(population_scatter)
            line, start, end = _draw_design_path(
                axis,
                path[:, [first, second]],
                path_options=_artist_options(
                    {"marker": "None", "color": item_color(0), "alpha": 0.85 if dense else 1.0},
                    styles.path,
                ),
                # A population result records the best design of each generation, not the
                # movement of one member.
                label="best-so-far design sequence"
                if population_result is not None
                else "design path",
            )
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
                background = None
                if show_contour:
                    background = (
                        f"background: {_scalar_name(result)}"
                        + (", slice through the initial design" if dimension > 2 else "")
                        + "\npoint color: iteration (light early, dark late)"
                    )
                elif triangle:
                    background = "point color: iteration (light early, dark late)"
        if include_legend and pairs:
            # Every background is drawn now, so one entry can name unavailable values of any pair.
            handles.extend(_unavailable_symbols(axes[: len(pairs)]))
            # In the triangle layout one legend above the objective history lists both.
            if not triangle:
                _legend_above(axes[0], handles, title=background, max_columns=2, heading=False)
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
        if include_legend and triangle:
            # The objective panel legend adds its own lines to the path symbols; one recorded
            # design symbol serves both panels.
            # The objective line has the style of the design path, so one entry names both.
            history_handles, _ = objective_axis.get_legend_handles_labels()
            extra = [
                item
                for item in history_handles
                if item is not objective_points and item is not objective_line
            ]
            _legend_above(
                objective_axis,
                [*handles, *extra],
                [
                    "design path (pair panels), objective (history)",
                    *(str(item.get_label()) for item in handles[1:]),
                    *(str(item.get_label()) for item in extra),
                ],
                title=background,
                max_columns=3,
                heading=False,
            )
        elif include_legend:
            _legend_above(objective_axis)
        if title:
            figure.suptitle(title)
    _finish_owned_figure(figure)
    if not animate:
        return _finalize_plot(PlotResult(figure, axes), plot_options, "objective_progress.png")
    # Each frame shows the first values of the plotted color data, which are the iteration
    # order by default or caller values; a fixed caller color has no color data.
    scatter_colors = [
        None if scatter.get_array() is None else np.asarray(scatter.get_array())
        for scatter in path_scatters
    ]

    def update(frame: int) -> tuple[Artist, ...]:
        """Draw the recorded data for one animation frame.

        Parameters
        ----------
        frame : int
            Zero-based (first index is 0) animation frame index.

        Returns
        -------
        tuple[Artist, ...]
            Path, population, objective-history, and arrow artists modified for this frame.

        Notes
        -----
        The callback reveals the recorded path and objective values through the selected frame.
        It uses stored iteration identifiers for the objective axis and aligned population
        frames. It reuses shared projection artists and replaces only the current displacement
        arrows. This callback stays nested because it shares artist lists, path data, and
        coordinate pairs.
        """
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
        return tuple(updated)

    def ringed_update(frame: int) -> tuple[Artist, ...]:
        """Draw one frame and ring its current design in every panel.

        Parameters
        ----------
        frame : int
            Zero-based (first index is 0) animation frame index.

        Returns
        -------
        tuple[Artist, ...]
            Artists of :func:`update` and the current-design rings.
        """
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
        row and rows of records without constraint evidence are unknown.

    Notes
    -----
    Feasibility uses the source tolerances of each constraint
    (``ConstraintValues.feasible``), so a design with a small positive raw violation can be
    feasible.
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
    return f"feasible: largest violation at most {_number(tolerance)}"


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
        Nonempty constraint records; a record with iteration 0 already holds the start.
    evaluate : bool
        False returns None without a constraint evaluation.

    Returns
    -------
    tuple[float, bool] | None
        Largest raw violation (``ConstraintValues.violation``) and feasibility under the
        source tolerances (``ConstraintValues.feasible``) of the start, or None when
        ``evaluate`` is False, the problem has no constraint sources, or a record of iteration 0
        exists.

    Notes
    -----
    Solvers record constraint values for the designs that they accept, not for the start.
    One call of the constraint sources at the start design (``evaluate_constraints``) gives
    the violation at iteration 0, so the violation history starts where the objective
    history starts. The call can run user callbacks once more; it does not change the solver
    counts in the result.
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

    Notes
    -----
    When the positive violations span more than two decades above the tolerance (or above the
    smallest positive violation), the axis is symmetric logarithmic: linear from zero to that
    threshold and logarithmic above it. Small violations of infeasible designs then stay
    apart from zero.

    Returns
    -------
    tuple[Line2D, PathCollection, PathCollection]
        Violation line (the first line of the axes), feasible markers, infeasible markers.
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
            f"scale: linear up to {_number(threshold)},\nlogarithmic above",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=0.85 * plt.rcParams["font.size"],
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
    # of the largest value.
    axis.set_ylim(
        0.0, (30.0 if symmetric_log else 1.05) * max(top, tolerance or 0.0) if top > 0.0 else 1.0
    )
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
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot constrained spatial progress and objective and violation histories.

    Parameters
    ----------
    result : OptimizationResult
        Constrained result whose history contains ``ConstrainedIteration``
        residual matrices alongside accepted design/objective history.
    optimization_method : str | None
        Method label displayed as the figure title. No solver is executed.
    design_variable_names : tuple[str, str] | None
        Labels for the plotted design coordinates; default ``$x_{1}$`` and ``$x_{2}$``.
    show_contour : bool
        Whether to draw the objective contour background.
    show_constraint_boundaries : bool
        Whether to draw zero contours for every inequality and equality residual through
        ``plot_constraint_boundaries_2d``, and shade the region where an inequality is
        violated.
    contour_levels : int | Sequence[float]
        Positive number of contour levels, placed at evenly spaced quantiles of the sampled
        values, or the level values in increasing order.
    contour_resolution : int
        Number of grid samples per plotted design dimension, at least two. The grid costs
        ``contour_resolution**2`` callback rows. A ``landscape_grid`` replaces it.
    contour_use_design_space_limits : bool
        Whether to evaluate contours over problem bounds instead of history limits. A
        ``landscape_grid`` replaces it.
    max_landscape_evaluations : int | None
        Largest number of landscape grid points, nonnegative, checked before any callback:
        ``contour_resolution**2``, or the points of ``landscape_grid``. Default 1,000,000;
        None removes the cap.
    landscape_batch_size : int | None
        Largest number of grid rows per objective, merit, or constraint call, positive. Rows
        are evaluated in consecutive blocks; the values do not depend on the block size. None
        (the default) evaluates the grid in one call.
    landscape_grid : LandscapeGrid | None
        Prepared landscape of coordinates ``(0, 1)`` from :func:`objective_landscape`, drawn
        instead of evaluating the objective (two variables only). The objective background
        needs its ``values``; the constraint boundaries are evaluated on its points and
        ignore the values. None (the default) evaluates the grid.
    use_design_space_as_axis_limits : bool
        Whether to use problem bounds instead of observed data to set axis limits.
    arrow_scale : float
        Scale for the static schematic reference arrow, relative to each coordinate display span.
        The function normalizes the lower-corner-to-second-retained-point direction, then
        stretches its components by these spans.
    include_legend : bool
        Whether to add legends above the panels, including one entry per constraint kind.
    evaluate_start_constraints : bool
        True (the default) evaluates the constraint sources once at the start design, which no
        solver record holds. The violation history then starts at iteration 0, and the start
        gets a feasibility marker. The evaluation can run user callbacks once more. False
        evaluates nothing; the violation history then starts at the first record.
    style_options : ProgressStyleOptions | None
        Per-artist overrides for contour, path, point, and constraint artists.
    animate : bool
        Whether to return an animated rather than static rendering.
    animation_options : AnimationOptions | None
        Frame rate, slider, export, and pause controls when animated.
    plot_options : PlotOptions | None
        Static grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult | AnimationController
        Static design-space, objective-history, and violation-history axes (in that order) for
        two variables, objective and violation axes otherwise, or a controller revealing the
        accepted constrained path by iteration.

    Notes
    -----
    The function uses retained constraint records to calculate the raw largest constraint
    violation: the largest positive inequality residual or absolute equality residual, with zero
    tolerance allowance (``ConstraintValues.violation``). A positive raw violation can coexist with
    feasibility accepted under nonzero source tolerances. Residual units and scaling affect this
    value; it need not equal the solver merit or recovery objective. Recovery instead sums
    positive inequalities and squared equality residuals. The displayed measure preserves the
    recorded residual values. The violation axis starts at zero.

    Green filled circles mark designs that are feasible under the source tolerances
    (``ConstraintValues.feasible``), and red crosses mark infeasible ones, in all three
    panels. The start is an open circle; with
    ``evaluate_start_constraints`` its evaluated feasibility marker lies inside it.
    Two-variable results show spatial progress beside the objective and violation histories.
    Other dimensions support static history panels only. Animation requires exactly two
    variables. Optional boundaries are zero contours of each constraint residual; the hatched
    red region is where at least one inequality residual is positive on the grid.
    Backgrounds prefer the saved ``result.merit_function`` and otherwise evaluate the problem
    objective. A merit value combines
    objectives into one scalar and applies the saved constraint penalty policy. See
    :class:`~designoptpy.point.results.OptimizationResult` for the ``evaluation_options`` contract.
    Recorded scalar histories follow the method's evaluation policy at the full recorded designs.
    Background evaluations can call user callbacks again; they do not alter completed solver counts.
    The constraint boundaries use one constraint evaluation of the grid; with a merit background,
    it is the evaluation of the merit batch. Each constraint callback runs once per grid row.
    The reference arrow starts at ten percent of each coordinate span above the lower display
    corner. It is drawn only when ``arrow_scale`` is at least 0.03, because a shorter arrow
    reads as a stray dash. Let ``d`` run from that corner to the second retained path point and
    let ``s`` contain the display spans. The arrow displacement is
    ``arrow_scale * s * d / ||d||``; a zero direction gives zero displacement. This arrow
    remains fixed across animation frames and does not connect accepted iterates. With unequal
    spans, component-wise stretching can change the arrow's direction in design units. The
    method name labels the figure; it does not start a solver.
    Unavailable landscape values (``+inf``) are masked and hatched in grey, with the legend entry
    "objective unavailable"; NaN, ``-inf``, or a landscape without a finite value raises
    ``ValueError``. A landscape larger than ``max_landscape_evaluations`` raises ``ValueError``
    before any callback.
    """

    landscape = _landscape_settings(
        contour_resolution, max_landscape_evaluations, landscape_batch_size, landscape_grid
    )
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
    if not np.isfinite(arrow_scale) or arrow_scale < 0.0:
        raise ValueError("arrow_scale must be finite and nonnegative.")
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
        figure, axes_array = plt.subplots(
            1, 3, figsize=(13.0, 5.8 if animate else 5.0), width_ratios=(1.1, 1.0, 1.0)
        )
        axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
        spatial_axis, history_axis, violation_axis = axes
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
            """Draw the feasibility marker of path row ``row`` above the earlier markers.

            Parameters
            ----------
            row : int
                Zero-based path row of the latest shown design.

            Returns
            -------
            None
                The function updates the two top-layer markers in place.
            """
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
            if show_reference:
                legend_handles.append(reference_arrow)
            _legend_above(
                spatial_axis,
                legend_handles,
                title=(f"background: {_scalar_name(result)}\n" if show_contour else "")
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
            # The design-panel note states the tolerance value.
            tolerance_label="feasibility tolerance",
        )
        _set_grid(violation_axis, True)
        if include_legend:
            _legend_above(history_axis)
            _legend_above(violation_axis, max_columns=3)
        figure.suptitle(optimization_method or "Constrained optimization")
    _finish_owned_figure(figure)
    if not animate:
        return _finalize_plot(
            PlotResult(figure, axes),
            plot_options,
            "constraint_progress.png",
            legend_handles={spatial_axis: legend_handles} if include_legend else None,
        )

    def update(frame: int) -> tuple[Artist, ...]:
        """Draw the recorded data for one animation frame.

        Parameters
        ----------
        frame : int
            Zero-based (first index is 0) animation frame index.

        Returns
        -------
        tuple[Artist, ...]
            Start, feasible, infeasible, final, path, objective, and violation artists.

        Notes
        -----
        The callback reveals the path and objective prefix, then includes only constraint records
        already reached. Constraint frame positions preserve alignment when the history mixes
        record types. Stored iteration identifiers preserve completed-work coordinates when
        retention is sparse. This callback stays nested because it shares paths, histories, frame
        maps, and artists.
        """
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
            """Draw one frame and ring its current design in all three panels.

            Parameters
            ----------
            frame : int
                Zero-based (first index is 0) animation frame index.

            Returns
            -------
            tuple[Artist, ...]
                Artists of the frame update and the three current-design rings.
            """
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
    """Plot recorded objective values and largest constraint violations.

    The function draws objective values associated with retained constraint records beside their
    largest constraint violations (``ConstraintValues.violation``). It uses each record's stored
    iteration identifier for objective and violation histories. Complete records keep their
    evidence attached to the same design. Green circles mark feasible designs and red crosses
    infeasible ones in both panels.

    Parameters
    ----------
    records : Sequence[ConstrainedIteration]
        Selected records with aligned objectives, residuals, and retained iteration identifiers.
    optimization_method : str | None
        Optional method label for the figure.
    styles : ProgressStyleOptions
        ``objective_line`` and ``violation_history`` style the two histories.
    plot_options : PlotOptions | None
        Scoped formatting and output controls.
    start_objective : float
        Objective of the start design, drawn at iteration 0 as an open circle, as in the
        two-variable view. On a linear axis, a start more than three paddings outside the
        finite recorded range would flatten the history. It is then drawn as an open triangle
        on the axis edge, and its legend entry states its value. A start at or below zero keeps the
        objective axis linear.
    start_state : tuple[float, bool] | None
        Largest violation and feasibility of the start design, drawn at iteration 0 of the
        violation panel, or None to start the violation history at the first record.

    Returns
    -------
    PlotResult
        Objective and violation histories against the same retained iteration coordinates.
    """
    iterations = np.asarray([item.iteration for item in records])
    violation = np.asarray([float(item.constraints.violation()[0]) for item in records])
    feasible = np.asarray(
        [bool(np.asarray(item.constraints.feasible()).reshape(-1)[0]) for item in records],
        dtype=bool,
    )
    with _figure_context(True):
        figure, axes_array = plt.subplots(1, 2, figsize=(9.4, 4.4), sharex=True)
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
            # The legend states an off-scale start value, clear of every line in the panel.
            label=f"start, {_number(start_objective)} (off scale, at the edge; dashed link)"
            if off_scale
            else "start",
        )
        if off_scale and finite.size:
            # A dashed link from the edge mark to the first record keeps the first change
            # visible; the axis break is the dash pattern.
            axes[0].plot(
                [0.0, float(iterations[0])],
                [shown_start, float(objectives[0])],
                color=NEUTRAL_COLOR,
                linestyle=(0.0, (2.0, 2.0)),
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
            else f"feasibility tolerance, {_number(tolerance)}"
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
    _finish_owned_figure(figure)
    return _finalize_plot(PlotResult(figure, axes), plot_options, "constraint_progress.png")
