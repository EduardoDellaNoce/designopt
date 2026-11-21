# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw result dashboards, objective contours, and Pareto fronts from recorded results.

Dashboards combine recorded designs and objective values with optional callback evaluations.
Display limits and normalization can use observed data when problem bounds are infinite.
Pareto plots show designs whose objective vectors are not dominated by other archived designs.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
from mpl_toolkits.mplot3d.axes3d import Axes3D

from designoptpy.core.plotting.style import NEUTRAL_COLOR, PHASE_COLOR, darker_color, item_color
from designoptpy.point.differentiation import finite_difference_gradient
from designoptpy.point.problem import Bounds, ConstraintValues
from designoptpy.point.results import MultiobjectiveOptimizationResult, OptimizationResult

from .base import (
    _MARKERS,
    DEFAULT_MAX_LANDSCAPE_EVALUATIONS,
    DENSE_POINTS,
    ORDER_COLORMAP,
    HistoryRenderer,
    LandscapeGrid,
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    _artist_options,
    _batch_values,
    _check_landscape_budget,
    _check_landscape_values,
    _close_new_figures_on_error,
    _constraint_grids,
    _design_limits,
    _draw_constraint_slice,
    _draw_design_path,
    _field_colorbar,
    _figure_context,
    _finalize_plot,
    _finish_owned_figure,
    _finite_limits,
    _history_renderer,
    _iteration_axis,
    _landscape_batches,
    _landscape_settings,
    _LandscapeKeywords,
    _legend_above,
    _mark_infeasible_history,
    _number,
    _objective_grid,
    _plot_history,
    _plot_objective,
    _plot_objective_contour,
    _plot_objective_history,
    _plot_variable_histories,
    _scalar_name,
    _set_design_axis_limits,
    _set_grid,
    _target_axes,
    _unavailable_symbols,
    _variable_names,
)

SURFACE_COLORMAP = LinearSegmentedColormap.from_list("designopt_surface", ["#E8EDF2", "#3F5368"])
"""Single-hue slate map of a three-dimensional objective surface: light is low, dark is high."""

_CONTOUR_LANDSCAPE_KEYWORDS = _LandscapeKeywords(
    "grid_relative_step_size",
    "raise grid_relative_step_size",
    "max_landscape_evaluations",
    "landscape_batch_size",
)
"""Landscape keyword names of the standalone contour, whose grid size follows its step."""


@_close_new_figures_on_error
def plot_results(
    result: OptimizationResult,
    *,
    variable_names: tuple[str, ...] | None = None,
    show_contour: bool = True,
) -> PlotResult:
    """Plot design-variable and objective histories for any optimizer result.

    Parameters
    ----------
    result : OptimizationResult
        Scalar result providing ``point_history`` and ``objective_history``;
        its problem supplies bounds and the objective for an optional contour.
    variable_names : tuple[str, ...] | None
        Optional labels for design variables. The default labels are ``$x_{1}$``,
        ``$x_{2}$``, and so on.
    show_contour : bool
        Whether to draw the objective contour background. Missing bounds use
        finite display limits derived from the recorded trajectory.

    Returns
    -------
    PlotResult
        Figure with design-variable and objective-history axes and, for a
        two-variable problem when requested, a contour/path axis.

    Notes
    -----
    This is the quick summary view. ``plot_point_optimization_results`` draws the full dashboard.
    The plot uses retained iteration numbers for the design and objective histories. The
    objective panel adds a dotted line at the final value; a positive objective history that
    spans more than two decades uses a logarithmic axis. For a two-variable result, the optional
    third panel evaluates a 100-by-100 objective grid (within the default cap
    ``DEFAULT_MAX_LANDSCAPE_EVALUATIONS``). Unavailable (``+inf``) values are left out and
    hatched in grey ("objective unavailable"); NaN, ``-inf``, or a grid without a finite value
    raises ``ValueError``. It draws 12 contour levels at value
    quantiles over a light field, shades the region where an inequality constraint is
    violated, draws each constraint's zero contour, and overlays the recorded path from its
    start (open circle) to its final design (diamond). Backgrounds prefer the saved
    ``result.merit_function`` and otherwise evaluate the problem objective. A merit value
    combines objectives into one scalar and applies the saved constraint penalty policy. See
    :class:`~designoptpy.point.results.OptimizationResult` for the ``evaluation_options`` contract.
    Recorded scalar histories follow the method's evaluation policy at the full recorded designs.
    Background evaluations can call user callbacks again; they do not alter completed solver counts.
    The constraint boundaries use one constraint evaluation of the grid; with a merit background,
    it is the evaluation of the merit batch. Each constraint callback runs once per grid row.
    """

    dimension = result.problem.bounds.dimension
    if variable_names is not None and len(variable_names) != dimension:
        raise ValueError("variable_names must match the problem dimension.")
    names = _variable_names(dimension, variable_names)
    panel_count = 3 if dimension == 2 and show_contour else 2
    history = result.point_history
    iterations = np.asarray([0, *(item.iteration for item in result.history)])
    with _figure_context(True):
        figure, axes_array = plt.subplots(1, panel_count, figsize=(4.4 * panel_count, 4.3))
        axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
        _plot_variable_histories(axes[0], iterations, history, names)
        axes[0].set_ylabel("design variable")
        _iteration_axis(axes[0])
        _legend_above(axes[0])
        _plot_objective_history(axes[1], iterations, result.objective_history, label="objective")
        _mark_infeasible_history(axes[1], result)
        _legend_above(axes[1])
        if panel_count == 3:
            axis = axes[2]
            landscape = _landscape_settings(100, DEFAULT_MAX_LANDSCAPE_EVALUATIONS, None)
            _check_landscape_budget(landscape, 1)
            x_grid, y_grid, values, grid_constraints = _objective_grid(
                result,
                0,
                1,
                landscape=landscape,
                use_design_space_limits=True,
                include_constraints=result.problem.has_constraints,
            )
            _plot_objective_contour(axis, x_grid, y_grid, values, levels=12, options=None)
            symbols: list[Artist] = []
            if grid_constraints is not None:
                symbols = _draw_constraint_slice(
                    axis,
                    x_grid,
                    y_grid,
                    grid_constraints.inequality,
                    grid_constraints.equality,
                    inequality_options=None,
                    equality_options=None,
                )
            path_artists = _draw_design_path(axis, history[:, :2], path_options=None)
            axis.set_xlabel(names[0])
            axis.set_ylabel(names[1])
            # The bounds as limits, with equal scaling for comparable spans.
            _set_design_axis_limits(axis, result, 0, 1)
            _legend_above(
                axis,
                [*path_artists, *symbols, *_unavailable_symbols((axis,))],
                title=f"background: {_scalar_name(result)}",
                heading=False,
            )
    _finish_owned_figure(figure)
    return PlotResult(figure=figure, axes=axes)


@_close_new_figures_on_error
def plot_point_optimization_results(
    result: OptimizationResult,
    *,
    design_variable_names: tuple[str, ...] | None = None,
    show_contour: bool = True,
    show_surface: bool = True,
    show_surface_scatter: bool = False,
    show_constraints: bool = True,
    constraint_function: Callable[[np.ndarray], object] | None = None,
    contour_levels: int | Sequence[float] = 10,
    contour_resolution: int = 100,
    contour_use_design_space_limits: bool = True,
    max_landscape_evaluations: int | None = DEFAULT_MAX_LANDSCAPE_EVALUATIONS,
    landscape_batch_size: int | None = None,
    landscape_grid: LandscapeGrid | None = None,
    use_design_space_as_axis_limits: bool = True,
    line_type: HistoryRenderer = "line",
    subplot_structure: Literal["horizontal", "vertical", "grid"] = "grid",
    gradient_arrow_scale: float = 0.25,
    make_individual_design_variable_plots: bool = False,
    make_normalized_design_variable_plots: bool = False,
    style_options: ProgressStyleOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Draw a dashboard of scalar optimization histories and optional spatial views.

    Parameters
    ----------
    result : OptimizationResult
        Scalar result providing design/objective histories, problem bounds,
        objective callback, and optional nonlinear constraints.
    design_variable_names : tuple[str, ...] | None
        Labels for the plotted design coordinates. The default labels are ``$x_{1}$``,
        ``$x_{2}$``, and so on.
    show_contour : bool
        Whether to draw the objective contour background.
    show_surface : bool
        Add a three-dimensional objective surface for a two-variable problem.
    show_surface_scatter : bool
        Overlay sampled objective-history points on the surface panel.
    show_constraints : bool
        Draw zero-level constraint boundaries on the two-dimensional contour panel, and shade
        the region where an inequality constraint is violated.
    constraint_function : Callable[[np.ndarray], object] | None
        Callback returning inequalities or an ``(inequality, equality)`` pair. If omitted, the plot
        uses the problem constraints.
    contour_levels : int | Sequence[float]
        Positive number of contour levels, placed at evenly spaced quantiles of the sampled
        values, or the level values in increasing order.
    contour_resolution : int
        Number of grid samples per plotted design dimension, at least two. The landscape costs
        ``contour_resolution**2`` callback rows. A ``landscape_grid`` replaces it.
    contour_use_design_space_limits : bool
        Evaluate contours over finite problem bounds instead of history limits.
        Missing bounds use the recorded trajectory with five percent padding;
        constant trajectories receive a small finite fallback span. A ``landscape_grid``
        replaces it.
    max_landscape_evaluations : int | None
        Largest number of landscape grid points, nonnegative, checked before any callback:
        ``contour_resolution**2``, or the points of ``landscape_grid``. Default 1,000,000;
        None removes the cap.
    landscape_batch_size : int | None
        Largest number of grid rows per callback call (objective, merit, and constraint
        callbacks, also ``constraint_function``), positive. Rows are evaluated in consecutive
        blocks; the values do not depend on the block size. None (the default) evaluates the
        grid in one call.
    landscape_grid : LandscapeGrid | None
        Prepared landscape of coordinates ``(0, 1)`` from :func:`objective_landscape`, drawn
        instead of evaluating the objective. The contour and the surface need its ``values``.
        Constraint boundaries are still evaluated on its points. None (the default) evaluates
        the grid.
    use_design_space_as_axis_limits : bool
        Use finite problem bounds to set axis limits, substituting finite
        trajectory extents for missing bounds without changing the problem.
    line_type : HistoryRenderer
        Requested Matplotlib line or trajectory representation.
    subplot_structure : Literal['horizontal', 'vertical', 'grid']
        Arrange panels in a row, column, or two-column grid (the default). All panels share
        one figure. The grid keeps every panel readable at one-page width; a row of four or
        more panels shrinks the equal-scale design slice.
    gradient_arrow_scale : float
        Nonnegative scale for the schematic finite-difference gradient arrow on the contour, drawn
        at the start design.
        The plot normalizes the gradient, then stretches each component by its coordinate grid
        span and this scale.
    make_individual_design_variable_plots : bool
        Add value and final-value difference panels for each design variable. The difference
        panels share one y scale.
    make_normalized_design_variable_plots : bool
        Add combined normalized-value and normalized-error panels. Coordinates
        with two finite bounds use the bound interval. Other coordinates use
        their observed history range, identified in the legend. Fixed bounds
        and constant unbounded histories map to zero.
    style_options : ProgressStyleOptions | None
        Per-artist overrides for paths, points, gradients, populations, and contours.
    plot_options : PlotOptions | None
        Finalization controls for grid visibility, title, size, saving, and closing.

    Returns
    -------
    PlotResult
        Dashboard figure and all generated data axes.

    Notes
    -----
    The objective panel shows the objective history and a dotted line at its final value; a
    positive history that spans more than two decades uses a logarithmic axis. History error
    curves use the final recorded value minus each earlier value. These errors describe change
    relative to the final design, not error relative to a known optimum. Normalize
    finite-bound coordinates by their bound interval and other coordinates by their observed range.
    Fixed intervals and constant histories map to zero. Contour and surface grids respect actual
    bounds even when display limits include padding. The contour panel draws the objective as a
    light field with contour lines and a colorbar. Backgrounds prefer the saved
    ``result.merit_function`` and otherwise evaluate the problem objective. A merit value combines
    objectives into one scalar and applies the saved constraint penalty policy; the colorbar then
    names the merit. See
    :class:`~designoptpy.point.results.OptimizationResult` for the ``evaluation_options`` contract.
    Recorded scalar histories follow the method's evaluation policy at the full recorded designs.
    Background evaluations can call user callbacks again; they do not alter completed solver counts.
    Without ``constraint_function``, the constraint boundaries use one constraint evaluation of the
    grid; with a merit background, it is the evaluation of the merit batch. Each constraint
    callback runs once per grid row.
    The arrow starts at the start design (the first recorded design, clipped to the grid). Let
    ``g`` be the finite-difference gradient there and ``s`` contain the coordinate grid spans. The
    arrow displacement is ``gradient_arrow_scale * s * g / ||g||``, shortened when its head would
    leave the grid. A zero gradient produces a zero displacement. Without an objective contour,
    or with a zero scale, the arrow has zero length.
    Equal spans preserve the gradient direction in design units. Unequal spans can change it. The
    arrow is a schematic direction cue; its displacement is not a recorded solver step.
    The arrow evaluates finite differences of the plotted scalar also with a ``landscape_grid``;
    ``gradient_arrow_scale=0`` or ``show_contour=False`` avoids these calls.

    Unavailable landscape values (``+inf``) are masked: levels, field, and colorbar use the
    finite values, a grey cross hatch with the legend entry "objective unavailable" covers the
    unavailable points, and the surface has holes there.

    Raises
    ------
    TypeError
        A landscape keyword has the wrong type.
    ValueError
        An option is outside its domain, the landscape needs more points than
        ``max_landscape_evaluations``, ``landscape_grid`` describes other coordinates than
        ``(0, 1)`` or lacks the values that the contour or the surface needs, or a landscape
        value is NaN or ``-inf`` or no value is finite.
    """

    dimension = result.problem.bounds.dimension
    if not np.isfinite(gradient_arrow_scale) or gradient_arrow_scale < 0.0:
        raise ValueError("gradient_arrow_scale must be finite and nonnegative.")
    landscape = _landscape_settings(
        contour_resolution, max_landscape_evaluations, landscape_batch_size, landscape_grid
    )
    has_constraints = show_constraints and (
        constraint_function is not None or result.problem.has_constraints
    )
    history = result.point_history
    names = _variable_names(dimension, design_variable_names)
    renderer = _history_renderer(line_type)
    normalized_structure = subplot_structure.casefold()
    if normalized_structure not in {"horizontal", "vertical", "grid"}:
        raise ValueError("subplot_structure must be 'horizontal', 'vertical', or 'grid'.")
    styles = style_options or ProgressStyleOptions()

    # Choose the panels first; the figure layout depends on their number.
    panels: list[tuple[str, int | None]] = [("design_history", None), ("objective_history", None)]
    if make_normalized_design_variable_plots:
        panels.extend((("normalized", None), ("normalized_error", None)))
    if make_individual_design_variable_plots:
        for variable_index in range(dimension):
            panels.extend((("individual", variable_index), ("individual_error", variable_index)))
    if dimension == 2 and (show_contour or has_constraints):
        panels.append(("contour", None))
    if dimension == 2 and show_surface:
        panels.append(("surface", None))
    panel_count = len(panels)
    if normalized_structure == "vertical":
        rows, columns = panel_count, 1
    elif normalized_structure == "grid":
        columns = min(2, panel_count)
        rows = int(np.ceil(panel_count / columns))
    else:
        rows, columns = 1, panel_count

    iterations = np.asarray([0, *(item.iteration for item in result.history)], dtype=np.float64)
    normalized = np.zeros_like(history)
    normalized_names = list(names)
    if make_normalized_design_variable_plots:
        for coordinate in range(dimension):
            lower = result.problem.bounds.lower[coordinate]
            upper = result.problem.bounds.upper[coordinate]
            if not (np.isfinite(lower) and np.isfinite(upper)):
                lower = float(np.min(history[:, coordinate]))
                upper = float(np.max(history[:, coordinate]))
                normalized_names[coordinate] += " (history range)"
            if upper > lower:
                normalized[:, coordinate] = (history[:, coordinate] - lower) / (upper - lower)
    contour_data: tuple[np.ndarray, np.ndarray, np.ndarray, ConstraintValues | None] | None = None
    if dimension == 2 and (show_contour or show_surface or has_constraints):
        # The grid size is checked before the first callback.
        _check_landscape_budget(landscape, 1)
        # Without an explicit constraint function, the boundaries use the constraint values that
        # the merit batch of the grid observes.
        contour_data = _objective_grid(
            result,
            0,
            1,
            landscape=landscape,
            use_design_space_limits=contour_use_design_space_limits,
            evaluate_objective=show_contour or show_surface,
            include_constraints=has_constraints and constraint_function is None,
        )
    scalar = _scalar_name(result)
    show_grid = True if plot_options is None else plot_options.show_grid

    with _figure_context(True):
        figure = plt.figure(figsize=(4.6 * columns, 3.9 * rows))
        axes_list: list[Axes] = []
        error_axis: Axes | None = None
        for panel_index, (panel, variable) in enumerate(panels, start=1):
            projection = "3d" if panel == "surface" else None
            axis = figure.add_subplot(rows, columns, panel_index, projection=projection)
            axes_list.append(axis)
            if panel == "design_history":
                _plot_variable_histories(
                    axis, iterations, history, names, line_type=renderer, options=styles.path
                )
                axis.set_ylabel("design variable")
                _legend_above(axis, max_columns=4)
            elif panel == "objective_history":
                _plot_objective_history(
                    axis,
                    iterations,
                    result.objective_history,
                    label="objective",
                    line_type=renderer,
                    options=styles.path,
                )
                _mark_infeasible_history(axis, result)
                _legend_above(axis)
            elif panel == "normalized":
                _plot_variable_histories(
                    axis,
                    iterations,
                    normalized,
                    normalized_names,
                    line_type=renderer,
                    options=styles.path,
                )
                axis.set_ylim(0.0, 1.05)
                axis.set_ylabel("normalized design variable")
                _legend_above(axis, max_columns=4)
            elif panel == "normalized_error":
                _plot_variable_histories(
                    axis,
                    iterations,
                    normalized[-1] - normalized,
                    normalized_names,
                    line_type=renderer,
                    options=styles.path,
                )
                axis.axhline(0.0, color=NEUTRAL_COLOR, linestyle=":", linewidth=1.0, zorder=1.0)
                axis.set_ylabel("final minus current, normalized")
            elif panel in {"individual", "individual_error"}:
                assert variable is not None
                values = history[:, variable]
                if panel == "individual_error":
                    values = history[-1, variable] - values
                    # Peer error panels share one scale, so their sizes compare directly.
                    if error_axis is None:
                        error_axis = axis
                    else:
                        axis.sharey(error_axis)
                    axis.axhline(0.0, color=NEUTRAL_COLOR, linestyle=":", linewidth=1.0, zorder=1.0)
                    axis.set_ylabel(f"final minus current {names[variable]}")
                else:
                    axis.set_ylabel(names[variable])
                    if use_design_space_as_axis_limits:
                        axis.set_ylim(*_design_limits(result, variable))
                _plot_variable_histories(
                    axis,
                    iterations,
                    values.reshape(-1, 1),
                    (names[variable],),
                    line_type=renderer,
                    options=styles.path,
                    variables=(variable,),
                )
            elif panel == "contour":
                assert contour_data is not None
                x_grid, y_grid, objective_grid, grid_constraints = contour_data
                symbols: list[Artist] = []
                if show_contour:
                    filled, lines = _plot_objective_contour(
                        axis,
                        x_grid,
                        y_grid,
                        objective_grid,
                        levels=contour_levels,
                        options=styles.contour,
                    )
                    _field_colorbar(
                        figure,
                        axis,
                        filled,
                        lines,
                        scalar,
                        quantile_levels=isinstance(contour_levels, (int, np.integer))
                        and "levels" not in (styles.contour or {}),
                    )
                if has_constraints:
                    if grid_constraints is not None:
                        inequality_grid = grid_constraints.inequality
                        equality_grid = grid_constraints.equality
                    else:
                        assert constraint_function is not None
                        grid_points = np.column_stack((x_grid.reshape(-1), y_grid.reshape(-1)))
                        # The caller callback runs on the same row batches as the objective.
                        parts = [
                            _constraint_grids(grid_points[batch], constraint_function)
                            for batch in _landscape_batches(
                                grid_points.shape[0], landscape.batch_size
                            )
                        ]
                        inequality_grid = np.vstack([part[0] for part in parts])
                        equality_grid = np.vstack([part[1] for part in parts])
                    symbols = _draw_constraint_slice(
                        axis,
                        x_grid,
                        y_grid,
                        inequality_grid,
                        equality_grid,
                        inequality_options=styles.inequality_constraint,
                        equality_options=styles.equality_constraint,
                    )
                # The schematic gradient arrow starts at the start design, inside the grid.
                span = np.array([np.ptp(x_grid), np.ptp(y_grid)])
                grid_low = np.array([np.min(x_grid), np.min(y_grid)])
                start = np.clip(history[0, :2], grid_low, grid_low + span)
                gradient = (
                    _objective_gradient(result, start, Bounds(grid_low, grid_low + span))[:2]
                    if show_contour and gradient_arrow_scale > 0.0
                    else np.zeros(2)
                )
                norm = float(np.linalg.norm(gradient))
                direction = np.zeros(2) if norm == 0.0 else gradient / norm
                delta = gradient_arrow_scale * span * direction
                # Shorten the arrow when its head would leave the slice, so the head stays seen.
                end = start + delta
                inside = np.clip(end, grid_low, grid_low + span)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratios = np.where(delta != 0.0, (inside - start) / delta, 1.0)
                delta = float(np.clip(np.min(ratios), 0.0, 1.0)) * delta
                arrow = axis.quiver(
                    start[0],
                    start[1],
                    delta[0],
                    delta[1],
                    angles="xy",
                    scale_units="xy",
                    scale=1.0,
                    label="gradient at the start (ascent, schematic)",
                    **_artist_options(
                        {"color": NEUTRAL_COLOR, "width": 0.008, "headwidth": 4.0, "zorder": 4.0},
                        styles.gradient_arrow,
                    ),
                )
                path_artists = _draw_design_path(
                    axis, history[:, :2], path_options=_artist_options({}, styles.path)
                )
                axis.set_xlabel(names[0])
                axis.set_ylabel(names[1])
                if use_design_space_as_axis_limits:
                    _set_design_axis_limits(axis, result, 0, 1)
                # An arrow-shaped key, because a quiver key would be a filled rectangle. An
                # arrow without a visible face color gets no key.
                arrow_colors = (
                    np.asarray(arrow.get_facecolor()).reshape(-1, 4)
                    if norm > 0.0
                    else np.empty((0, 4))
                )
                arrow_symbols: list[Artist] = (
                    [
                        Line2D(
                            [],
                            [],
                            linestyle="None",
                            marker=r"$\rightarrow$",
                            markersize=14.0,
                            color=to_hex(arrow_colors[0]),
                            label="gradient at the start (ascent, schematic)",
                        )
                    ]
                    if arrow_colors.size and arrow_colors[0, 3] > 0.0
                    else []
                )
                _legend_above(
                    axis,
                    [*path_artists, *arrow_symbols, *symbols, *_unavailable_symbols((axis,))],
                    title=f"background: {scalar}" if show_contour else None,
                    max_columns=2,
                    heading=False,
                    # In a row of panels the colorbar beside the slice leaves room for a wider
                    # legend; in a grid a wide legend would widen its whole column.
                    width_factor=2.0 if normalized_structure == "horizontal" else 1.2,
                )
            else:
                assert contour_data is not None and isinstance(axis, Axes3D)
                x_grid, y_grid, objective_grid, _ = contour_data
                axis.plot_surface(
                    x_grid,
                    y_grid,
                    # Unavailable values become NaN in a display copy, so the surface has holes.
                    np.where(np.isposinf(objective_grid), np.nan, objective_grid),
                    **_artist_options(
                        {
                            "edgecolor": "none",
                            "cmap": SURFACE_COLORMAP,
                            "alpha": 0.85,
                            "antialiased": True,
                        },
                        styles.surface,
                    ),
                )
                if show_surface_scatter:
                    axis.scatter(
                        history[:, 0],
                        history[:, 1],
                        result.objective_history,
                        **_artist_options(
                            {"color": item_color(0), "s": 14.0, "depthshade": False},
                            styles.surface_scatter,
                        ),
                    )
                # Extra padding keeps each axis label clear of its tick labels.
                axis.set_xlabel(names[0], labelpad=8.0)
                axis.set_ylabel(names[1], labelpad=8.0)
                axis.set_zlabel(scalar, labelpad=10.0)
                # A smaller box keeps the three axis labels inside the panel.
                axis.set_box_aspect(None, zoom=0.9)
                for coordinate_axis in (axis.xaxis, axis.yaxis, axis.zaxis):
                    coordinate_axis.set_major_locator(MaxNLocator(3))
                if use_design_space_as_axis_limits:
                    axis.set_xlim(*_design_limits(result, 0))
                    axis.set_ylim(*_design_limits(result, 1))

            if panel not in {"contour", "surface"}:
                _iteration_axis(axis)
            if panel != "surface":
                _set_grid(axis, show_grid)

        axes = tuple(axes_list)
    _finish_owned_figure(figure)
    return _finalize_plot(
        PlotResult(figure=figure, axes=axes), plot_options, "optimization_results.png"
    )


def _objective_gradient(
    result: OptimizationResult, point: np.ndarray, box: Bounds | None = None
) -> np.ndarray:
    """Evaluate a bounds-aware finite-difference objective gradient.

    The function prefers the saved merit callback; otherwise it applies finite differences to the
    problem objective. A merit value combines objectives into one scalar and applies the saved
    constraint penalty policy. The result's ``evaluation_options`` records that policy. The
    function passes the box, or else the problem bounds, so derivative probes remain within it.
    These later callback evaluations do not alter completed solver counts.

    Parameters
    ----------
    result : OptimizationResult
        Result that supplies the plotted scalar and the bounds.
    point : np.ndarray
        Design vector inside the box, shape (n_variables,).
    box : Bounds | None
        Region that holds every derivative probe, such as the plotted grid; None uses the
        problem bounds.

    Returns
    -------
    np.ndarray
        Finite-difference gradient, shape (n_variables,), with the default relative step.
    """
    return finite_difference_gradient(
        lambda value: float(
            np.asarray(_plot_objective(result)(value.reshape(1, -1))).reshape(-1)[0]
        ),
        point,
        bounds=result.problem.bounds if box is None else box,
    )


@_close_new_figures_on_error
def plot_point_optimization_contour_2d(
    objective: Callable[[np.ndarray], object] | None,
    bounds: object,
    *,
    ax: Axes | None = None,
    grid_relative_step_size: float = 0.005,
    max_landscape_evaluations: int | None = DEFAULT_MAX_LANDSCAPE_EVALUATIONS,
    landscape_batch_size: int | None = None,
    landscape_grid: LandscapeGrid | None = None,
    contour_levels: int | Sequence[float] = 10,
    design_variable_names: tuple[str, str] | None = None,
    contour_options: Mapping[str, Any] | None = None,
    axis_font_size: float = 14.0,
    show_colorbar: bool = True,
    equal_aspect: bool = True,
    show_grid: bool | str = True,
    use_design_space_as_axis_limits: bool = True,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Plot a bounded two-dimensional scalar objective contour.

    Parameters
    ----------
    objective : Callable[[np.ndarray], object] | None
        Objective callback evaluated at points with one sample per row; it returns one real
        value per row, finite or ``+inf`` (unavailable). None is allowed only with
        ``landscape_grid``.
    bounds : object
        Two-dimensional :class:`Bounds` defining the evaluation grid and the axis limits.
    ax : Axes | None
        Axes that receive the contours, keeping their existing artists and the caller's font.
        ``None`` creates a new figure with one axes in the package style.
        Finalization can restyle, save, and close the figure that owns ``ax``.
    grid_relative_step_size : float
        Grid spacing as a fraction of each bound width, in ``(0, 1]``. The default 0.005 gives
        201 by 201 objective evaluations; a narrow curved valley needs this density for smooth
        level-set tips. A larger value costs fewer evaluations and draws coarser contours.
        The grid has ``count**2`` points with ``count = max(2, ceil(1 / step) + 1)``.
        A ``landscape_grid`` replaces it.
    max_landscape_evaluations : int | None
        Largest number of grid points, nonnegative, checked before any objective call:
        ``count**2``, or the points of ``landscape_grid``. Default 1,000,000; None removes the
        cap.
    landscape_batch_size : int | None
        Largest number of grid rows per objective call, positive. Rows are evaluated in
        consecutive blocks; the values do not depend on the block size. None (the default)
        evaluates the grid in one call.
    landscape_grid : LandscapeGrid | None
        Prepared landscape of coordinates ``(0, 1)`` with values, drawn instead of evaluating
        ``objective``, which is then not called. None (the default) evaluates the grid.
    contour_levels : int | Sequence[float]
        Positive number of contour levels, placed at evenly spaced quantiles of the sampled
        values, or the level values in increasing order.
    design_variable_names : tuple[str, str] | None
        Labels for the plotted design coordinates; default ``$x_{1}$`` and ``$x_{2}$``.
    contour_options : Mapping[str, Any] | None
        Dictionary-like named options forwarded to :meth:`matplotlib.axes.Axes.contour` for the
        contour lines. ``corner_mask`` must be absent or False, because the field and the lines
        leave out whole grid cells around unavailable values.
    axis_font_size : float
        Positive font size for the two coordinate labels.
    show_colorbar : bool
        Add an objective-value colorbar to the contour axes.
    equal_aspect : bool
        Display equal physical scaling for both design coordinates.
    show_grid : bool | str
        Whether to display axes grid lines.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    plot_options : PlotOptions | None
        Finalization controls for title, size, saving, grid policy, and closing.

    Returns
    -------
    PlotResult
        Figure and contour axes; the axes are ``ax`` when it was supplied.

    Notes
    -----
    The function builds a Cartesian grid with spacing based on each bound width. It evaluates
    one scalar objective value per point, then draws a light filled field (white is low) and
    contour lines. A level count places the levels at value quantiles, so each band covers about
    the same area and a steep field still shows its flat valleys; the colorbar states the level
    values. It updates coordinate labels and grid visibility on the selected axes. When
    requested, it sets bound-based limits and equal aspect, and adds a colorbar. It applies
    ``plot_options`` to the selected axes and figure; line options also affect existing lines
    there. If saving occurs with ``close_after_saving=True``, it closes the figure after saving.

    Unavailable values (``+inf``) are masked: levels, field, and colorbar use the finite
    values, and a grey cross hatch labeled "objective unavailable" covers the unavailable
    points. A figure that the function creates gets a legend with that entry; on caller axes,
    ``ax.legend()`` lists it.

    Raises
    ------
    TypeError
        A landscape keyword has the wrong type.
    ValueError
        ``objective`` is None without ``landscape_grid``, an option is outside its domain, the
        grid needs more points than ``max_landscape_evaluations``, ``landscape_grid``
        describes other coordinates than ``(0, 1)`` or has no values, the objective returns
        another number of values than grid points, a value is NaN or ``-inf`` or no value
        is finite, or ``contour_options`` sets ``corner_mask`` to a value other than False.
    """

    from designoptpy.point.problem import Bounds

    if not isinstance(bounds, Bounds) or bounds.dimension != 2:
        raise ValueError("bounds must be a two-dimensional Bounds instance.")
    if not 0.0 < grid_relative_step_size <= 1.0:
        raise ValueError("grid_relative_step_size must lie in (0, 1].")
    if not np.isfinite(axis_font_size) or axis_font_size <= 0.0:
        raise ValueError("axis_font_size must be finite and positive.")
    names = design_variable_names or ("$x_{1}$", "$x_{2}$")
    if len(names) != 2:
        raise ValueError("design_variable_names must contain two labels.")
    count = max(2, int(np.ceil(1.0 / grid_relative_step_size)) + 1)
    landscape = _landscape_settings(
        count,
        max_landscape_evaluations,
        landscape_batch_size,
        landscape_grid,
        keywords=_CONTOUR_LANDSCAPE_KEYWORDS,
    )
    if landscape.grid is None and objective is None:
        raise ValueError("objective is required without landscape_grid.")
    _check_landscape_budget(landscape, 1)
    if landscape.grid is not None:
        if landscape.grid.values is None:
            raise ValueError(
                "landscape_grid has no objective values; this view draws an objective background."
            )
        x_grid, y_grid = np.meshgrid(landscape.grid.x, landscape.grid.y)
        values = np.asarray(landscape.grid.values, dtype=np.float64)
    else:
        assert objective is not None
        x_values = np.linspace(bounds.lower[0], bounds.upper[0], count)
        y_values = np.linspace(bounds.lower[1], bounds.upper[1], count)
        x_grid, y_grid = np.meshgrid(x_values, y_values)
        points = np.column_stack((x_grid.reshape(-1), y_grid.reshape(-1)))
        values = np.concatenate(
            [
                _batch_values(objective(points[batch]), batch.stop - batch.start)
                for batch in _landscape_batches(points.shape[0], landscape.batch_size)
            ]
        ).reshape(x_grid.shape)
        _check_landscape_values(values)
    with _figure_context(ax is None):
        figure, axis = _target_axes(ax)
        filled, lines = _plot_objective_contour(
            axis,
            x_grid,
            y_grid,
            values,
            levels=contour_levels,
            options=contour_options,
        )
        if ax is None and (symbols := _unavailable_symbols((axis,))):
            _legend_above(axis, symbols, heading=False)
        axis.set_xlabel(names[0], fontsize=axis_font_size)
        axis.set_ylabel(names[1], fontsize=axis_font_size)
        if use_design_space_as_axis_limits:
            axis.set_xlim(*_finite_limits(bounds.lower[0], bounds.upper[0]))
            axis.set_ylim(*_finite_limits(bounds.lower[1], bounds.upper[1]))
        if equal_aspect:
            axis.set_aspect("equal", adjustable="box")
        _set_grid(axis, show_grid)
        if show_colorbar:
            _field_colorbar(
                figure,
                axis,
                filled,
                lines,
                "objective",
                quantile_levels=isinstance(contour_levels, (int, np.integer))
                and "levels" not in (contour_options or {}),
            )
    if ax is None:
        _finish_owned_figure(figure)
    elif figure.get_layout_engine() is None:
        figure.tight_layout()
    return _finalize_plot(PlotResult(figure, (axis,)), plot_options, "objective_contour.png")


@_close_new_figures_on_error
def plot_point_multiobjective_optimization_results(
    result: MultiobjectiveOptimizationResult,
    *,
    design_variable_names: tuple[str, ...] | None = None,
    objective_value_names: tuple[str, ...] | None = None,
    show_population: bool = True,
    line_type: HistoryRenderer = "line",
    use_design_space_as_axis_limits: bool = False,
    show_grid: bool | str = True,
    style_options: ProgressStyleOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Plot a Pareto archive in objective space and its first design projection.

    A Pareto archive stores feasible objective tradeoffs found so far.
    A design is nondominated when no stored design improves an objective without worsening another.

    Parameters
    ----------
    result : MultiobjectiveOptimizationResult
        Result providing Pareto designs/objectives and final population data.
    design_variable_names : tuple[str, ...] | None
        Labels for the plotted design coordinates; default ``$x_{1}$``, ``$x_{2}$``, and so on.
    objective_value_names : tuple[str, ...] | None
        Optional labels for objective-space axes; generated one-based (first index is 1) labels
        ``$f_{1}$``, ``$f_{2}$``, and so on are default.
    show_population : bool
        Overlay the final population objectives behind the Pareto archive.
    line_type : HistoryRenderer
        Requested Matplotlib line or trajectory representation.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    show_grid : bool | str
        Whether to display axes grid lines.
    style_options : ProgressStyleOptions | None
        Overrides for final-population (``final_population``), Pareto-front line
        (``objective_line``), and Pareto-design (``optimum_candidate``) artists.
    plot_options : PlotOptions | None
        Grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult
        Figure with objective-space Pareto front and first design-space projection.

    Notes
    -----
    The archive contains nondominated objective vectors. The function plots the first two
    objective coordinates, even when the archive has more objectives. The design panel uses the
    first two design coordinates. For one design variable, the design panel plots every objective
    of the Pareto designs over that variable, one marker shape per objective. With more than two
    objectives, a full-space nondominated point can be dominated in this projection. Connecting
    stored points guides the eye; it does not certify a continuous frontier or feasible
    intermediate designs.

    Each Pareto design has the same color in both panels: its first objective value on a light
    to dark blue scale, explained by the colorbar. The colors therefore link a point of the
    front to its design. Final population members that are not Pareto designs are drawn as open
    grey circles, so they do not cover the colors of the front.
    """

    objective_count = result.pareto_objectives.shape[1]
    if objective_count < 2:
        raise ValueError("multiobjective plotting requires at least two objectives.")
    renderer = _history_renderer(line_type)
    styles = style_options or ProgressStyleOptions()
    objective_names = objective_value_names or tuple(
        f"$f_{{{index + 1}}}$" for index in range(objective_count)
    )
    if len(objective_names) != objective_count:
        raise ValueError("objective_value_names must match the objective count.")
    dimension = result.problem.bounds.dimension
    if design_variable_names is not None and len(design_variable_names) != dimension:
        raise ValueError("design_variable_names must match the design dimension.")
    design_names = _variable_names(dimension, design_variable_names)
    order = np.argsort(result.pareto_objectives[:, 0], kind="stable")
    front = result.pareto_objectives[order]
    designs = result.pareto_designs[order]
    dense = front.shape[0] > DENSE_POINTS
    # An empty archive has no value range; its panels stay empty and get no colorbar.
    low, high = (
        (float(np.min(front[:, 0])), float(np.max(front[:, 0]))) if front.size else (0.0, 0.0)
    )
    norm = Normalize(low, high) if high > low else Normalize(low - 0.5, high + 0.5)
    # A caller color replaces the value coloring, which Matplotlib cannot combine with it.
    color_keys = {"c", "color", "facecolor", "facecolors"}
    value_colors: dict[str, object] = (
        {}
        if color_keys & set(styles.optimum_candidate or {})
        else {"c": front[:, 0], "cmap": ORDER_COLORMAP}
    )
    # Matplotlib rejects a norm beside color limits, so a caller norm, vmin, or vmax replaces
    # the default normalization.
    if value_colors and not {"norm", "vmin", "vmax"} & set(styles.optimum_candidate or {}):
        value_colors["norm"] = norm
    point_options = _artist_options(
        {
            **value_colors,
            "s": 10.0 if dense else 36.0,
            "edgecolors": "none" if dense else NEUTRAL_COLOR,
            "linewidths": 0.0 if dense else 0.6,
            "zorder": 3.0,
            "label": "Pareto design",
        },
        styles.optimum_candidate,
    )
    with _figure_context(True):
        figure, axes_array = plt.subplots(1, 2, figsize=(9.6, 4.4))
        axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
        objective_axis, design_axis = axes
        symbols: list[Artist] = []
        if show_population:
            # Members on the front already show as Pareto designs; rings mark only the others,
            # so the colors of the front stay visible. Membership is exact equality with an
            # archive row, so a distinct dominated member close to the front keeps its ring.
            members = np.asarray(result.final_population_objectives, dtype=np.float64)
            on_front = np.array(
                [bool(np.any(np.all(row == result.pareto_objectives, axis=1))) for row in members],
                dtype=bool,
            ).reshape(-1)
            others = members[~on_front] if members.size else members
            off_front = objective_axis.scatter(
                others[:, 0] if others.size else [],
                others[:, 1] if others.size else [],
                label="final member not in the archive",
                **_artist_options(
                    {
                        "facecolors": "none",
                        "edgecolors": "#8C8C8C",
                        "s": 14.0 if dense else 30.0,
                        "marker": "o",
                        "linewidths": 0.7,
                        "zorder": 3.5,
                    },
                    styles.final_population,
                ),
            )
            if others.size:
                symbols.append(off_front)
        front_artists = _plot_history(
            objective_axis,
            front[:, 0],
            front[:, 1],
            line_type=renderer,
            options=_artist_options(
                {
                    "color": PHASE_COLOR if dense else NEUTRAL_COLOR,
                    "linewidth": 0.8,
                    "marker": "None",
                    "zorder": 2.0,
                    "label": "Pareto front (archive, joined)",
                },
                styles.objective_line,
            ),
        )
        symbols.extend(front_artists[:1])
        archive = objective_axis.scatter(front[:, 0], front[:, 1], **point_options)
        symbols.insert(0, archive)
        objective_axis.set_xlabel(objective_names[0])
        objective_axis.set_ylabel(objective_names[1])
        _legend_above(objective_axis, symbols, title="objective space", max_columns=2)
        design_options = dict(point_options)
        design_options.pop("label", None)
        design_points: PathCollection
        if dimension == 1:
            # One variable: every objective of the Pareto designs over that variable, so the
            # panel shows how the design trades the objectives.
            design_points = design_axis.scatter(
                designs[:, 0], front[:, 0], label=objective_names[0], **design_options
            )
            for column in range(1, objective_count):
                design_axis.scatter(
                    designs[:, 0],
                    front[:, column],
                    label=objective_names[column],
                    **_artist_options(
                        {
                            "marker": _MARKERS[column % len(_MARKERS)][0],
                            "facecolors": "none",
                            "edgecolors": darker_color(item_color(column), 0.75),
                            "s": 10.0 if dense else 30.0,
                            "linewidths": 0.8,
                            "zorder": 2.9,
                        },
                        # Caller Pareto styles apply here too, except the label, the identifier,
                        # and the color mapping of the first objective. Singular aliases take the
                        # plural names of the defaults, so a caller "facecolor" replaces the
                        # default "facecolors" instead of clashing with it.
                        {
                            {
                                "facecolor": "facecolors",
                                "edgecolor": "edgecolors",
                                "linewidth": "linewidths",
                                "size": "s",
                            }.get(key, key): value
                            for key, value in (styles.optimum_candidate or {}).items()
                            if key not in {"label", "gid", "c", "cmap", "norm", "vmin", "vmax"}
                        },
                    ),
                )
            design_axis.set_ylabel("objective")
            if use_design_space_as_axis_limits:
                design_axis.set_xlim(
                    *_finite_limits(result.problem.bounds.lower[0], result.problem.bounds.upper[0])
                )
        else:
            design_points = design_axis.scatter(designs[:, 0], designs[:, 1], **design_options)
            design_axis.set_ylabel(design_names[1])
            if use_design_space_as_axis_limits:
                design_axis.set_xlim(
                    *_finite_limits(result.problem.bounds.lower[0], result.problem.bounds.upper[0])
                )
                design_axis.set_ylim(
                    *_finite_limits(result.problem.bounds.lower[1], result.problem.bounds.upper[1])
                )
        design_axis.set_xlabel(design_names[0])
        # Tick labels in the number form of the figure (powers of ten below 0.001).
        for coordinate_axis in (design_axis.xaxis, design_axis.yaxis):
            coordinate_axis.set_major_formatter(
                FuncFormatter(lambda value, _: _number(value, trailing_zeros=False))
            )
        if dimension == 1:
            design_title = f"objectives of the Pareto designs over {design_names[0]}"
        else:
            design_title = "design space of the Pareto designs"
            if dimension > 2:
                design_title += (
                    f"\nprojection on {design_names[0]} and {design_names[1]} "
                    f"of {dimension} variables"
                )
            if not use_design_space_as_axis_limits:
                design_title += "\naxis ranges fitted to the designs (not the bounds)"
                # Fitted ranges of different size stretch one axis; the title says how much.
                design_axis.autoscale_view()
                x_span = float(np.ptp(design_axis.get_xlim()))
                y_span = float(np.ptp(design_axis.get_ylim()))
                if x_span > 0.0 and y_span > 0.0 and not 0.25 <= x_span / y_span <= 4.0:
                    wide, narrow, ratio = (
                        (design_names[0], design_names[1], x_span / y_span)
                        if x_span > y_span
                        else (design_names[1], design_names[0], y_span / x_span)
                    )
                    design_title += (
                        f"\n{narrow} axis magnified {_number(ratio, trailing_zeros=False)} "
                        f"times against {wide}"
                    )
        if dimension == 1:
            # The legend names the objectives; its heading names the panel.
            _legend_above(design_axis, title=design_title, max_columns=objective_count)
        else:
            design_axis.set_title(design_title, loc="left")
        # The colorbar explains the plotted value colors, including a caller colormap; a
        # fixed caller color or an empty archive has no value scale.
        if value_colors and front.size:
            colorbar = figure.colorbar(
                design_points, ax=design_axis, label=f"{objective_names[0]} of the Pareto design"
            )
            colorbar.outline.set_visible(False)
        for axis in axes:
            _set_grid(axis, show_grid)
    _finish_owned_figure(figure)
    return _finalize_plot(
        PlotResult(figure, axes),
        plot_options,
        "multiobjective_results.png",
    )
