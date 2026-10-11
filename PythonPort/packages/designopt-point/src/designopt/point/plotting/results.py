"""Draw optimization histories, objective contours, derivative traces, and Pareto fronts.

Dashboards combine recorded designs and objective values with optional callback evaluations.
Display limits and normalization can use observed data when problem bounds are infinite.
Pareto plots show designs whose objective vectors are not dominated by other archived designs.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.axes3d import Axes3D

from designopt.point.differentiation import _stencil
from designopt.point.problem import _as_real_array
from designopt.point.results import (
    GradientIteration,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
)

from .base import (
    HistoryRenderer,
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    _artist_options,
    _close_new_figures_on_error,
    _constraint_grids,
    _contour_sample_count,
    _design_limits,
    _finalize_plot,
    _finite_limits,
    _history_renderer,
    _objective_gradient,
    _objective_grid,
    _plot_contour,
    _plot_contour_and_path,
    _plot_history,
    _PlotWork,
    _preflight_plot,
    _set_design_axis_limits,
    _set_grid,
    _variable_names,
)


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
        Optional labels for design variables.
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
    Use retained iteration numbers for the design and objective histories.
    For a two-variable result, the optional third panel evaluates a contour grid and overlays the
    recorded path.
    Backgrounds prefer the saved ``result.merit_function`` and otherwise evaluate the problem
    objective.
    A merit value combines objectives into one scalar and applies the saved constraint penalty
    policy.
    See :class:`~designopt.point.results.OptimizationResult` for the ``evaluation_options``
    contract.
    Recorded scalar histories follow the method's evaluation policy at the full recorded designs.
    Background evaluations can call user callbacks again; they do not alter completed solver counts.
    """

    dimension = result.problem.bounds.dimension
    names = variable_names or tuple(f"x_{index + 1}" for index in range(dimension))
    if len(names) != dimension:
        raise ValueError("variable_names must match the problem dimension.")
    panel_count = 3 if dimension == 2 and show_contour else 2
    figure, axes_array = plt.subplots(1, panel_count, figsize=(5.0 * panel_count, 4.0))
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    history = result.point_history
    iterations = np.asarray([0, *(item.iteration for item in result.history)])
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


@_close_new_figures_on_error
def plot_gradients(result: OptimizationResult) -> PlotResult:
    """Plot gradient norms and accepted step sizes for a local result.

    Parameters
    ----------
    result : OptimizationResult
        Local result whose history contains ``GradientIteration`` gradient
        vectors and accepted step sizes.

    Returns
    -------
    PlotResult
        Figure with gradient-norm and accepted-step-size axes.

    Notes
    -----
    Filter retained records to gradient iterations.
    Plot Euclidean gradient norms and accepted line-search step sizes against their recorded
    iteration numbers.
    Each gradient belongs to its record starting_point, before the accepted design update.
    A raw gradient can remain nonzero at a bound-constrained optimum because the box blocks descent.
    Projected stationarity tests only feasible descent directions. The norm curve is diagnostic
    evidence, not an optimality certificate.
    """

    gradient_steps = [item for item in result.history if isinstance(item, GradientIteration)]
    if not gradient_steps or any(
        item.gradient.shape != (result.problem.bounds.dimension,)
        or not np.all(np.isfinite(item.gradient))
        for item in gradient_steps
    ):
        raise ValueError("gradient evidence is unavailable; enable retain_derivatives.")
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


@_close_new_figures_on_error
def plot_line_search(result: OptimizationResult, iteration: int = -1) -> PlotResult:
    """Plot all objective samples made by one recorded line search.

    Parameters
    ----------
    result : OptimizationResult
        Local result containing ``GradientIteration`` records with line-search traces.
    iteration : int
        Index into the retained gradient iterations; negative indices follow
        Python indexing: -1 selects the last record, -2 selects the second-last, and so on.

    Returns
    -------
    PlotResult
        Figure with sampled objective values and the selected design-update step reference line.

    Notes
    -----
    Select one retained gradient iteration with ordinary Python indexing.
    Draw stored trial objective values against step sizes and mark the selected design-update step.
    The dashed reference does not certify that the line-search criterion was satisfied.
    A failed search can select a zero step as a no-motion fallback.
    Missing objective evidence becomes ``NaN`` and is not drawn as a numeric sample.
    Use :func:`~designopt.point.plotting.plot_point_line_search_progress` for phase and completion
    distinctions.
    """

    gradient_steps = [item for item in result.history if isinstance(item, GradientIteration)]
    if not gradient_steps:
        raise ValueError("result has no gradient line-search trace.")
    step = gradient_steps[iteration]
    if step.line_search is None:
        raise ValueError("selected iteration has no line-search trace.")
    figure, axis = plt.subplots()
    axis.plot(
        [item.step_size for item in step.line_search.iterations],
        [
            np.nan if item.objective is None else item.objective
            for item in step.line_search.iterations
        ],
        marker="o",
    )
    axis.axvline(step.line_search.step_size, linestyle="--", color="tab:red")
    axis.set_xlabel("Step size")
    axis.set_ylabel("Objective")
    axis.grid(True)
    figure.tight_layout()
    return PlotResult(figure=figure, axes=(axis,))


@_close_new_figures_on_error
def plot_point_optimization_results(
    result: OptimizationResult,
    *,
    design_variable_names: tuple[str, ...] | None = None,
    show_contour: bool = True,
    show_surface: bool = True,
    show_surface_scatter: bool = False,
    show_constraints: bool = True,
    constraints: Callable[[np.ndarray], object] | None = None,
    contour_levels: int | Sequence[float] = 10,
    contour_resolution: int = 100,
    contour_use_design_space_limits: bool = True,
    use_design_space_as_axis_limits: bool = True,
    line_type: HistoryRenderer = "line",
    subplot_structure: Literal["horizontal", "vertical", "grid", "separate"] = "horizontal",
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
        Labels for the plotted design coordinates.
    show_contour : bool
        Whether to draw the objective contour background.
    show_surface : bool
        Add a three-dimensional objective surface for a two-variable problem.
    show_surface_scatter : bool
        Overlay sampled objective-history points on the surface panel.
    show_constraints : bool
        Draw zero-level constraint boundaries on the two-dimensional contour panel.
    constraints : Callable[[np.ndarray], object] | None
        Callback returning inequalities or an ``(inequality, equality)`` pair. Use the problem
        constraints when omitted.
    contour_levels : int | Sequence[float]
        Number or locations of contour levels to draw.
    contour_resolution : int
        Number of grid samples per plotted design dimension.
    contour_use_design_space_limits : bool
        Evaluate contours over finite problem bounds instead of history limits.
        Missing bounds use the recorded trajectory with five percent padding;
        constant trajectories receive a small finite fallback span.
    use_design_space_as_axis_limits : bool
        Use finite problem bounds to set axis limits, substituting finite
        trajectory extents for missing bounds without changing the problem.
    line_type : HistoryRenderer
        Requested Matplotlib line or trajectory representation.
    subplot_structure : Literal['horizontal', 'vertical', 'grid', 'separate']
        Arrange panels in a row, column, or two-column grid. The
        "separate" value is an alias for "grid"; all panels share one figure.
    gradient_arrow_scale : float
        Nonnegative scale for the schematic finite-difference gradient arrow on the contour.
        Normalize the gradient, then stretch each component by its coordinate grid span and this
        scale.
    make_individual_design_variable_plots : bool
        Add value and final-value difference panels for each design variable.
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
    History error curves use the final recorded value minus each earlier value.
    These errors describe change relative to the final design, not error relative to a known
    optimum.
    Normalize finite-bound coordinates by their bound interval and other coordinates by their
    observed range.
    Fixed intervals and constant histories map to zero.
    Contour and surface grids respect actual bounds even when display limits include padding.
    Backgrounds prefer the saved ``result.merit_function`` and otherwise evaluate the problem
    objective.
    A merit value combines objectives into one scalar and applies the saved constraint penalty
    policy.
    See :class:`~designopt.point.results.OptimizationResult` for the ``evaluation_options``
    contract.
    Recorded scalar histories follow the method's evaluation policy at the full recorded designs.
    Background evaluations can call user callbacks again; they do not alter completed solver counts.
    The arrow starts at the lower grid corner plus ten percent of each clipped coordinate span.
    Let ``g`` be the finite-difference gradient there and ``s`` contain the coordinate grid spans.
    The arrow displacement is ``gradient_arrow_scale * s * g / ||g||``.
    A zero gradient produces a zero displacement.
    Equal spans preserve the gradient direction in design units. Unequal spans can change it.
    The arrow is a schematic direction cue; its displacement is not a recorded solver step.
    """

    dimension = result.problem.bounds.dimension
    policy = (plot_options or PlotOptions()).resource_policy
    policy.require_at_most(dimension, "maximum_variables", "result display variables")
    if not np.isfinite(gradient_arrow_scale) or gradient_arrow_scale < 0.0:
        raise ValueError("gradient_arrow_scale must be finite and nonnegative.")
    history_rows = len(result.history) + 1
    panel_count = 2 + 2 * int(make_normalized_design_variable_plots)
    panel_count += 2 * dimension * int(make_individual_design_variable_plots)
    has_constraints = show_constraints and (
        constraints is not None or result.problem.constraints is not None
    )
    panel_count += int(dimension == 2 and (show_contour or has_constraints))
    panel_count += int(dimension == 2 and show_surface)
    query_rows = (
        _contour_sample_count(contour_resolution)
        if dimension == 2 and (show_contour or show_surface or has_constraints)
        else 0
    )
    query_groups = int(show_contour or show_surface) + int(has_constraints)
    arrow_start: np.ndarray | None = None
    arrow_span: np.ndarray | None = None
    arrow_queries = 0
    if dimension == 2 and show_contour and gradient_arrow_scale > 0.0:
        # Use the same clipped endpoints as the contour grid. Plan the actual
        # derivative probes before either the grid or the arrow evaluates it.
        limits = np.asarray(
            [
                np.clip(
                    _design_limits(
                        result,
                        coordinate,
                        use_design_space_limits=contour_use_design_space_limits,
                    ),
                    result.problem.bounds.lower[coordinate],
                    result.problem.bounds.upper[coordinate],
                )
                for coordinate in range(dimension)
            ]
        )
        arrow_span = limits[:, 1] - limits[:, 0]
        arrow_start = limits[:, 0] + 0.1 * arrow_span
        # The derivative evaluates its base point once. Each nonzero weight
        # requires one callback row. Reuse its bounds-aware stencil decision.
        arrow_queries = 1 + sum(
            int(
                np.count_nonzero(
                    _stencil(
                        arrow_start,
                        coordinate,
                        np.sqrt(np.finfo(np.float64).eps),
                        result.problem.bounds,
                    )[1]
                )
            )
            for coordinate in range(dimension)
        )
    _preflight_plot(
        _PlotWork(
            samples=max(history_rows, query_rows),
            evaluations=query_rows * query_groups + arrow_queries,
            panels=panel_count,
            memory_bytes=history_rows * dimension * 8 * 4
            + panel_count * 500 * 400 * 4 * 2
            + query_rows * (dimension + 3) * 8 * 2,
        ),
        policy,
        operation="result display",
    )
    history = result.point_history
    names = _variable_names(dimension, design_variable_names)
    renderer = _history_renderer(line_type)
    normalized_structure = subplot_structure.casefold()
    if normalized_structure not in {"horizontal", "vertical", "grid", "separate"}:
        raise ValueError("subplot_structure must be 'horizontal', 'vertical', or 'separate'.")
    styles = style_options or ProgressStyleOptions()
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
    elif normalized_structure in {"grid", "separate"}:
        columns = min(2, panel_count)
        rows = int(np.ceil(panel_count / columns))
    else:
        rows, columns = 1, panel_count
    figure = plt.figure(figsize=(5.0 * columns, 4.0 * rows))
    axes_list: list[Axes] = []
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
    contour_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if dimension == 2 and (show_contour or show_surface or has_constraints):
        contour_data = _objective_grid(
            result,
            0,
            1,
            resolution=contour_resolution,
            resource_policy=(plot_options or PlotOptions()).resource_policy,
            use_design_space_limits=contour_use_design_space_limits,
            evaluate_objective=show_contour or show_surface,
        )

    for panel_index, (panel, variable) in enumerate(panels, start=1):
        projection = "3d" if panel == "surface" else None
        axis = figure.add_subplot(rows, columns, panel_index, projection=projection)
        axes_list.append(axis)
        line_options = _artist_options({"marker": "o"}, styles.path)
        if panel == "design_history":
            _plot_history(axis, iterations, history, line_type=renderer, options=line_options)
            for line, name in zip(axis.lines, names, strict=False):
                line.set_label(name)
            axis.set_ylabel("Design variable")
            axis.legend()
        elif panel == "objective_history":
            objective_values = result.objective_history
            _plot_history(
                axis,
                iterations,
                np.column_stack((objective_values, result.objective_value - objective_values)),
                line_type=renderer,
                options=line_options,
            )
            for line, label in zip(axis.lines, ("Objective", "Final-value error"), strict=False):
                line.set_label(label)
            axis.set_ylabel("Objective")
            axis.legend()
        elif panel == "normalized":
            _plot_history(axis, iterations, normalized, line_type=renderer, options=line_options)
            for line, name in zip(axis.lines, normalized_names, strict=False):
                line.set_label(name)
            axis.set_ylim(0.0, 1.0)
            axis.set_ylabel("Normalized design variable")
            axis.legend()
        elif panel == "normalized_error":
            _plot_history(
                axis,
                iterations,
                normalized[-1] - normalized,
                line_type=renderer,
                options=line_options,
            )
            axis.set_ylabel("Normalized design error")
        elif panel in {"individual", "individual_error"}:
            assert variable is not None
            values = history[:, variable]
            if panel == "individual_error":
                values = history[-1, variable] - values
                axis.set_ylabel(f"Error in {names[variable]}")
            else:
                axis.set_ylabel(names[variable])
                if use_design_space_as_axis_limits:
                    axis.set_ylim(*_design_limits(result, variable))
            _plot_history(axis, iterations, values, line_type=renderer, options=line_options)
        elif panel == "contour":
            assert contour_data is not None
            x_grid, y_grid, objective_grid = contour_data
            if show_contour:
                contour = _plot_contour(
                    axis,
                    x_grid,
                    y_grid,
                    objective_grid,
                    levels=contour_levels,
                    **_artist_options({}, styles.contour),
                )
                figure.colorbar(contour, ax=axis, label="Objective")
            if has_constraints:
                grid_points = np.column_stack((x_grid.reshape(-1), y_grid.reshape(-1)))
                inequality, equality = _constraint_grids(
                    result, grid_points, constraints, resource_policy=policy
                )
                for index in range(inequality.shape[1]):
                    _plot_contour(
                        axis,
                        x_grid,
                        y_grid,
                        inequality[:, index].reshape(x_grid.shape),
                        levels=[0.0],
                        **_artist_options(
                            {"colors": "tab:red", "linewidths": 2.0},
                            styles.inequality_constraint,
                        ),
                    )
                for index in range(equality.shape[1]):
                    _plot_contour(
                        axis,
                        x_grid,
                        y_grid,
                        equality[:, index].reshape(x_grid.shape),
                        levels=[0.0],
                        **_artist_options(
                            {"colors": "tab:blue", "linewidths": 2.0},
                            styles.equality_constraint,
                        ),
                    )
            if arrow_start is not None:
                assert arrow_span is not None
                start, span = arrow_start, arrow_span
                gradient = _objective_gradient(result, start)[:2]
            else:
                grid_lower = np.array([np.min(x_grid), np.min(y_grid)])
                span = np.array([np.ptp(x_grid), np.ptp(y_grid)])
                start = grid_lower + 0.1 * span
                gradient = np.zeros(2)
            norm = float(np.linalg.norm(gradient))
            direction = np.zeros(2) if norm == 0.0 else gradient / norm
            delta = gradient_arrow_scale * span * direction
            axis.quiver(
                start[0],
                start[1],
                delta[0],
                delta[1],
                angles="xy",
                scale_units="xy",
                scale=1.0,
                label="Gradient",
                **_artist_options({"color": "black"}, styles.gradient_arrow),
            )
            axis.plot(history[:, 0], history[:, 1], **line_options)
            axis.set_xlabel(names[0])
            axis.set_ylabel(names[1])
            if use_design_space_as_axis_limits:
                _set_design_axis_limits(axis, result, 0, 1)
        else:
            assert contour_data is not None and isinstance(axis, Axes3D)
            x_grid, y_grid, objective_grid = contour_data
            axis.plot_surface(
                x_grid,
                y_grid,
                objective_grid,
                **_artist_options({"edgecolor": "none", "cmap": "jet"}, styles.surface),
            )
            if show_surface_scatter:
                axis.scatter(
                    history[:, 0],
                    history[:, 1],
                    result.objective_history,
                    **_artist_options({}, styles.surface_scatter),
                )
            axis.set_xlabel(names[0])
            axis.set_ylabel(names[1])
            axis.set_zlabel("Objective")
            if use_design_space_as_axis_limits:
                axis.set_xlim(*_design_limits(result, 0))
                axis.set_ylim(*_design_limits(result, 1))

        if panel not in {"contour", "surface"}:
            axis.set_xlabel("Iteration")
        _set_grid(axis, True if plot_options is None else plot_options.show_grid)

    axes = tuple(axes_list)
    figure.tight_layout()
    return _finalize_plot(
        PlotResult(figure=figure, axes=axes), plot_options, "optimization_results.png"
    )


@_close_new_figures_on_error
def plot_point_optimization_contour_2d(
    objective: Callable[[np.ndarray], object],
    bounds: object,
    *,
    figure: Figure | None = None,
    grid_relative_step_size: float = 0.01,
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
    objective : Callable[[np.ndarray], object]
        Objective callback evaluated at points with one sample per row.
    bounds : object
        Two-dimensional :class:`Bounds` defining the evaluation grid.
    figure : Figure | None
        Figure to reuse. Overlay contours on its first ordinary two-dimensional axes, preserving
        existing artists.
        If omitted, create a new figure. Finalization can restyle, save, and close the supplied
        figure.
    grid_relative_step_size : float
        Grid spacing as a fraction of each bound width, in ``(0, 1]``.
    contour_levels : int | Sequence[float]
        Number or locations of contour levels to draw.
    design_variable_names : tuple[str, str] | None
        Labels for the plotted design coordinates.
    contour_options : Mapping[str, Any] | None
        Dictionary-like named options forwarded to :meth:`matplotlib.axes.Axes.contour`.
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
        Figure and contour axes, reusing ``figure`` when it was supplied.

    Notes
    -----
    Build a Cartesian grid with spacing based on each bound width.
    Evaluate one scalar objective value per point, then draw contour levels.
    Reuse the first ordinary two-dimensional axes of a supplied figure.
    If no such axes exist, create them. Keep existing artists and overlay the new contours.
    Update coordinate labels and grid visibility on the selected axes.
    When requested, set bound-based limits and equal aspect, and add a colorbar.
    Apply ``plot_options`` to the selected axes and figure; line options also affect existing lines
    there.
    If saving occurs with ``close_after_saving=True``, close the supplied figure after saving.
    """

    from designopt.point.problem import Bounds

    if not isinstance(bounds, Bounds) or bounds.dimension != 2:
        raise ValueError("bounds must be a two-dimensional Bounds instance.")
    if not 0.0 < grid_relative_step_size <= 1.0:
        raise ValueError("grid_relative_step_size must lie in (0, 1].")
    if not np.isfinite(axis_font_size) or axis_font_size <= 0.0:
        raise ValueError("axis_font_size must be finite and positive.")
    count = max(2, int(np.ceil(1.0 / grid_relative_step_size)) + 1)
    policy = (plot_options or PlotOptions()).resource_policy
    _preflight_plot(
        _PlotWork(
            samples=count * count,
            evaluations=count * count,
            panels=1,
            memory_bytes=count * count * 5 * 8 * 2,
        ),
        policy,
        operation="objective contour grid",
    )
    x_values = np.linspace(bounds.lower[0], bounds.upper[0], count)
    y_values = np.linspace(bounds.lower[1], bounds.upper[1], count)
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    points = np.column_stack((x_grid.reshape(-1), y_grid.reshape(-1)))
    values = _as_real_array(objective(points), name="objective").reshape(-1)
    if values.size != points.shape[0] or not np.all(np.isfinite(values)):
        raise ValueError("objective must return one finite scalar per grid point.")
    created = plt.figure() if figure is None else figure
    existing_axes = tuple(axis for axis in created.axes if not isinstance(axis, Axes3D))
    axis = existing_axes[0] if existing_axes else created.add_subplot(111)
    contour = _plot_contour(
        axis,
        x_grid,
        y_grid,
        values.reshape(x_grid.shape),
        levels=contour_levels,
        **({} if contour_options is None else contour_options),
    )
    names = design_variable_names or ("x_1", "x_2")
    if len(names) != 2:
        raise ValueError("design_variable_names must contain two labels.")
    axis.set_xlabel(names[0], fontsize=axis_font_size)
    axis.set_ylabel(names[1], fontsize=axis_font_size)
    if use_design_space_as_axis_limits:
        axis.set_xlim(*_finite_limits(bounds.lower[0], bounds.upper[0]))
        axis.set_ylim(*_finite_limits(bounds.lower[1], bounds.upper[1]))
    if equal_aspect:
        axis.set_aspect("equal", adjustable="box")
    _set_grid(axis, show_grid)
    if show_colorbar:
        created.colorbar(contour, ax=axis, label="Objective")
    created.tight_layout()
    return _finalize_plot(PlotResult(created, (axis,)), plot_options, "objective_contour.png")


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
        Labels for the plotted design coordinates.
    objective_value_names : tuple[str, ...] | None
        Optional labels for objective-space axes; generated one-based (first index is 1) labels are
        default.
    show_population : bool
        Overlay the final population objectives behind the Pareto archive.
    line_type : HistoryRenderer
        Requested Matplotlib line or trajectory representation.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    show_grid : bool | str
        Whether to display axes grid lines.
    style_options : ProgressStyleOptions | None
        Overrides for final-population, Pareto-front, and design-space artists.
    plot_options : PlotOptions | None
        Grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult
        Figure with objective-space Pareto front and first design-space projection.

    Notes
    -----
    The archive contains nondominated objective vectors.
    Plot the first two objective coordinates, even when the archive has more objectives.
    The design panel uses the first two design coordinates.
    For one design variable, plot that coordinate against the first objective value.
    With more than two objectives, a full-space nondominated point can be dominated in this
    projection.
    Connecting stored points guides the eye; it does not certify a continuous frontier or feasible
    intermediate designs.
    """

    objective_count = result.pareto_objectives.shape[1]
    if objective_count < 2:
        raise ValueError("multiobjective plotting requires at least two objectives.")
    renderer = _history_renderer(line_type)
    styles = style_options or ProgressStyleOptions()
    archive_rows = result.pareto_designs.shape[0]
    population_rows = result.final_population_objectives.shape[0] if show_population else 0
    _preflight_plot(
        _PlotWork(
            samples=archive_rows + population_rows,
            panels=2,
            memory_bytes=archive_rows * (objective_count + 5) * 8
            + population_rows * 2 * 8 * 2
            + 2 * 500 * 400 * 4 * 2,
        ),
        (plot_options or PlotOptions()).resource_policy,
        operation="Pareto display",
    )
    figure, axes_array = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    if show_population:
        axes[0].scatter(
            result.final_population_objectives[:, 0],
            result.final_population_objectives[:, 1],
            label="population",
            **_artist_options({"alpha": 0.35}, styles.final_population),
        )
    order = np.argsort(result.pareto_objectives[:, 0], kind="stable")
    front = result.pareto_objectives[order]
    _plot_history(
        axes[0],
        front[:, 0],
        front[:, 1],
        line_type=renderer,
        options=_artist_options({"marker": "o", "label": "Pareto front"}, styles.objective_line),
    )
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
        axes[1].scatter(
            result.pareto_designs[:, 0],
            result.pareto_objectives[:, 0],
            **_artist_options({}, styles.optimum_candidate),
        )
        axes[1].set_ylabel(objective_names[0])
        if use_design_space_as_axis_limits:
            axes[1].set_xlim(
                *_finite_limits(result.problem.bounds.lower[0], result.problem.bounds.upper[0])
            )
    else:
        axes[1].scatter(
            result.pareto_designs[:, 0],
            result.pareto_designs[:, 1],
            **_artist_options({}, styles.optimum_candidate),
        )
        axes[1].set_ylabel(design_names[1])
        if use_design_space_as_axis_limits:
            axes[1].set_xlim(
                *_finite_limits(result.problem.bounds.lower[0], result.problem.bounds.upper[0])
            )
            axes[1].set_ylim(
                *_finite_limits(result.problem.bounds.lower[1], result.problem.bounds.upper[1])
            )
    axes[1].set_xlabel(design_names[0])
    for axis in axes:
        _set_grid(axis, show_grid)
    figure.tight_layout()
    return _finalize_plot(
        PlotResult(figure, axes),
        plot_options,
        "multiobjective_results.png",
    )
