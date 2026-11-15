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

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.contour import QuadContourSet
from matplotlib.lines import Line2D

from designoptpy.point.results import (
    ConstrainedIteration,
    OptimizationResult,
    PopulationOptimizationResult,
)

from .animation import AnimationController, AnimationOptions, plot_create_gif_video_slider
from .base import (
    HistoryRenderer,
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    _artist_options,
    _close_new_figures_on_error,
    _design_limits,
    _finalize_plot,
    _history_renderer,
    _objective_grid,
    _plot_contour,
    _plot_history,
    _population_iterations,
    _set_design_axis_limits,
    _set_grid,
    _variable_names,
    plot_constraint_boundaries_2d,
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
        Algorithm label displayed in the figure. No solver is executed.
    show_contour : bool
        Whether to draw the objective contour background.
    contour_levels : int | Sequence[float]
        Positive number of contour levels, or the level values in increasing order, as
        Matplotlib ``contour`` accepts them.
    contour_resolution : int
        Number of grid samples per plotted design dimension, at least two.
    contour_use_design_space_limits : bool
        Whether to evaluate contours over problem bounds instead of history limits.
    include_legend : bool
        Whether to add a legend for labeled artists.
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
        Optional labels for design variables.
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
        Extra pairs are omitted.

    Returns
    -------
    PlotResult | AnimationController
        Static pairwise projections plus objective history, or a controller
        revealing path, population, arrows, and history through time.

    Notes
    -----
    The function uses unordered coordinate pairs unless explicit pairs select other projections.
    It holds coordinates outside each contour pair at their initial values. Each background is a
    fixed coordinate slice; the path projects full recorded designs onto that pair. When omitted
    coordinates change, recorded scalar values generally differ from the background at the same
    projected coordinates.
    Point colors and the objective-history panel show scalar values for the full recorded designs.
    Backgrounds prefer the saved ``result.merit_function`` and otherwise evaluate the problem
    objective. A merit value combines objectives into one scalar and applies the saved constraint
    penalty policy. See :class:`~designoptpy.point.results.OptimizationResult` for the
    ``evaluation_options`` contract. Recorded scalar histories follow the method's evaluation policy
    at the full recorded designs. Background evaluations can call user callbacks again; they do not
    alter completed solver counts. The objective panel uses retained iteration numbers. A panel
    budget limits coordinate views while keeping the objective history. Animation reveals the
    trajectory and, for population results, the corresponding retained populations. Frame indices
    select stored states; axes and iteration captions use the saved completed-iteration identifiers.
    Sparse retention therefore does not renumber completed solver work.
    """

    dimension = result.problem.bounds.dimension
    names = _variable_names(dimension, variable_names)
    renderer = _history_renderer(line_type)
    if not np.isfinite(arrow_scale) or arrow_scale < 0.0:
        raise ValueError("arrow_scale must be finite and nonnegative.")
    styles = style_options or ProgressStyleOptions()
    if panel_budget is not None and (
        isinstance(panel_budget, bool)
        or not isinstance(panel_budget, (int, np.integer))
        or panel_budget < 1
    ):
        raise ValueError("panel_budget must be a positive integer.")
    pair_count = dimension * (dimension - 1) // 2 if selected_pairs is None else len(selected_pairs)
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
    figure, axes_array = plt.subplots(
        1,
        panel_count,
        figsize=(5.0 * panel_count, 4.0),
        squeeze=False,
    )
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    path = result.point_history
    objective_history = result.objective_history
    iteration_coordinates = np.asarray([0, *(item.iteration for item in result.history)])
    arrow_options = _artist_options({"color": "tab:red"}, styles.direction_arrow)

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

    path_scatters: list[PathCollection] = []
    path_lines: list[Line2D] = []
    population_scatters: list[PathCollection | None] = []
    arrow_artists: list[Artist | None] = []
    for axis, (first, second) in zip(axes, pairs, strict=False):
        if show_contour:
            x_grid, y_grid, values, _ = _objective_grid(
                result,
                first,
                second,
                resolution=contour_resolution,
                use_design_space_limits=contour_use_design_space_limits,
            )
            _plot_contour(
                axis,
                x_grid,
                y_grid,
                values,
                levels=contour_levels,
                **_artist_options({}, styles.contour),
            )
        if population_result is not None:
            population_scatter = axis.scatter(
                population_result.final_population[:, first],
                population_result.final_population[:, second],
                label="final population",
                **_artist_options({"alpha": 0.3}, styles.final_population),
            )
        else:
            population_scatter = None
        population_scatters.append(population_scatter)
        path_scatters.append(
            axis.scatter(
                path[:, first],
                path[:, second],
                c=objective_history,
                label="Recorded points",
                **_artist_options({}, styles.optimum_candidate),
            )
        )
        path_lines.append(
            axis.plot(
                path[:, first],
                path[:, second],
                label=algorithm or "optimization",
                **_artist_options({}, styles.path),
            )[0]
        )
        # The static arrow uses the axis span before design limits are applied.
        arrow_artists.append(
            step_arrow(axis, first, second, path.shape[0] - 1)
            if include_arrow and path.shape[0] > 1
            else None
        )
        axis.set_xlabel(names[first])
        axis.set_ylabel(names[second])
        if use_design_space_as_axis_limits:
            _set_design_axis_limits(axis, result, first, second)
        _set_grid(axis, show_grid)
        if include_legend:
            axis.legend()
    objective_axis = axes[-1]
    objective_artists = _plot_history(
        objective_axis,
        iteration_coordinates,
        objective_history,
        line_type=renderer,
        options=_artist_options(
            {"marker": "o", "label": algorithm or "objective"}, styles.objective_line
        ),
    )
    objective_line = next(
        (artist for artist in objective_artists if isinstance(artist, Line2D)), None
    )
    objective_axis.set_xlabel("Iteration")
    objective_axis.set_ylabel("Objective")
    _set_grid(objective_axis, show_grid)
    if include_legend:
        objective_axis.legend()
    if not animate:
        figure.tight_layout()
        return _finalize_plot(PlotResult(figure, axes), plot_options, "objective_progress.png")
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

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
        updated: list[Artist] = []
        for index, ((first, second), scatter, line, population_scatter) in enumerate(
            zip(pairs, path_scatters, path_lines, population_scatters, strict=True)
        ):
            scatter.set_offsets(path[:stop, [first, second]])
            scatter.set_array(objective_history[:stop])
            line.set_data(path[:stop, first], path[:stop, second])
            updated.extend((scatter, line))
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
        if objective_line is not None:
            objective_line.set_data(iteration_coordinates[:stop], objective_history[:stop])
            updated.append(objective_line)
            for artist in objective_artists:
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
        figure.suptitle(f"{algorithm or 'Optimization'} - Iteration {iteration_coordinates[frame]}")
        return tuple(updated)

    return plot_create_gif_video_slider(
        figure, objective_history.size, update, animation_options=animation_options
    )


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
    use_design_space_as_axis_limits: bool = True,
    arrow_scale: float = 0.01,
    include_legend: bool = True,
    style_options: ProgressStyleOptions | None = None,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot constrained spatial progress and objective/violation histories.

    Parameters
    ----------
    result : OptimizationResult
        Constrained result whose history contains ``ConstrainedIteration``
        residual matrices alongside accepted design/objective history.
    optimization_method : str | None
        Method label displayed in the figure. No solver is executed.
    design_variable_names : tuple[str, str] | None
        Labels for the plotted design coordinates.
    show_contour : bool
        Whether to draw the objective contour background.
    show_constraint_boundaries : bool
        Whether to draw zero contours for every inequality and equality residual through
        ``plot_constraint_boundaries_2d``. Boundaries receive numbered labels by constraint kind.
    contour_levels : int | Sequence[float]
        Positive number of contour levels, or the level values in increasing order, as
        Matplotlib ``contour`` accepts them.
    contour_resolution : int
        Number of grid samples per plotted design dimension, at least two.
    contour_use_design_space_limits : bool
        Whether to evaluate contours over problem bounds instead of history limits.
    use_design_space_as_axis_limits : bool
        Whether to use problem bounds instead of observed data to set axis limits.
    arrow_scale : float
        Scale for the static schematic reference arrow, relative to each coordinate display span.
        The function normalizes the lower-corner-to-second-retained-point direction, then
        stretches its components by these spans.
    include_legend : bool
        Whether to add a legend for labeled artists, including each constraint boundary.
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
        Static spatial and objective/violation history axes, or a controller
        revealing the accepted constrained path by iteration.

    Notes
    -----
    The function uses retained constraint records to calculate the raw largest constraint
    violation: the largest positive inequality residual or absolute equality residual, with zero
    tolerance allowance (``ConstraintValues.violation``). A positive raw violation can coexist with
    feasibility accepted under nonzero source tolerances. Residual units and scaling affect this
    value; it need not equal the solver merit or recovery objective. Recovery instead sums
    positive inequalities and squared equality residuals. The displayed measure preserves the
    recorded residual values. Two-variable results show spatial progress beside objective and
    violation histories. Other dimensions support static history panels only. Animation requires
    exactly two variables. Optional boundaries are zero contours of each constraint residual.
    Backgrounds prefer the saved ``result.merit_function`` and otherwise evaluate the problem
    objective. A merit value combines
    objectives into one scalar and applies the saved constraint penalty policy. See
    :class:`~designoptpy.point.results.OptimizationResult` for the ``evaluation_options`` contract.
    Recorded scalar histories follow the method's evaluation policy at the full recorded designs.
    Background evaluations can call user callbacks again; they do not alter completed solver counts.
    The constraint boundaries use one constraint evaluation of the grid; with a merit background,
    it is the evaluation of the merit batch. Each constraint callback runs once per grid row.
    The reference arrow starts at ten percent of each coordinate span above the lower display
    corner. Let ``d`` run from that corner to the second retained path point and let ``s`` contain
    the display spans. The arrow displacement is ``arrow_scale * s * d / ||d||``; a zero direction
    gives zero displacement. This arrow remains fixed across animation frames and does not connect
    accepted iterates. With unequal spans, component-wise stretching can change the arrow's
    direction in design units. The method name labels the figure; it does not start a solver.
    """

    records = tuple(item for item in result.history if isinstance(item, ConstrainedIteration))
    if not records:
        raise ValueError("result has no constrained-iteration trace.")
    if result.problem.bounds.dimension != 2:
        if animate:
            raise ValueError("animated constrained progress requires exactly two variables.")
        return _constraint_history_plot(records, optimization_method, plot_options)
    if not np.isfinite(arrow_scale) or arrow_scale < 0.0:
        raise ValueError("arrow_scale must be finite and nonnegative.")
    names = _variable_names(2, design_variable_names)
    styles = style_options or ProgressStyleOptions()
    figure, axes_array = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    spatial_axis, history_axis = axes
    if show_contour or show_constraint_boundaries:
        # The boundaries use the constraint values that the merit batch of the grid observes.
        x_grid, y_grid, objective_grid, grid_constraints = _objective_grid(
            result,
            0,
            1,
            resolution=contour_resolution,
            use_design_space_limits=contour_use_design_space_limits,
            evaluate_objective=show_contour,
            include_constraints=show_constraint_boundaries and result.problem.has_constraints,
        )
    if show_contour:
        _plot_contour(
            spatial_axis,
            x_grid,
            y_grid,
            objective_grid,
            levels=contour_levels,
            **_artist_options({}, styles.contour),
        )
    boundary_handles: tuple[QuadContourSet, ...] = ()
    if show_constraint_boundaries and result.problem.has_constraints:
        assert grid_constraints is not None
        inequality_handles, equality_handles = plot_constraint_boundaries_2d(
            spatial_axis,
            x_grid,
            y_grid,
            grid_constraints.inequality,
            grid_constraints.equality,
            inequality_options=styles.inequality_constraint,
            equality_options=styles.equality_constraint,
        )
        boundary_handles = (*inequality_handles, *equality_handles)
    path = result.point_history
    initial = spatial_axis.scatter(
        path[0, 0],
        path[0, 1],
        label="Initial point",
        **_artist_options({"marker": "o", "s": 100.0, "color": "tab:green"}, styles.initial_point),
    )
    intermediate = spatial_axis.scatter(
        path[1:-1, 0],
        path[1:-1, 1],
        label="Intermediate points",
        **_artist_options({"marker": "o", "s": 80.0, "color": "black"}, styles.intermediate_point),
    )
    final = spatial_axis.scatter(
        path[-1, 0],
        path[-1, 1],
        label="Final point",
        **_artist_options(
            {"marker": "o", "s": 100.0, "color": "yellow", "edgecolor": "black"},
            styles.final_point,
        ),
    )
    path_line = spatial_axis.plot(
        path[:, 0],
        path[:, 1],
        label="Path",
        **_artist_options({"color": "black", "linestyle": "--", "linewidth": 2.0}, styles.path),
    )[0]
    lower = np.asarray([_design_limits(result, coordinate)[0] for coordinate in range(2)])
    span = np.asarray([np.ptp(_design_limits(result, coordinate)) for coordinate in range(2)])
    start = lower + 0.1 * span
    reference = path[min(1, path.shape[0] - 1)] - lower
    reference_norm = float(np.linalg.norm(reference))
    direction = np.zeros(2) if reference_norm == 0.0 else reference / reference_norm
    reference_arrow = spatial_axis.quiver(
        start[0],
        start[1],
        *(arrow_scale * span * direction),
        angles="xy",
        scale_units="xy",
        scale=1.0,
        label="Reference displacement",
        **_artist_options({"color": "black"}, styles.direction_arrow),
    )
    spatial_axis.set_xlabel(names[0])
    spatial_axis.set_ylabel(names[1])
    if use_design_space_as_axis_limits:
        _set_design_axis_limits(spatial_axis, result, 0, 1)
    _set_grid(spatial_axis, True)
    legend_handles: list[Artist] = []
    if include_legend:
        # Matplotlib contour sets need their own legend symbols.
        for boundary in boundary_handles:
            symbols, _ = boundary.legend_elements()
            for symbol in symbols:
                symbol.set_label(boundary.get_label())
            legend_handles.extend(symbols)
        legend_handles.extend((initial, intermediate, final, path_line, reference_arrow))
        spatial_axis.legend(handles=legend_handles)

    objective_values = result.objective_history
    iteration_coordinates = np.asarray([0, *(item.iteration for item in result.history)])
    objective_line = history_axis.plot(
        iteration_coordinates,
        objective_values,
        label="Objective",
        **_artist_options({"marker": "o"}, styles.objective_line),
    )[0]
    violation_values = np.asarray([float(item.constraints.violation()[0]) for item in records])
    violation_iterations = np.asarray([item.iteration for item in records])
    # Path row k + 1 belongs to history record k. Violation values use the same row numbers.
    constrained_frames = np.asarray(
        [
            index + 1
            for index, item in enumerate(result.history)
            if isinstance(item, ConstrainedIteration)
        ]
    )
    violation_line = history_axis.plot(
        violation_iterations,
        violation_values,
        label="Largest constraint violation",
        **_artist_options({"marker": "s", "color": "tab:red"}, styles.violation_history),
    )[0]
    history_axis.set_xlabel("Iteration")
    history_axis.set_ylabel("Value")
    _set_grid(history_axis, True)
    if include_legend:
        history_axis.legend()
    figure.suptitle(optimization_method or "Constrained optimization")
    figure.tight_layout()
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
            Initial, intermediate, final, path, objective, and violation artists.

        Notes
        -----
        The callback reveals the path and objective prefix, then includes only constraint records
        already reached. Constraint frame positions preserve alignment when the history mixes
        record types. Stored iteration identifiers preserve completed-work coordinates when
        retention is sparse. This callback stays nested because it shares paths, histories, frame
        maps, and artists.
        """
        stop = frame + 1
        path_line.set_data(path[:stop, 0], path[:stop, 1])
        intermediate.set_offsets(path[1 : max(1, stop - 1), :2])
        final.set_offsets(
            path[stop - 1 : stop, :2] if frame == path.shape[0] - 1 else np.empty((0, 2))
        )
        objective_line.set_data(iteration_coordinates[:stop], objective_values[:stop])
        violation_stop = int(np.count_nonzero(constrained_frames <= frame))
        violation_line.set_data(
            violation_iterations[:violation_stop], violation_values[:violation_stop]
        )
        figure.suptitle(
            f"{optimization_method or 'Constrained optimization'} - "
            f"Iteration {iteration_coordinates[frame]}"
        )
        return initial, intermediate, final, path_line, objective_line, violation_line

    return plot_create_gif_video_slider(
        figure, path.shape[0], update, animation_options=animation_options
    )


def _constraint_history_plot(
    records: Sequence[ConstrainedIteration],
    optimization_method: str | None,
    plot_options: PlotOptions | None,
) -> PlotResult:
    """Plot recorded objective values and largest constraint violations.

    The function draws objective values associated with retained constraint records beside their
    largest constraint violations (``ConstraintValues.violation``). It uses each record's stored
    iteration identifier for objective and violation histories. Complete records keep their
    evidence attached to the same design.

    Parameters
    ----------
    records : Sequence[ConstrainedIteration]
        Selected records with aligned objectives, residuals, and retained iteration identifiers.
    optimization_method : str | None
        Optional method label for the figure.
    plot_options : PlotOptions | None
        Scoped formatting and output controls.

    Returns
    -------
    PlotResult
        Objective and violation histories against the same retained iteration coordinates.
    """
    figure, axes_array = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    iterations = [item.iteration for item in records]
    axes[0].plot(iterations, [item.objective_value for item in records], marker="o")
    axes[0].set_ylabel("Objective")
    violation = [float(item.constraints.violation()[0]) for item in records]
    axes[1].plot(iterations, violation, marker="o")
    axes[1].set_ylabel("Largest constraint violation")
    for axis in axes:
        axis.set_xlabel("Iteration")
        axis.grid(True)
    figure.suptitle(optimization_method or "Constrained optimization")
    figure.tight_layout()
    return _finalize_plot(PlotResult(figure, axes), plot_options, "constraint_progress.png")
