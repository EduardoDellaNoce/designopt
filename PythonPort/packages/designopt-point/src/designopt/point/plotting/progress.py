"""Draw objective and constraint histories beside recorded design trajectories.

Animations reveal retained points and population states in sequence.
Optional contours evaluate objective or constraint callbacks on coordinate slices.
The plots show recorded optimization progress without executing a solver.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations, islice

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.lines import Line2D

from designopt.point.results import (
    ConstrainedIteration,
    OptimizationResult,
    PopulationOptimizationResult,
)

from .animation import plot_create_gif_video_slider
from .base import (
    AnimationController,
    AnimationOptions,
    HistoryRenderer,
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    SliderOptions,
    _artist_options,
    _close_new_figures_on_error,
    _constraint_grids,
    _contour_sample_count,
    _design_limits,
    _finalize_plot,
    _history_renderer,
    _objective_grid,
    _plot_contour,
    _plot_history,
    _PlotWork,
    _population_iterations,
    _preflight_plot,
    _set_design_axis_limits,
    _set_grid,
    _variable_names,
)


@_close_new_figures_on_error
def plot_objective_value_progress_2d(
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
    variable_names: tuple[str, str] | None = None,
    style_options: ProgressStyleOptions | None = None,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
    slider_options: SliderOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot a two-dimensional optimization path over its objective contour.

    Parameters
    ----------
    result : OptimizationResult
        Two-variable scalar result providing accepted-point and objective histories.
    algorithm : str | None
        Algorithm label displayed in the figure. No solver is executed.
    show_contour : bool
        Whether to draw the objective contour background.
    contour_levels : int | Sequence[float]
        Number or locations of contour levels to draw.
    contour_resolution : int
        Number of grid samples per plotted design dimension.
    contour_use_design_space_limits : bool
        Evaluate contours over problem bounds instead of history limits.
    include_legend : bool
        Whether to add a legend for labeled artists.
    include_arrow : bool
        Whether to draw a direction arrow on the trajectory.
    arrow_scale : float
        Arrowhead width as a fraction of the larger coordinate display span.
    line_type : HistoryRenderer
        Requested Matplotlib line or trajectory representation.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    show_grid : bool | str
        Whether to display axes grid lines.
    variable_names : tuple[str, str] | None
        Optional labels for design variables.
    style_options : ProgressStyleOptions | None
        Per-artist overrides for contours, paths, points, populations, arrows,
        and the objective-history line; defaults use Matplotlib style settings.
    animate : bool
        Whether to return an animated rather than static rendering.
    animation_options : AnimationOptions | None
        Frame rate, save, and pause controls used when animated.
    slider_options : SliderOptions | None
        Interactive slider visibility, placement, labeling, and initial frame.
    plot_options : PlotOptions | None
        Static finalization controls for grid, title, figure size, saving, and closing.

    Returns
    -------
    PlotResult | AnimationController
        Static contour/path/objective-history figure, or a controller that
        reveals the accepted trajectory one iteration per frame.

    Notes
    -----
    Require exactly two design variables, then use the shared pairwise progress drawing routine.
    Recorded scalar values color trajectory points.
    Backgrounds prefer the saved ``result.merit_function`` and otherwise evaluate the problem
    objective.
    A merit value combines objectives into one scalar and applies the saved constraint penalty
    policy.
    See :class:`~designopt.point.results.OptimizationResult` for the ``evaluation_options``
    contract.
    Recorded scalar histories follow the method's evaluation policy at the full recorded designs.
    Background evaluations can call user callbacks again; they do not alter completed solver counts.
    """

    if result.problem.bounds.dimension != 2:
        raise ValueError("plot_objective_value_progress_2d requires two variables.")
    return plot_objective_value_progress_nd(
        result,
        algorithm=algorithm,
        show_contour=show_contour,
        contour_levels=contour_levels,
        contour_resolution=contour_resolution,
        contour_use_design_space_limits=contour_use_design_space_limits,
        include_legend=include_legend,
        include_arrow=include_arrow,
        arrow_scale=arrow_scale,
        line_type=line_type,
        use_design_space_as_axis_limits=use_design_space_as_axis_limits,
        show_grid=show_grid,
        variable_names=variable_names,
        style_options=style_options,
        animate=animate,
        animation_options=animation_options,
        slider_options=slider_options,
        plot_options=plot_options,
        default_filename="objective_progress_2d.png",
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
    slider_options: SliderOptions | None = None,
    plot_options: PlotOptions | None = None,
    default_filename: str = "objective_progress.png",
    selected_pairs: Sequence[tuple[int, int]] | None = None,
    panel_budget: int | None = None,
) -> PlotResult | AnimationController:
    """Plot selected pairwise design projections and scalar objective history.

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
        Number or locations of contour levels to draw.
    contour_resolution : int
        Number of grid samples per plotted design dimension.
    contour_use_design_space_limits : bool
        Evaluate contours over problem bounds instead of history limits.
    include_legend : bool
        Whether to add a legend for labeled artists.
    include_arrow : bool
        Whether to draw a direction arrow on the trajectory.
    arrow_scale : float
        Arrowhead width as a fraction of the larger coordinate display span.
    line_type : HistoryRenderer
        Requested Matplotlib line or trajectory representation.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    show_grid : bool | str
        Whether to display axes grid lines.
    variable_names : tuple[str, ...] | None
        Optional labels for design variables.
    style_options : ProgressStyleOptions | None
        Per-artist contour, path, point, population, arrow, and objective-line overrides.
    animate : bool
        Whether to return an animated rather than static rendering.
    animation_options : AnimationOptions | None
        Frame rate, save, and pause controls when animated; initial frame is a slider option.
    slider_options : SliderOptions | None
        Interactive slider visibility, placement, labeling, and initial frame.
    plot_options : PlotOptions | None
        Static grid, title, figure-size, save, and close controls.
    default_filename : str
        Filename used when ``plot_options.save_path`` names an output directory.
    selected_pairs : sequence of pairs, optional
        Zero-based (first index is 0) coordinate projections to draw; defaults to every unordered
        pair.
    panel_budget : int | None
        Maximum total panels, including objective history. Extra pairs are omitted.

    Returns
    -------
    PlotResult | AnimationController
        Static pairwise projections plus objective history, or a controller
        revealing path, population, arrows, and history through time.

    Notes
    -----
    Use unordered coordinate pairs unless explicit pairs select other projections.
    Hold coordinates outside each contour pair at their initial values.
    Each background is a fixed coordinate slice; the path projects full recorded designs onto that
    pair.
    When omitted coordinates change, recorded scalar values generally differ from the background at
    the same projected coordinates.
    Point colors and the objective-history panel show scalar values for the full recorded designs.
    Backgrounds prefer the saved ``result.merit_function`` and otherwise evaluate the problem
    objective.
    A merit value combines objectives into one scalar and applies the saved constraint penalty
    policy.
    See :class:`~designopt.point.results.OptimizationResult` for the ``evaluation_options``
    contract.
    Recorded scalar histories follow the method's evaluation policy at the full recorded designs.
    Background evaluations can call user callbacks again; they do not alter completed solver counts.
    The objective panel uses retained iteration numbers.
    A panel budget limits coordinate views while keeping the objective history.
    Animation reveals the trajectory and, for population results, the corresponding retained
    populations.
    Frame indices select stored states; axes and iteration captions use the saved
    completed-iteration identifiers.
    Sparse retention therefore does not renumber completed solver work.
    """

    dimension = result.problem.bounds.dimension
    names = _variable_names(dimension, variable_names)
    renderer = _history_renderer(line_type)
    if not np.isfinite(arrow_scale) or arrow_scale < 0.0:
        raise ValueError("arrow_scale must be finite and nonnegative.")
    styles = style_options or ProgressStyleOptions()
    policy = (plot_options or PlotOptions()).resource_policy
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
    grid_rows = _contour_sample_count(contour_resolution) if show_contour and pair_count else 0
    population_result = result if isinstance(result, PopulationOptimizationResult) else None
    population_frames = (
        _population_iterations(population_result) if population_result and animate else ()
    )
    population_rows = 0
    if population_result is not None and pair_count:
        population_rows = len(population_result.final_population)
        if animate:
            population_rows = max(
                population_rows,
                len(population_result.initial_population),
                *(len(item.population) for item in population_frames),
            )
    _preflight_plot(
        _PlotWork(
            samples=max(len(result.history) + 1 + population_rows, grid_rows),
            evaluations=pair_count * grid_rows,
            pairs=pair_count,
            panels=panel_count,
            memory_bytes=panel_count * 1800 * 1500 * 4
            + pair_count * grid_rows * (dimension + 3) * 8 * 2
            + pair_count * population_rows * 2 * 8 * 2
            + (len(result.history) + 1) * dimension * 8 * 2,
        ),
        policy,
        operation="progress display",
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
    path_scatters: list[PathCollection] = []
    path_lines: list[Line2D] = []
    population_scatters: list[PathCollection | None] = []
    arrow_artists: list[Artist | None] = []
    for axis, (first, second) in zip(axes, pairs, strict=False):
        if show_contour:
            x_grid, y_grid, values = _objective_grid(
                result,
                first,
                second,
                resolution=contour_resolution,
                resource_policy=(plot_options or PlotOptions()).resource_policy,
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
        if isinstance(result, PopulationOptimizationResult):
            population_scatter = axis.scatter(
                result.final_population[:, first],
                result.final_population[:, second],
                label="final population",
                **_artist_options({"alpha": 0.3}, styles.final_population),
            )
        else:
            population_scatter = None
        population_scatters.append(population_scatter)
        path_scatter = axis.scatter(
            path[:, first],
            path[:, second],
            c=objective_history,
            label="Recorded points",
            **_artist_options({}, styles.optimum_candidate),
        )
        path_line = axis.plot(
            path[:, first],
            path[:, second],
            label=algorithm or "optimization",
            **_artist_options({}, styles.path),
        )[0]
        path_scatters.append(path_scatter)
        path_lines.append(path_line)
        arrow_artist: Artist | None = None
        if include_arrow and path.shape[0] > 1:
            delta = path[-1, [first, second]] - path[-2, [first, second]]
            arrow_artist = axis.arrow(
                path[-2, first],
                path[-2, second],
                delta[0],
                delta[1],
                length_includes_head=True,
                head_width=arrow_scale
                * max(
                    np.ptp(axis.get_xlim()),
                    np.ptp(axis.get_ylim()),
                ),
                **_artist_options({"color": "tab:red"}, styles.direction_arrow),
            )
        arrow_artists.append(arrow_artist)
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
    if animate:
        figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    else:
        figure.tight_layout()
    if not animate:
        return _finalize_plot(PlotResult(figure, axes), plot_options, default_filename)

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
        Reveal the recorded path and objective values through the selected frame.
        Use stored iteration identifiers for the objective axis and aligned population frames.
        Reuse shared projection artists and replace only the current displacement arrows.
        Keep this callback nested because it shares artist lists, path data, and coordinate pairs.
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
                delta = path[stop - 1, [first, second]] - path[stop - 2, [first, second]]
                new_arrow = axes[index].arrow(
                    path[stop - 2, first],
                    path[stop - 2, second],
                    delta[0],
                    delta[1],
                    length_includes_head=True,
                    head_width=arrow_scale
                    * max(np.ptp(axes[index].get_xlim()), np.ptp(axes[index].get_ylim())),
                    **_artist_options({"color": "tab:red"}, styles.direction_arrow),
                )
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
        figure,
        objective_history.size,
        update,
        animation_options=animation_options,
        slider_options=slider_options,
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
    slider_options: SliderOptions | None = None,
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
        Draw zero contours for every nonlinear inequality and equality residual.
    contour_levels : int | Sequence[float]
        Number or locations of contour levels to draw.
    contour_resolution : int
        Number of grid samples per plotted design dimension.
    contour_use_design_space_limits : bool
        Evaluate contours over problem bounds instead of history limits.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    arrow_scale : float
        Scale for the static schematic reference arrow, relative to each coordinate display span.
        Normalize the lower-corner-to-second-retained-point direction, then stretch its components
        by these spans.
    include_legend : bool
        Whether to add a legend for labeled artists.
    style_options : ProgressStyleOptions | None
        Per-artist overrides for contour, path, point, and constraint artists.
    animate : bool
        Whether to return an animated rather than static rendering.
    animation_options : AnimationOptions | None
        Frame rate, export, and pause controls when animated.
    slider_options : SliderOptions | None
        Interactive slider visibility, placement, labeling, and initial frame.
    plot_options : PlotOptions | None
        Static grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult | AnimationController
        Static spatial and objective/violation history axes, or a controller
        revealing the accepted constrained path by iteration.

    Notes
    -----
    Use retained constraint records to calculate raw aggregate violation.
    Sum positive inequality residuals and absolute equality residuals with zero tolerance allowance.
    A positive raw aggregate can coexist with feasibility accepted under nonzero source tolerances.
    Residual units and scaling affect this sum; it need not equal the solver merit or recovery
    objective.
    Recovery instead squares equality residuals. The displayed measure preserves the recorded
    residual values.
    Two-variable results show spatial progress beside objective and violation histories.
    Other dimensions support static history panels only. Animation requires exactly two variables.
    Optional boundaries are zero contours of each constraint residual.
    Backgrounds prefer the saved ``result.merit_function`` and otherwise evaluate the problem
    objective.
    A merit value combines objectives into one scalar and applies the saved constraint penalty
    policy.
    See :class:`~designopt.point.results.OptimizationResult` for the ``evaluation_options``
    contract.
    Recorded scalar histories follow the method's evaluation policy at the full recorded designs.
    Background evaluations can call user callbacks again; they do not alter completed solver counts.
    The reference arrow starts at ten percent of each coordinate span above the lower display
    corner.
    Let ``d`` run from that corner to the second retained path point and let ``s`` contain the
    display spans.
    The arrow displacement is ``arrow_scale * s * d / ||d||``; a zero direction gives zero
    displacement.
    This arrow remains fixed across animation frames and does not connect accepted iterates.
    With unequal spans, component-wise stretching can change the arrow's direction in design units.
    The method name labels the figure; it does not start a solver.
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
    policy = (plot_options or PlotOptions()).resource_policy
    query_rows = (
        _contour_sample_count(contour_resolution)
        if show_contour or show_constraint_boundaries
        else 0
    )
    query_groups = int(show_contour) + int(
        show_constraint_boundaries and result.problem.constraints is not None
    )
    _preflight_plot(
        _PlotWork(
            samples=max(len(result.history) + 1, query_rows),
            evaluations=query_rows * query_groups,
            panels=2,
            memory_bytes=2 * 500 * 400 * 4 * 2 + query_rows * 5 * 8 * 2,
        ),
        policy,
        operation="constraint progress display",
    )
    figure, axes_array = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    spatial_axis, history_axis = axes
    if show_contour or show_constraint_boundaries:
        x_grid, y_grid, objective_grid = _objective_grid(
            result,
            0,
            1,
            resolution=contour_resolution,
            resource_policy=(plot_options or PlotOptions()).resource_policy,
            use_design_space_limits=contour_use_design_space_limits,
            evaluate_objective=show_contour,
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
    if show_constraint_boundaries and result.problem.constraints is not None:
        points = np.column_stack((x_grid.reshape(-1), y_grid.reshape(-1)))
        inequality, equality = _constraint_grids(result, points, None, resource_policy=policy)
        for index in range(inequality.shape[1]):
            _plot_contour(
                spatial_axis,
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
                spatial_axis,
                x_grid,
                y_grid,
                equality[:, index].reshape(x_grid.shape),
                levels=[0.0],
                **_artist_options(
                    {"colors": "tab:blue", "linewidths": 2.0},
                    styles.equality_constraint,
                ),
            )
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
    spatial_axis.quiver(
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
    if include_legend:
        spatial_axis.legend()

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
        label="Constraint violation",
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
        return _finalize_plot(PlotResult(figure, axes), plot_options, "constraint_progress.png")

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
        Reveal the path and objective prefix, then include only constraint records already reached.
        Constraint frame positions preserve alignment when the history mixes record types.
        Stored iteration identifiers preserve completed-work coordinates when retention is sparse.
        Keep this callback nested because it shares paths, histories, frame maps, and artists.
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
        figure,
        path.shape[0],
        update,
        animation_options=animation_options,
        slider_options=slider_options,
    )


def _constraint_history_plot(
    records: Sequence[ConstrainedIteration],
    optimization_method: str | None,
    plot_options: PlotOptions | None,
) -> PlotResult:
    """Plot recorded objective values and aggregate constraint violations.

    Draw objective values associated with retained constraint records beside their aggregate
    violations.
    Use each record's stored iteration identifier for both channels.
    Complete records keep objective and violation evidence attached to the same design.

    Parameters
    ----------
    records : Sequence[ConstrainedIteration]
        Selected records with aligned objectives, residuals, and retained iteration identifiers.
    optimization_method : str | None
        Optional method label for the figure.
    plot_options : PlotOptions | None
        Scoped formatting, output, and resource limits.

    Returns
    -------
    PlotResult
        Objective and violation histories against the same retained iteration coordinates.
    """
    _preflight_plot(
        _PlotWork(
            samples=len(records),
            panels=2,
            memory_bytes=len(records) * 3 * 8 + 2 * 500 * 400 * 4 * 2,
        ),
        (plot_options or PlotOptions()).resource_policy,
        operation="constraint history display",
    )
    figure, axes_array = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    iterations = [item.iteration for item in records]
    axes[0].plot(iterations, [item.objective_value for item in records], marker="o")
    axes[0].set_ylabel("Objective")
    violation = [float(item.constraints.violation()[0]) for item in records]
    axes[1].plot(iterations, violation, marker="o")
    axes[1].set_ylabel("Aggregate constraint violation")
    for axis in axes:
        axis.set_xlabel("Iteration")
        axis.grid(True)
    figure.suptitle(optimization_method or "Constrained optimization")
    figure.tight_layout()
    return _finalize_plot(PlotResult(figure, axes), plot_options, "constraint_progress.png")
