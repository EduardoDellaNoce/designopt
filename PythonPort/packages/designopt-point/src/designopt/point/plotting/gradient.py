"""Draw local optimization steps and recorded line-search evaluations.

Gradient views show derivative vectors, search directions, and accepted trajectories.
Line-search views distinguish saved trial phases, selected steps, and failed no-motion fallbacks.
Animations update saved evidence. Optional background curves evaluate the stored objective or merit
callback.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.collections import PathCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D

from designopt.point.problem import _as_real_array
from designopt.point.results import (
    OptimizationResult,
)

from .animation import plot_create_gif_video_slider
from .base import (
    AnimationController,
    AnimationOptions,
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    SliderOptions,
    _artist_options,
    _close_new_figures_on_error,
    _contour_sample_count,
    _finalize_plot,
    _finite_limits,
    _gradient_iterations,
    _label_spatial_axis,
    _objective_grid,
    _plot_contour,
    _plot_objective,
    _plot_spatial_line,
    _PlotWork,
    _preflight_plot,
    _set_grid,
    _set_spatial_limits,
    _set_spatial_line,
    _spatial_quiver,
    _variable_names,
)


@_close_new_figures_on_error
def plot_point_gradient_progress(
    result: OptimizationResult,
    *,
    optimization_method: str = "Conjugate gradient",
    design_variable_names: tuple[str, ...] | None = None,
    arrow_scale: float = 0.01,
    show_contour: bool = True,
    contour_levels: int | Sequence[float] = 10,
    contour_resolution: int = 100,
    contour_use_design_space_limits: bool = True,
    use_design_space_as_axis_limits: bool = True,
    style_options: ProgressStyleOptions | None = None,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
    slider_options: SliderOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot recorded gradients, search directions, and accepted design points.

    Parameters
    ----------
    result : OptimizationResult
        Two- or three-variable local result containing ``GradientIteration``
        gradients, search directions, and accepted points.
    optimization_method : str
        Method label displayed in the figure. No solver is executed.
    design_variable_names : tuple[str, ...] | None
        Labels for the plotted design coordinates.
    arrow_scale : float
        Multiplier for both stored gradient and search-direction vectors.
    show_contour : bool
        Whether to draw the objective contour background.
    contour_levels : int | Sequence[float]
        Number or locations of contour levels to draw.
    contour_resolution : int
        Number of grid samples per plotted design dimension.
    contour_use_design_space_limits : bool
        Evaluate contours over problem bounds instead of history limits.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    style_options : ProgressStyleOptions | None
        Overrides for contours, paths, points, gradient arrows, and search arrows.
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
        Static iteration/detail and accepted-path axes, or a controller stepping
        through gradient and search-direction vectors.

    Notes
    -----
    The detail panel draws each stored gradient and search direction at the starting point.
    The path panel reveals accepted points through the selected frame.
    A gradient measures local scalar increase; the method builds a direction to seek decrease.
    Curvature, conjugacy, and bound projection can make that direction differ from the negative
    gradient.
    Display scaling changes arrow lengths, not their stored values or the method step.
    A nonzero raw gradient can remain at a bound-constrained optimum when the box blocks descent.
    Feasible or projected stationarity, rather than raw-gradient length alone, tests those allowed
    directions.
    Optional contours apply only to two-variable problems.
    Backgrounds prefer the saved ``result.merit_function`` and otherwise evaluate the problem
    objective.
    A merit value combines objectives into one scalar and applies the saved constraint penalty
    policy.
    See :class:`~designopt.point.results.OptimizationResult` for the ``evaluation_options``
    contract.
    Recorded scalar histories follow the method's evaluation policy at the full recorded designs.
    Background evaluations can call user callbacks again; they do not alter completed solver counts.
    The method name labels the figure; it does not start a solver.
    """

    gradient_steps = _gradient_iterations(result)
    if not gradient_steps:
        raise ValueError("result has no gradient iterations.")
    dimension = result.problem.bounds.dimension
    if any(
        step.gradient.size != dimension or step.search_direction.size != dimension
        for step in gradient_steps
    ):
        raise ValueError("gradient and search_direction evidence was not retained for this plot.")
    if dimension not in (2, 3):
        raise ValueError("gradient progress requires two or three variables.")
    if not np.isfinite(arrow_scale):
        raise ValueError("arrow_scale must be finite.")
    names = _variable_names(dimension, design_variable_names)
    styles = style_options or ProgressStyleOptions()
    grid_rows = _contour_sample_count(contour_resolution) if show_contour and dimension == 2 else 0
    _preflight_plot(
        _PlotWork(
            samples=max(len(result.history) + 1, grid_rows),
            evaluations=grid_rows,
            panels=2,
            memory_bytes=2 * 550 * 500 * 4 * 2
            + grid_rows * (dimension + 3) * 8 * 2
            + (len(result.history) + 1) * dimension * 8 * 4,
        ),
        (plot_options or PlotOptions()).resource_policy,
        operation="gradient progress display",
    )
    figure = plt.figure(figsize=(11.0, 5.0))
    iteration_axis = figure.add_subplot(121, projection="3d" if dimension == 3 else None)
    progress_axis = figure.add_subplot(122, projection="3d" if dimension == 3 else None)
    axes = (iteration_axis, progress_axis)
    if show_contour and dimension == 2:
        x_grid, y_grid, objective_grid = _objective_grid(
            result,
            0,
            1,
            resolution=contour_resolution,
            resource_policy=(plot_options or PlotOptions()).resource_policy,
            use_design_space_limits=contour_use_design_space_limits,
        )
        for axis in axes:
            _plot_contour(
                axis,
                x_grid,
                y_grid,
                objective_grid,
                levels=contour_levels,
                **_artist_options({}, styles.contour),
            )
    for axis in axes:
        _label_spatial_axis(axis, names)
        if use_design_space_as_axis_limits:
            _set_spatial_limits(axis, result)
        else:
            observed = result.point_history
            axis.set_xlim(float(observed[:, 0].min()) - 0.05, float(observed[:, 0].max()) + 0.05)
            axis.set_ylim(float(observed[:, 1].min()) - 0.05, float(observed[:, 1].max()) + 0.05)
            if isinstance(axis, Axes3D):
                axis.set_zlim(
                    float(observed[:, 2].min()) - 0.05, float(observed[:, 2].max()) + 0.05
                )
        _set_grid(axis, True)

    empty = np.empty((0, dimension), dtype=np.float64)
    previous_point = _plot_spatial_line(
        iteration_axis,
        empty,
        _artist_options(
            {
                "marker": "o",
                "markersize": 10.0,
                "markerfacecolor": "0.5",
                "markeredgecolor": "0.5",
                "linestyle": "none",
                "label": "Previous point",
            },
            styles.intermediate_point,
        ),
    )
    current_point = _plot_spatial_line(
        iteration_axis,
        empty,
        _artist_options(
            {
                "marker": "o",
                "markersize": 10.0,
                "markerfacecolor": "black",
                "markeredgecolor": "black",
                "linestyle": "none",
                "label": "Current point",
            },
            styles.optimum_candidate,
        ),
    )
    final_point = _plot_spatial_line(
        iteration_axis,
        empty,
        _artist_options(
            {
                "marker": "o",
                "markersize": 10.0,
                "markerfacecolor": "yellow",
                "markeredgecolor": "black",
                "linestyle": "none",
                "label": "Final point",
            },
            styles.final_point,
        ),
    )
    step_line = _plot_spatial_line(
        iteration_axis,
        empty,
        _artist_options(
            {"color": "black", "linestyle": "--", "linewidth": 2.0, "label": "Step"},
            styles.path,
        ),
    )
    accepted_path = _plot_spatial_line(
        progress_axis,
        empty,
        _artist_options(
            {"color": "black", "linestyle": "--", "linewidth": 2.0, "label": "Path"},
            styles.path,
        ),
    )
    accepted_points = _plot_spatial_line(
        progress_axis,
        empty,
        _artist_options(
            {
                "marker": "o",
                "markersize": 10.0,
                "markerfacecolor": "black",
                "markeredgecolor": "black",
                "linestyle": "none",
                "label": "Accepted points",
            },
            styles.intermediate_point,
        ),
    )
    path = result.point_history
    initial_point = _plot_spatial_line(
        progress_axis,
        path[:1],
        _artist_options(
            {
                "marker": "o",
                "markersize": 10.0,
                "markerfacecolor": "tab:green",
                "markeredgecolor": "tab:green",
                "linestyle": "none",
                "label": "Initial point",
            },
            styles.initial_point,
        ),
    )
    iteration_axis.legend()
    progress_axis.legend()
    vector_artists: list[Artist] = []

    def update(frame: int) -> tuple[Artist, ...]:
        """Draw the recorded data for one animation frame.

        Parameters
        ----------
        frame : int
            Zero-based (first index is 0) animation frame index.

        Returns
        -------
        tuple[Artist, ...]
            Point, step, and newly drawn gradient/search-direction artists.

        Notes
        -----
        Select one retained transition and place derivative arrows at its saved starting point.
        Replace the previous arrows and reveal the accepted path through this transition.
        The frame index selects evidence; the record's iteration number identifies completed work.
        Keep this callback nested because it shares the figure artists and current arrow list.
        """
        for artist in vector_artists:
            artist.remove()
        vector_artists.clear()
        step = gradient_steps[frame]
        previous = np.asarray(step.starting_point, dtype=np.float64).reshape(-1)
        current = np.asarray(step.point, dtype=np.float64).reshape(-1)
        _set_spatial_line(previous_point, previous.reshape(1, -1))
        _set_spatial_line(current_point, current.reshape(1, -1))
        _set_spatial_line(
            final_point,
            current.reshape(1, -1) if frame == len(gradient_steps) - 1 else empty,
        )
        _set_spatial_line(step_line, np.vstack((previous, current)))
        gradient_arrow = _spatial_quiver(
            iteration_axis,
            previous,
            arrow_scale * np.asarray(step.gradient, dtype=np.float64),
            _artist_options(
                {"color": "tab:red", "linewidth": 1.5, "label": "Gradient"},
                styles.gradient_arrow,
            ),
        )
        search_arrow = _spatial_quiver(
            iteration_axis,
            previous,
            arrow_scale * np.asarray(step.search_direction, dtype=np.float64),
            _artist_options(
                {"color": "navy", "linewidth": 1.5, "label": "Search direction"},
                styles.search_direction_arrow,
            ),
        )
        vector_artists.extend((gradient_arrow, search_arrow))
        revealed = path[: frame + 2]
        _set_spatial_line(accepted_path, revealed)
        _set_spatial_line(accepted_points, revealed[1:])
        iteration_axis.set_title(
            f"{optimization_method} optimization process - k = {step.iteration}"
        )
        progress_axis.set_title(
            f"{optimization_method} optimization progress - k = {step.iteration}"
        )
        return (
            previous_point,
            current_point,
            final_point,
            step_line,
            accepted_path,
            accepted_points,
            initial_point,
            *vector_artists,
        )

    if animate:
        return plot_create_gif_video_slider(
            figure,
            len(gradient_steps),
            update,
            animation_options=animation_options,
            slider_options=slider_options,
        )
    update(len(gradient_steps) - 1)
    figure.tight_layout()
    return _finalize_plot(PlotResult(figure, axes), plot_options, "gradient_progress.png")


@_close_new_figures_on_error
def plot_point_line_search_progress(
    result: OptimizationResult,
    iteration: int = -1,
    *,
    plot_objective_value_along_line: bool = True,
    objective_value_along_line_discretization: int = 100,
    pause_between_frames: bool = True,
    style_options: ProgressStyleOptions | None = None,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
    slider_options: SliderOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot or animate one complete line-search evaluation trace.

    Parameters
    ----------
    result : OptimizationResult
        Local result whose ``GradientIteration`` history contains line-search evaluations.
    iteration : int
        Index into retained gradient iterations. Negative indices count from the end.
    plot_objective_value_along_line : bool
        Draw a discretized objective curve along the selected search direction.
    objective_value_along_line_discretization : int
        Number of curve samples; must be at least two.
    pause_between_frames : bool
        Optional delay between interactively displayed frames.
    style_options : ProgressStyleOptions | None
        Overrides for objective curve, evaluation categories, and accepted point.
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
        Static trace for the selected line search, or a controller revealing one
        evaluation and its saved phase per frame.

    Notes
    -----
    Select a retained gradient iteration with ordinary Python indexing, including negative indices.
    Draw saved bracketing, sectioning, and backtracking phases separately.
    Armijo records use the backtracking category because they test sufficient decrease.
    Other saved phase names remain distinct instead of being classified as sectioning.
    Highlight the selected design-update step separately from its trial phase.
    Failed backtracking retains the accepted zero step, displayed as a no-motion fallback.
    Its criterion was not satisfied; the rejected trial evidence remains visible.
    Missing objective values become ``NaN`` so they are not drawn as numeric samples.
    The optional background evaluates the saved scalar policy along the recorded search direction.
    Backgrounds prefer the saved ``result.merit_function`` and otherwise evaluate the problem
    objective.
    A merit value combines objectives into one scalar and applies the saved constraint penalty
    policy.
    See :class:`~designopt.point.results.OptimizationResult` for the ``evaluation_options``
    contract.
    Recorded scalar histories follow the method's evaluation policy at the full recorded designs.
    Background evaluations can call user callbacks again; they do not alter completed solver counts.
    Animation reveals successive evaluations and shows the selected-step reference on the last
    frame.
    """

    gradient_steps = _gradient_iterations(result)
    if not gradient_steps:
        raise ValueError("result has no gradient line-search trace.")
    try:
        step = gradient_steps[iteration]
    except IndexError as error:
        raise IndexError("iteration is outside the gradient history.") from error
    if step.line_search is None or not step.line_search.iterations:
        raise ValueError("selected iteration has no line-search trace.")
    line_search = step.line_search
    if (
        isinstance(objective_value_along_line_discretization, bool)
        or not isinstance(objective_value_along_line_discretization, (int, np.integer))
        or objective_value_along_line_discretization < 2
    ):
        raise ValueError("objective_value_along_line_discretization must be an integer >= 2.")
    styles = style_options or ProgressStyleOptions()
    trace = line_search.iterations
    step_sizes = np.asarray([item.step_size for item in trace], dtype=np.float64)
    objectives = np.asarray(
        [np.nan if item.objective is None else item.objective for item in trace],
        dtype=np.float64,
    )
    maximum_step = max(float(np.max(step_sizes)), float(line_search.step_size), 0.0)
    policy = (plot_options or PlotOptions()).resource_policy
    curve_count = (
        int(objective_value_along_line_discretization) if plot_objective_value_along_line else 0
    )
    _preflight_plot(
        _PlotWork(
            samples=max(len(trace), curve_count),
            evaluations=curve_count,
            panels=1,
            memory_bytes=(curve_count * (result.problem.bounds.dimension + 2) + len(trace) * 4) * 8
            + 640 * 480 * 4 * 2,
        ),
        policy,
        operation="line display",
    )
    figure, axis = plt.subplots()
    if plot_objective_value_along_line:
        current_design = np.asarray(step.starting_point, dtype=np.float64).reshape(-1)
        line_steps = np.linspace(0.0, maximum_step, objective_value_along_line_discretization)
        line_designs = current_design + line_steps[:, None] * step.search_direction
        line_objectives = _as_real_array(
            _plot_objective(result)(line_designs), name="objective"
        ).reshape(-1)
        if line_objectives.size != line_steps.size or np.any(~np.isfinite(line_objectives)):
            raise ValueError("objective must return one finite scalar per line sample.")
        axis.plot(
            line_steps,
            line_objectives,
            **_artist_options(
                {"color": "tab:blue", "linewidth": 2.0, "label": "Objective along line"},
                styles.line_search_curve,
            ),
        )
    no_motion_fallback = not line_search.converged and line_search.step_size == 0.0
    accepted = np.zeros(len(trace), dtype=bool)
    if no_motion_fallback:
        # Zero identifies the unchanged design. A near-zero rejected trial is different evidence.
        matches = np.flatnonzero(step_sizes == 0.0)
    else:
        matches = np.flatnonzero(
            np.isclose(step_sizes, line_search.step_size, rtol=1e-12, atol=1e-14)
        )
    if matches.size:
        accepted[matches[-1]] = True

    # Keep the saved mechanism visible. Backtracking tests sufficient decrease;
    # sectioning refines an interval. Neither category implies trial acceptance.
    phase_positions: dict[str, list[int]] = {}
    for index, item in enumerate(trace):
        if accepted[index]:
            continue
        saved_phase = item.search_type.casefold()
        if saved_phase.startswith("bracket"):
            phase = "Bracketing"
        elif saved_phase.startswith(("backtracking", "armijo")):
            phase = "Backtracking"
        elif saved_phase.startswith("section"):
            phase = "Sectioning"
        else:
            phase = item.search_type.replace("_", " ")
        phase_positions.setdefault(phase, []).append(index)

    phase_artists: list[tuple[np.ndarray, PathCollection]] = []
    for phase, positions in phase_positions.items():
        indices = np.asarray(positions, dtype=np.int64)
        defaults: dict[str, object] = {
            "marker": "o",
            "s": 36.0,
            "color": "tab:red",
            "edgecolor": "black",
        }
        overrides = styles.sectioning_point
        if phase == "Bracketing":
            defaults["color"] = "0.5"
            overrides = styles.bracketing_point
        elif phase == "Backtracking":
            defaults.update(marker="v", color="tab:orange")
            overrides = styles.backtracking_point
            if overrides is None:
                overrides = styles.sectioning_point
        artist = axis.scatter(
            step_sizes[indices],
            objectives[indices],
            label=phase,
            **_artist_options(defaults, overrides),
        )
        phase_artists.append((indices, artist))

    if no_motion_fallback:
        selection_label = "No-motion fallback"
        reference_label = "Selected no-motion step"
    elif not line_search.converged:
        selection_label = "Accepted (criterion unmet)"
        reference_label = selection_label
    else:
        selection_label = "Accepted"
        reference_label = "Accepted step"
    accepted_artist = axis.scatter(
        step_sizes[accepted] if np.any(accepted) else [line_search.step_size],
        objectives[accepted] if np.any(accepted) else [step.objective_value],
        label=selection_label,
        **_artist_options(
            {
                "marker": "o" if line_search.converged else "X",
                "s": 100.0,
                "color": "yellow" if line_search.converged else "0.6",
                "edgecolor": "black",
            },
            styles.accepted_point,
        ),
    )
    evaluation_lines = [
        axis.axvline(value, color="black", linestyle="--", linewidth=0.8) for value in step_sizes
    ]
    accepted_line = axis.axvline(
        line_search.step_size,
        color="tab:red" if line_search.converged else "0.5",
        linestyle="--",
        linewidth=2.0,
        label=reference_label,
    )
    axis.set_xlim(*_finite_limits(0.0, maximum_step))
    axis.set_xlabel("Step size")
    axis.set_ylabel("Objective")
    axis.set_title(f"Iteration {step.iteration} ({trace[-1].search_type})")
    axis.grid(True)
    axis.legend()
    figure.tight_layout()
    if not animate:
        return _finalize_plot(PlotResult(figure, (axis,)), plot_options, "line_search_progress.png")

    for trace_artist in (
        *(artist for _, artist in phase_artists),
        accepted_artist,
        *evaluation_lines,
    ):
        trace_artist.set_visible(False)
    accepted_line.set_visible(False)

    def update(frame: int) -> tuple[Artist, ...]:
        """Draw the recorded data for one animation frame.

        Parameters
        ----------
        frame : int
            Zero-based (first index is 0) animation frame index.

        Returns
        -------
        tuple[Artist, ...]
            Saved-phase scatters, selected-step reference, and evaluation markers.

        Notes
        -----
        Reveal line-search trials through the selected frame with their recorded categories.
        Show the selected-step reference, with its completion qualification, on the final frame.
        Reuse the figure artists and masks captured here instead of rerunning objective evaluations.
        """
        for indices, artist in phase_artists:
            artist.set_visible(True)
            visible_indices = indices[indices <= frame]
            artist.set_offsets(
                np.column_stack((step_sizes[visible_indices], objectives[visible_indices]))
            )
        accepted_artist.set_visible(True)
        visible = np.arange(len(trace)) <= frame
        accepted_artist.set_offsets(
            np.column_stack((step_sizes[accepted & visible], objectives[accepted & visible]))
            if np.any(accepted) or frame != len(trace) - 1
            else np.array([[line_search.step_size, step.objective_value]])
        )
        for index, line in enumerate(evaluation_lines):
            line.set_visible(index <= frame)
        accepted_line.set_visible(frame == len(trace) - 1)
        axis.set_title(f"Iteration {step.iteration} ({trace[frame].search_type})")
        return (
            *(artist for _, artist in phase_artists),
            accepted_artist,
            accepted_line,
            *evaluation_lines,
        )

    configuration = animation_options or AnimationOptions()
    configuration = replace(configuration, pause_between_frames=pause_between_frames)
    return plot_create_gif_video_slider(
        figure,
        len(trace),
        update,
        animation_options=configuration,
        slider_options=slider_options,
    )
