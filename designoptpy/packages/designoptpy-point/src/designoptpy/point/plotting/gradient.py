# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw local optimization steps and recorded line-search evaluations.

Gradient views show derivative norms, derivative vectors, search directions, and accepted
trajectories. Line-search views show the trial steps of one saved search.
The detailed view distinguishes saved trial phases, selected steps, and failed no-motion fallbacks.
Animations update saved evidence. Optional background curves evaluate the stored objective or merit
callback.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.axes3d import Axes3D

from designoptpy.core.arrays import as_float_array
from designoptpy.point.results import GradientIteration, OptimizationResult

from .animation import AnimationController, AnimationOptions, plot_create_gif_video_slider
from .base import (
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    _artist_options,
    _close_new_figures_on_error,
    _design_limits,
    _finalize_plot,
    _finite_limits,
    _objective_grid,
    _plot_contour,
    _plot_objective,
    _set_grid,
    _target_axes,
    _variable_names,
)


def _gradient_iterations(result: OptimizationResult) -> tuple[GradientIteration, ...]:
    """Return retained gradient iteration records in history order.

    The function filters the retained history by ``GradientIteration`` type and preserves record
    order.

    Parameters
    ----------
    result : OptimizationResult
        Result with retained history, which can contain other iteration-record types.

    Returns
    -------
    tuple[GradientIteration, ...]
        Matching retained gradient records in history order. Empty history returns an empty tuple.
    """
    return tuple(item for item in result.history if isinstance(item, GradientIteration))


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
    The function filters retained records to gradient iterations. It plots Euclidean gradient
    norms and accepted line-search step sizes against their recorded iteration numbers. Each
    gradient belongs to its record starting_point, before the accepted design update. A raw gradient
    can remain nonzero at a bound-constrained optimum because the box blocks descent. Projected
    stationarity tests only feasible descent directions. The norm curve is diagnostic evidence, not
    an optimality certificate.
    """

    gradient_steps = _gradient_iterations(result)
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
def plot_line_search(
    result: OptimizationResult, iteration: int = -1, *, ax: Axes | None = None
) -> PlotResult:
    """Plot all objective samples made by one recorded line search.

    Parameters
    ----------
    result : OptimizationResult
        Local result containing ``GradientIteration`` records with line-search traces.
    iteration : int
        Index into the retained gradient iterations; negative indices follow
        Python indexing: -1 selects the last record, -2 selects the second-last, and so on.
    ax : Axes | None
        Axes that receive the plot. ``None`` creates a new figure with one axes.

    Returns
    -------
    PlotResult
        Figure with sampled objective values and the selected design-update step reference line.

    Notes
    -----
    The function selects one retained gradient iteration with ordinary Python indexing. It draws
    stored trial objective values against step sizes, in trial order, and marks the selected
    design-update step.
    The dashed reference does not certify that the line-search criterion was satisfied. A failed
    search can select a zero step as a no-motion fallback. Missing objective evidence becomes
    ``NaN`` and is not drawn as a numeric sample. Use :func:`plot_point_line_search_progress` for
    phase and completion distinctions.
    """

    gradient_steps = _gradient_iterations(result)
    if not gradient_steps:
        raise ValueError("result has no gradient line-search trace.")
    step = gradient_steps[iteration]
    if step.line_search is None:
        raise ValueError("selected iteration has no line-search trace.")
    figure, axis = _target_axes(ax)
    axis.plot(
        [item.step_size for item in step.line_search.iterations],
        [
            np.nan if item.objective is None else item.objective
            for item in step.line_search.iterations
        ],
        marker="o",
    )
    # The record step is the design update; it is zero after a rejected search.
    axis.axvline(step.step_size, linestyle="--", color="tab:red")
    axis.set_xlabel("Step size")
    axis.set_ylabel("Objective")
    axis.grid(True)
    figure.tight_layout()
    return PlotResult(figure=figure, axes=(axis,))


def _plot_spatial_line(axis: Axes, points: np.ndarray, options: Mapping[str, object]) -> Line2D:
    """Create a two- or three-dimensional line for spatial optimization data.

    The function uses two coordinate columns for ordinary axes or three columns for spatial axes.

    Parameters
    ----------
    axis : Axes
        Target axes. Three-coordinate data require Axes3D.
    points : np.ndarray
        Real path coordinates, shape (n_points, 2) or (n_points, 3).
    options : Mapping[str, object]
        Matplotlib line keyword properties.

    Returns
    -------
    Line2D
        Created line, including a three-dimensional line when points have three columns.
    """
    if points.shape[1] == 2:
        return axis.plot(points[:, 0], points[:, 1], **cast(dict[str, Any], dict(options)))[0]
    assert isinstance(axis, Axes3D)
    return cast(
        Line2D,
        axis.plot(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            **cast(dict[str, Any], dict(options)),
        )[0],
    )


def _set_spatial_line(line: Line2D, points: np.ndarray) -> None:
    """Update a two- or three-dimensional line with sample coordinates.

    The function replaces x and y data. If points have three columns, it also replaces the z
    data.

    Parameters
    ----------
    line : Line2D
        Existing line with a matching two- or three-dimensional interface.
    points : np.ndarray
        Replacement real coordinates, shape (n_points, 2) or (n_points, 3).

    Returns
    -------
    None
        The function updates the line in place. Three-coordinate data also replace its z
        values.
    """
    line.set_data(points[:, 0], points[:, 1])
    if points.shape[1] == 3:
        cast(Any, line).set_3d_properties(points[:, 2])


def _spatial_quiver(
    axis: Axes,
    start: np.ndarray,
    delta: np.ndarray,
    options: Mapping[str, object],
) -> Artist:
    """Draw one two- or three-dimensional vector at a sample point.

    The function uses coordinate-unit scaling in two dimensions and unnormalized vectors in
    three dimensions.
    The vector components therefore retain the requested plotted lengths.

    A quiver plot draws vector arrows at sample coordinates.
    Keeping coordinate-unit scaling makes arrow lengths represent the supplied components.

    Parameters
    ----------
    axis : Axes
        Target axes. Three-coordinate vectors require Axes3D.
    start : np.ndarray
        Real arrow-origin vector with shape (2,) or (3,).
    delta : np.ndarray
        Real arrow-displacement vector with the same shape as start.
    options : Mapping[str, object]
        Matplotlib quiver properties compatible with the selected dimensional interface.

    Returns
    -------
    Artist
        Arrow artist whose origin and displacement use the supplied coordinate units.
    """
    keyword_options = cast(dict[str, Any], dict(options))
    if start.size == 2:
        return axis.quiver(
            start[0],
            start[1],
            delta[0],
            delta[1],
            angles="xy",
            scale_units="xy",
            scale=1.0,
            **keyword_options,
        )
    assert isinstance(axis, Axes3D)
    return cast(
        Artist,
        axis.quiver(
            start[0],
            start[1],
            start[2],
            delta[0],
            delta[1],
            delta[2],
            normalize=False,
            **keyword_options,
        ),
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
        Positive number of contour levels, or the level values in increasing order, as
        Matplotlib ``contour`` accepts them.
    contour_resolution : int
        Number of grid samples per plotted design dimension, at least two.
    contour_use_design_space_limits : bool
        Evaluate contours over problem bounds instead of history limits.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
        Observed limits pad the recorded path by 0.05 design units on each side.
    style_options : ProgressStyleOptions | None
        Overrides for contours, paths, points, gradient arrows, and search arrows.
    animate : bool
        Whether to return an animated rather than static rendering.
    animation_options : AnimationOptions | None
        Frame rate, slider, export, and pause controls when animated.
    plot_options : PlotOptions | None
        Static grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult | AnimationController
        Static iteration/detail and accepted-path axes, or a controller stepping
        through gradient and search-direction vectors.

    Notes
    -----
    The detail panel draws each stored gradient and search direction at the starting point. The path
    panel reveals accepted points through the selected frame. A gradient measures local scalar
    increase; the method builds a direction to seek decrease. Curvature, conjugacy, and bound
    projection can make that direction differ from the negative gradient. Display scaling changes
    arrow lengths, not their stored values or the method step. A nonzero raw gradient can remain at
    a bound-constrained optimum when the box blocks descent. Feasible or projected stationarity,
    rather than raw-gradient length alone, tests those allowed directions. Optional contours apply
    only to two-variable problems. Backgrounds prefer the saved ``result.merit_function`` and
    otherwise evaluate the problem objective. A merit value combines objectives into one scalar and
    applies the saved constraint penalty policy. See
    :class:`~designoptpy.point.results.OptimizationResult` for the ``evaluation_options`` contract.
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
    figure = plt.figure(figsize=(11.0, 5.0))
    iteration_axis = figure.add_subplot(121, projection="3d" if dimension == 3 else None)
    progress_axis = figure.add_subplot(122, projection="3d" if dimension == 3 else None)
    axes = (iteration_axis, progress_axis)
    if show_contour and dimension == 2:
        x_grid, y_grid, objective_grid, _ = _objective_grid(
            result,
            0,
            1,
            resolution=contour_resolution,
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
    path = result.point_history
    for axis in axes:
        axis.set_xlabel(names[0])
        axis.set_ylabel(names[1])
        limit_setters: list[Callable[[float, float], object]] = [axis.set_xlim, axis.set_ylim]
        if dimension == 3:
            assert isinstance(axis, Axes3D)
            axis.set_zlabel(names[2])
            limit_setters.append(axis.set_zlim)
        for coordinate, set_limits in enumerate(limit_setters):
            if use_design_space_as_axis_limits:
                set_limits(*_design_limits(result, coordinate))
            else:
                set_limits(
                    float(path[:, coordinate].min()) - 0.05,
                    float(path[:, coordinate].max()) + 0.05,
                )
        _set_grid(axis, True)

    def marker_style(face: str, edge: str, label: str) -> dict[str, object]:
        """Return the default style of one ten-point circular marker without a line.

        Parameters
        ----------
        face, edge : str
            Matplotlib colors for the marker fill and edge.
        label : str
            Legend label for the marker.

        Returns
        -------
        dict[str, object]
            Line-style keyword dictionary for a circular marker with no connecting line.
        """
        return {
            "marker": "o",
            "markersize": 10.0,
            "markerfacecolor": face,
            "markeredgecolor": edge,
            "linestyle": "none",
            "label": label,
        }

    empty = np.empty((0, dimension), dtype=np.float64)
    previous_point = _plot_spatial_line(
        iteration_axis,
        empty,
        _artist_options(marker_style("0.5", "0.5", "Previous point"), styles.intermediate_point),
    )
    current_point = _plot_spatial_line(
        iteration_axis,
        empty,
        _artist_options(marker_style("black", "black", "Current point"), styles.optimum_candidate),
    )
    final_point = _plot_spatial_line(
        iteration_axis,
        empty,
        _artist_options(marker_style("yellow", "black", "Final point"), styles.final_point),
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
            marker_style("black", "black", "Accepted points"), styles.intermediate_point
        ),
    )
    initial_point = _plot_spatial_line(
        progress_axis,
        path[:1],
        _artist_options(
            marker_style("tab:green", "tab:green", "Initial point"), styles.initial_point
        ),
    )
    iteration_axis.legend()
    progress_axis.legend()
    gradient_options = _artist_options(
        {"color": "tab:red", "linewidth": 1.5, "label": "Gradient"}, styles.gradient_arrow
    )
    search_options = _artist_options(
        {"color": "navy", "linewidth": 1.5, "label": "Search direction"},
        styles.search_direction_arrow,
    )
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
        The callback selects one retained transition and places derivative arrows at its saved
        starting point. It replaces the previous arrows and reveals the accepted path through this
        transition. The frame index selects evidence; the record's iteration number identifies
        completed work. This callback stays nested because it shares the figure artists and
        current arrow list.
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
        vector_artists.append(
            _spatial_quiver(
                iteration_axis,
                previous,
                arrow_scale * np.asarray(step.gradient, dtype=np.float64),
                gradient_options,
            )
        )
        vector_artists.append(
            _spatial_quiver(
                iteration_axis,
                previous,
                arrow_scale * np.asarray(step.search_direction, dtype=np.float64),
                search_options,
            )
        )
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
            figure, len(gradient_steps), update, animation_options=animation_options
        )
    update(len(gradient_steps) - 1)
    figure.tight_layout()
    return _finalize_plot(PlotResult(figure, axes), plot_options, "gradient_progress.png")


@_close_new_figures_on_error
def plot_point_line_search_progress(
    result: OptimizationResult,
    iteration: int = -1,
    *,
    ax: Axes | None = None,
    plot_objective_value_along_line: bool = True,
    objective_value_along_line_discretization: int = 100,
    pause_between_frames: bool = True,
    style_options: ProgressStyleOptions | None = None,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot or animate one complete line-search evaluation trace.

    Parameters
    ----------
    result : OptimizationResult
        Local result whose ``GradientIteration`` history contains line-search evaluations.
    iteration : int
        Index into retained gradient iterations. Negative indices count from the end.
    ax : Axes | None
        Axes that receive the plot. ``None`` creates a new figure with one axes.
        An animation adds its slider to the figure that owns ``ax``.
    plot_objective_value_along_line : bool
        Draw a discretized objective curve along the selected search direction.
    objective_value_along_line_discretization : int
        Number of curve samples; must be at least two.
    pause_between_frames : bool
        Pause ``1 / frames_per_second`` seconds after each interactive step, that is a slider
        change or an explicit ``set_frame`` call. Timer playback and exports do not pause. This
        value replaces the ``pause_between_frames`` field of ``animation_options``.
    style_options : ProgressStyleOptions | None
        Overrides for objective curve, evaluation categories, and accepted point.
    animate : bool
        Whether to return an animated rather than static rendering.
    animation_options : AnimationOptions | None
        Frame rate, slider, and export controls when animated.
    plot_options : PlotOptions | None
        Static grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult | AnimationController
        Static trace for the selected line search, or a controller revealing one
        evaluation and its saved phase per frame.

    Notes
    -----
    The function selects a retained gradient iteration with ordinary Python indexing, including
    negative indices. It draws saved bracketing, sectioning, and backtracking phases separately.
    Armijo records use the backtracking category because they test sufficient decrease. Other
    saved phase names remain distinct instead of being classified as sectioning. The function
    highlights the selected design-update step separately from its trial phase. A rejected search,
    failed backtracking or a golden-section step without decrease, returns step zero, displayed as a
    no-motion fallback. Its criterion was not satisfied; the rejected trial evidence remains
    visible. Missing objective values become ``NaN`` so they are not drawn as numeric samples. The
    optional background evaluates the saved scalar policy along the recorded search direction.
    Backgrounds prefer the saved ``result.merit_function`` and otherwise evaluate the problem
    objective. A merit value combines objectives into one scalar and applies the saved constraint
    penalty policy. See :class:`~designoptpy.point.results.OptimizationResult` for the
    ``evaluation_options`` contract. Recorded scalar histories follow the method's evaluation policy
    at the full recorded designs. Background evaluations can call user callbacks again; they do not
    alter completed solver counts. Animation reveals successive evaluations and shows the
    selected-step reference on the last frame.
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
    figure, axis = _target_axes(ax)
    if plot_objective_value_along_line:
        current_design = np.asarray(step.starting_point, dtype=np.float64).reshape(-1)
        line_steps = np.linspace(0.0, maximum_step, objective_value_along_line_discretization)
        line_designs = current_design + line_steps[:, None] * step.search_direction
        line_objectives = as_float_array(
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
    # A rejected search leaves the design unchanged. The four line-search methods then record
    # step zero, also when a custom search returned a positive rejected step.
    no_motion_fallback = not line_search.converged and (
        line_search.step_size == 0.0 or step.step_size == 0.0
    )
    selected_step = 0.0 if no_motion_fallback else float(line_search.step_size)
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
        step_sizes[accepted] if np.any(accepted) else [selected_step],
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
        selected_step,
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
        The callback reveals line-search trials through the selected frame with their recorded
        categories. It shows the selected-step reference, with its completion qualification, on
        the final frame. It reuses the figure artists and masks captured here instead of rerunning
        objective evaluations.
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
            else np.array([[selected_step, step.objective_value]])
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

    configuration = replace(
        animation_options or AnimationOptions(), pause_between_frames=pause_between_frames
    )
    return plot_create_gif_video_slider(figure, len(trace), update, animation_options=configuration)
