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
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.ticker import FuncFormatter, MaxNLocator
from mpl_toolkits.mplot3d.axes3d import Axes3D

from designoptpy.core.arrays import as_float_array
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    GOOD_COLOR,
    NEUTRAL_COLOR,
    PHASE_COLOR,
    darker_color,
    item_color,
)
from designoptpy.point.results import GradientIteration, OptimizationResult

from .animation import AnimationController, AnimationOptions, plot_create_gif_video_slider
from .base import (
    DEFAULT_MAX_LANDSCAPE_EVALUATIONS,
    DENSE_POINTS,
    LANDMARK_COUNT,
    ORDER_COLORMAP,
    LandscapeGrid,
    PlotOptions,
    PlotResult,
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
    _legend_above,
    _log_if_wide,
    _mark_end_of_run_entries,
    _mark_persistent,
    _number,
    _objective_grid,
    _order_norm,
    _plot_objective,
    _plot_objective_contour,
    _set_design_axis_limits,
    _set_grid,
    _set_marker_offsets,
    _target_axes,
    _unavailable_symbols,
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
    norms and accepted line-search step sizes against their recorded iteration numbers. The
    gradient of iteration ``k`` is the gradient at the start of that step, so the label says
    "at the step start". A
    panel uses a logarithmic axis when its positive values span more than two decades, so
    late, small values stay visible. Above 40 records the markers are dropped, and even and
    odd iterations become two lines (solid and dashed): a step size or norm that alternates
    from one iteration to the next, as in the zig-zag of steepest descent, then shows as two
    separate curves instead of a solid band. Each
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
    iterations = np.asarray([item.iteration for item in gradient_steps])
    norms = np.asarray([float(np.linalg.norm(item.gradient)) for item in gradient_steps])
    steps = np.asarray([item.step_size for item in gradient_steps], dtype=np.float64)
    dense = len(gradient_steps) > DENSE_POINTS
    style: dict[str, Any] = {
        "color": item_color(0),
        "linewidth": 1.5,
        "marker": "o",
        "markersize": 4.5,
    }
    with _figure_context(True):
        figure, axes_array = plt.subplots(1, 2, figsize=(9.4, 4.0))
        axes = tuple(np.asarray(axes_array).reshape(-1))
        for axis, values, title, quantity in (
            (axes[0], norms, "gradient norm at the step start", r"$\|\nabla f\|_2$"),
            (axes[1], steps, "accepted step size", r"$\alpha$"),
        ):
            if dense:
                # Two curves, so an alternation from step to step does not fill a band.
                even = iterations % 2 == 0
                axis.plot(
                    iterations[even],
                    values[even],
                    color=item_color(0),
                    linewidth=1.0,
                    label="even iteration",
                )
                axis.plot(
                    iterations[~even],
                    values[~even],
                    color=darker_color(item_color(1), 0.7),
                    linewidth=1.0,
                    linestyle=(0.0, (3.0, 1.5)),
                    label="odd iteration",
                )
            else:
                axis.plot(iterations, values, **style)
            if not _log_if_wide(axis, values):
                axis.set_ylim(bottom=0.0)
            axis.set_ylabel(quantity)
            axis.set_title(title, loc="left")
            _iteration_axis(axis)
        if dense:
            figure.legend(
                *axes[0].get_legend_handles_labels(),
                loc="outside upper center",
                ncols=2,
                frameon=False,
                title="even and odd iterations as separate lines: a value that alternates "
                "from step to step (zig-zag) shows as two curves",
                title_fontsize=plt.rcParams["legend.fontsize"],
            )
    _finish_owned_figure(figure)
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
    stored trial objective values against step sizes as markers whose color gives the trial
    order, from light (first) to dark (last), joined by a thin dotted line in trial order. A
    dashed line marks the selected design-update step: green, with a green circle at the
    accepted design, when the line-search criterion holds, and grey otherwise.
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
    trial_steps = np.asarray([item.step_size for item in step.line_search.iterations])
    trial_values = np.asarray(
        [
            np.nan if item.objective is None else item.objective
            for item in step.line_search.iterations
        ],
        dtype=np.float64,
    )
    with _figure_context(ax is None):
        figure, axis = _target_axes(ax)
        axis.plot(
            trial_steps,
            trial_values,
            color=PHASE_COLOR,
            linestyle=":",
            linewidth=1.0,
            label="trial order",
        )
        axis.scatter(
            trial_steps,
            trial_values,
            c=np.arange(trial_steps.size),
            cmap=ORDER_COLORMAP,
            norm=_order_norm(trial_steps.size),
            s=30.0,
            edgecolors=NEUTRAL_COLOR,
            linewidths=0.5,
            zorder=3.0,
            label="trial (color: order)",
        )
        # The record step is the design update; it is zero after a rejected search. Green
        # marks a step whose line-search criterion holds, as in the detailed view.
        converged = step.line_search.converged
        reference_color = GOOD_COLOR if converged else NEUTRAL_COLOR
        axis.axvline(
            step.step_size,
            linestyle="--",
            color=reference_color,
            linewidth=1.2,
            zorder=1.5,
            label=f"{'accepted' if converged else 'selected'} step, {_number(step.step_size)}",
        )
        if converged and np.isfinite(step.objective_value):
            axis.scatter(
                [step.step_size],
                [step.objective_value],
                s=70.0,
                color=GOOD_COLOR,
                edgecolors="white",
                linewidths=1.0,
                zorder=3.5,
                clip_on=False,
                in_layout=False,
                label="accepted design",
            )
        axis.set_xlabel(r"step size $\alpha$")
        axis.set_ylabel("objective")
        if ax is None:
            _legend_above(axis)
    if ax is None:
        _finish_owned_figure(figure)
    elif figure.get_layout_engine() is None:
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
    if start.size == 2:
        keyword_options = _artist_options(
            {"angles": "xy", "scale_units": "xy", "scale": 1.0}, options
        )
        return axis.quiver(
            start[0],
            start[1],
            delta[0],
            delta[1],
            **keyword_options,
        )
    assert isinstance(axis, Axes3D)
    keyword_options = _artist_options({"normalize": False, "arrow_length_ratio": 0.15}, options)
    return cast(
        Artist,
        axis.quiver(
            start[0],
            start[1],
            start[2],
            delta[0],
            delta[1],
            delta[2],
            **keyword_options,
        ),
    )


def _frame_arrow_scales(
    requested: float | None,
    step: np.ndarray,
    vectors: tuple[np.ndarray, np.ndarray],
    bound_spans: np.ndarray,
) -> tuple[float, float]:
    """Return the drawing multipliers of the gradient and search-direction arrows of one step.

    Parameters
    ----------
    requested : float | None
        Finite multiplier of the caller for both arrows, or None for automatic multipliers.
    step : np.ndarray
        Step displacement (end minus start), shape (n_variables,).
    vectors : tuple[np.ndarray, np.ndarray]
        Stored gradient and search direction, each shape (n_variables,).
    bound_spans : np.ndarray
        Upper minus lower bound of each variable; infinite spans are allowed.

    Returns
    -------
    tuple[float, float]
        Multipliers of the gradient and of the search direction. A given ``requested`` applies to
        both. Otherwise each multiplier draws its vector as long as the step; for a zero step, as
        long as one tenth of the smallest finite bound span (1 when no span is finite). A zero
        or nonfinite vector gets 1.

    Notes
    -----
    A fixed multiplier fails across a run: an early direction can be thousands of times longer
    than a late step, so the local view either loses the step or the arrow. The gradient and the
    search direction can also differ in length by orders of magnitude (conjugate gradient and
    quasi-Newton directions include curvature), so one shared multiplier hides the shorter
    arrow. The automatic multipliers therefore show directions only, each at the length of the
    step; the legend states the vector norms.
    """
    if requested is not None:
        return float(requested), float(requested)
    target = float(np.linalg.norm(step))
    if not np.isfinite(target) or target == 0.0:
        finite = bound_spans[np.isfinite(bound_spans) & (bound_spans > 0.0)]
        target = 0.1 * float(np.min(finite)) if finite.size else 1.0
    scales: list[float] = []
    for vector in vectors:
        length = float(np.linalg.norm(vector))
        scales.append(target / length if np.isfinite(length) and length > 0.0 else 1.0)
    return scales[0], scales[1]


@_close_new_figures_on_error
def plot_point_gradient_progress(
    result: OptimizationResult,
    *,
    optimization_method: str = "Conjugate gradient",
    design_variable_names: tuple[str, ...] | None = None,
    arrow_scale: float | None = None,
    show_contour: bool = True,
    contour_levels: int | Sequence[float] = 10,
    contour_resolution: int = 100,
    contour_use_design_space_limits: bool = True,
    max_landscape_evaluations: int | None = DEFAULT_MAX_LANDSCAPE_EVALUATIONS,
    landscape_batch_size: int | None = None,
    landscape_grid: LandscapeGrid | None = None,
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
    arrow_scale : float | None
        Finite multiplier for both stored gradient and search-direction vectors, so their
        lengths stay comparable. None (the default) shows directions only: each arrow is drawn
        as long as the step (one tenth of the smallest bound span for a zero step), and the
        legend states the norms of both vectors. Gradient and search direction can differ in
        length by orders of magnitude, so a shared multiplier can hide the shorter arrow.
    show_contour : bool
        Whether to draw the objective contour background.
    contour_levels : int | Sequence[float]
        Positive number of contour levels, or the level values in increasing order, as
        Matplotlib ``contour`` accepts them.
    contour_resolution : int
        Number of grid samples per plotted design dimension, at least two. The landscape costs
        ``contour_resolution**2`` callback rows. A ``landscape_grid`` replaces it.
    contour_use_design_space_limits : bool
        Evaluate contours over problem bounds instead of history limits. A ``landscape_grid``
        replaces it.
    max_landscape_evaluations : int | None
        Largest number of landscape grid points, nonnegative, checked before any objective
        call: ``contour_resolution**2``, or the points of ``landscape_grid``. Default
        1,000,000; None removes the cap.
    landscape_batch_size : int | None
        Largest number of grid rows per objective call, positive. Rows are evaluated in
        consecutive blocks; the values do not depend on the block size. None (the default)
        evaluates the grid in one call.
    landscape_grid : LandscapeGrid | None
        Prepared landscape of coordinates ``(0, 1)`` with values from
        :func:`objective_landscape`, drawn instead of evaluating the objective (two variables
        only). None (the default) evaluates the grid.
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
    The detail panel is a local view: its limits follow the current step and its arrows, with
    equal scaling of all coordinates (a cubic box for three variables), and grey marks the space
    outside the bounds where the objective field ends.
    The detail panel draws each stored gradient (purple arrow, named by its gradient symbol) and
    search direction (blue arrow, named ``d``)
    at the starting point of one step (open circle), with the dashed step to its end point (dark
    circle). The path panel reveals accepted points through the selected frame, from the start
    (open circle) to the final design (dark diamond). Above 40 accepted points the markers
    become small and the path line thin. A gradient measures local scalar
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
    Unavailable landscape values (``+inf``) are masked and hatched in grey, with the legend entry
    "objective unavailable"; NaN, ``-inf``, or a landscape without a finite value raises
    ``ValueError``. A landscape larger than ``max_landscape_evaluations`` raises
    ``ValueError`` before any objective call.
    The method name labels the figure; it does not start a solver.
    """

    landscape = _landscape_settings(
        contour_resolution, max_landscape_evaluations, landscape_batch_size, landscape_grid
    )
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
    if arrow_scale is not None and not np.isfinite(arrow_scale):
        raise ValueError("arrow_scale must be finite.")
    names = _variable_names(dimension, design_variable_names)
    styles = style_options or ProgressStyleOptions()
    path = result.point_history
    dense = path.shape[0] > DENSE_POINTS
    projection = "3d" if dimension == 3 else None
    vector_artists: list[Artist] = []
    empty = np.empty((0, dimension), dtype=np.float64)

    def marker_style(
        marker: str, size: float, face: object, edge: object, label: str
    ) -> dict[str, object]:
        """Return the default style of one marker series without a connecting line.

        Parameters
        ----------
        marker : str
            Matplotlib marker shape.
        size : float
            Marker size in points.
        face, edge : object
            Matplotlib colors for the marker fill and edge.
        label : str
            Legend label for the marker.

        Returns
        -------
        dict[str, object]
            Line-style keyword dictionary for a marker with no connecting line.
        """
        return {
            "marker": marker,
            "markersize": size,
            "markerfacecolor": face,
            "markeredgecolor": edge,
            "markeredgewidth": 1.4,
            "linestyle": "none",
            "label": label,
            "zorder": 4.0,
        }

    with _figure_context(True):
        figure = plt.figure(figsize=(10.4, 5.2))
        iteration_axis = figure.add_subplot(121, projection=projection)
        progress_axis = figure.add_subplot(122, projection=projection)
        axes = (iteration_axis, progress_axis)
        if show_contour and dimension == 2:
            _check_landscape_budget(landscape, 1)
            x_grid, y_grid, objective_grid, _ = _objective_grid(
                result,
                0,
                1,
                landscape=landscape,
                use_design_space_limits=contour_use_design_space_limits,
            )
            for axis in axes:
                _plot_objective_contour(
                    axis,
                    x_grid,
                    y_grid,
                    objective_grid,
                    levels=contour_levels,
                    options=styles.contour,
                )
        for axis in axes:
            axis.set_xlabel(names[0])
            axis.set_ylabel(names[1])
            limit_setters: list[Callable[[float, float], object]] = [axis.set_xlim, axis.set_ylim]
            if dimension == 3:
                assert isinstance(axis, Axes3D)
                axis.set_zlabel(names[2])
                limit_setters.append(axis.set_zlim)
                # A smaller box keeps the tick labels inside the figure. The local view has
                # equal spans on all three axes, so a cubic box keeps its directions true.
                axis.set_box_aspect((1.0, 1.0, 1.0) if axis is iteration_axis else None, zoom=0.8)
                # Few ticks keep the labels of the three axes apart; the local view has the
                # longest tick labels, so it takes three ticks per axis.
                for coordinate_axis in (axis.xaxis, axis.yaxis, axis.zaxis):
                    coordinate_axis.set_major_locator(
                        MaxNLocator(3 if axis is iteration_axis else 4)
                    )
                    coordinate_axis.labelpad = 10.0
            for coordinate, set_limits in enumerate(limit_setters):
                if use_design_space_as_axis_limits:
                    set_limits(*_design_limits(result, coordinate))
                else:
                    set_limits(
                        float(path[:, coordinate].min()) - 0.05,
                        float(path[:, coordinate].max()) + 0.05,
                    )
            if dimension == 2 and use_design_space_as_axis_limits and axis is progress_axis:
                # Equal scaling for comparable spans, as in the local view and other panels.
                _set_design_axis_limits(axis, result, 0, 1)
            _set_grid(axis, True)
        previous_point = _plot_spatial_line(
            iteration_axis,
            empty,
            _artist_options(
                marker_style("o", 8.0, "white", NEUTRAL_COLOR, "step start"),
                styles.intermediate_point,
            ),
        )
        current_point = _plot_spatial_line(
            iteration_axis,
            empty,
            _artist_options(
                marker_style("o", 7.0, NEUTRAL_COLOR, "white", "step end"),
                styles.optimum_candidate,
            ),
        )
        final_point = _plot_spatial_line(
            iteration_axis,
            empty,
            _artist_options(
                marker_style("D", 9.0, "none", NEUTRAL_COLOR, "final design"),
                styles.final_point,
            ),
        )
        step_line = _plot_spatial_line(
            iteration_axis,
            empty,
            _artist_options(
                {
                    "color": NEUTRAL_COLOR,
                    "linestyle": "--",
                    "linewidth": 1.0,
                    "label": "step",
                    # Below the arrows: a search direction along the step stays visible.
                    "zorder": 1.5,
                },
                styles.path,
            ),
        )
        accepted_path = _plot_spatial_line(
            progress_axis,
            empty,
            _artist_options(
                {
                    "color": item_color(0),
                    "alpha": 0.85 if dense else 1.0,
                    "linestyle": "-",
                    "linewidth": 1.0 if dense else 1.4,
                    "label": "accepted path",
                    "zorder": 3.0,
                },
                styles.path,
            ),
        )
        # A dense path marks about ten landmark designs instead of every accepted design.
        stride = int(np.ceil((path.shape[0] - 1) / LANDMARK_COUNT)) if dense else 1
        accepted_style = marker_style(
            "o",
            5.0,
            item_color(0),
            "white",
            f"accepted design, 1 of every {stride}" if stride > 1 else "accepted design",
        )
        accepted_style["markeredgewidth"] = 0.6
        accepted_points = _plot_spatial_line(
            progress_axis,
            empty,
            _artist_options(accepted_style, styles.intermediate_point),
        )
        initial_point = _plot_spatial_line(
            progress_axis,
            path[:1],
            _artist_options(
                marker_style("o", 8.0, "white", NEUTRAL_COLOR, "start"), styles.initial_point
            ),
        )
        progress_final = _plot_spatial_line(
            progress_axis,
            empty,
            _artist_options(
                marker_style("D", 9.0, "none", NEUTRAL_COLOR, "final design"),
                styles.final_point,
            ),
        )
        # The frame callback creates the arrow names later, outside the style context, so
        # they take this font of the figure.
        label_font = FontProperties(
            family=plt.rcParams["font.family"],
            size=plt.rcParams["axes.labelsize"],
            math_fontfamily=plt.rcParams["mathtext.fontset"],
        )
        gradient_options = _artist_options(
            {"color": item_color(3), "linewidth": 1.5, "label": "gradient (ascent)", "zorder": 3.0},
            styles.gradient_arrow,
        )
        search_options = _artist_options(
            {"color": item_color(0), "linewidth": 1.5, "label": "search direction", "zorder": 3.0},
            styles.search_direction_arrow,
        )
        # Proxy symbols list the arrows, which each frame creates again.
        arrow_symbols = [
            Line2D(
                [],
                [],
                linestyle="None",
                marker=r"$\rightarrow$",
                markersize=14.0,
                color=options.get("color"),
            )
            for options in (gradient_options, search_options)
        ]
        full_limits = [
            axis_limits() for axis_limits in (iteration_axis.get_xlim, iteration_axis.get_ylim)
        ]
        bounds_low = np.asarray(result.problem.bounds.lower, dtype=np.float64)
        bounds_high = np.asarray(result.problem.bounds.upper, dtype=np.float64)
        # The objective field covers only the bounds; grey behind it marks the space outside.
        shaded_outside = show_contour and dimension == 2
        if shaded_outside:
            iteration_axis.set_facecolor("#E4E4E4")
        local_window: Rectangle | None = None
        if dimension == 2:
            iteration_axis.set_aspect("equal", adjustable="box")
            # Few ticks: the local view can be narrow, with long tick labels.
            for coordinate_axis in (iteration_axis.xaxis, iteration_axis.yaxis):
                coordinate_axis.set_major_locator(MaxNLocator(4))
            # The whole-space panel outlines the window of the local view.
            local_window = Rectangle(
                (0.0, 0.0),
                0.0,
                0.0,
                fill=False,
                edgecolor=NEUTRAL_COLOR,
                linewidth=1.0,
                linestyle=(0.0, (2.0, 1.5)),
                # Above the final-design marker, with a white halo, so the box stays visible
                # when the local view is the last step.
                zorder=4.5,
                path_effects=[withStroke(linewidth=2.5, foreground="white")],
                label="local view (left panel), at least 3 % wide",
            )
            progress_axis.add_patch(local_window)
        if dimension == 3:
            full_limits.append(cast(Axes3D, iteration_axis).get_zlim())
        _legend_above(
            iteration_axis,
            # With directions drawn as long as the step, the search-direction arrow covers a
            # step along it, so the step line gets a legend entry only for a fixed arrow scale.
            [
                previous_point,
                *([step_line] if arrow_scale is not None else []),
                current_point,
                *arrow_symbols,
                final_point,
            ],
            [
                "step start",
                *(["step"] if arrow_scale is not None else []),
                "step end",
                str(gradient_options.get("label")),
                str(search_options.get("label")),
                "final design",
            ],
            title="local view of one step",
            heading=False,
            max_columns=2,
        )
        _legend_above(
            progress_axis,
            [
                accepted_path,
                initial_point,
                accepted_points,
                progress_final,
                *([] if local_window is None else [local_window]),
                *_unavailable_symbols((progress_axis,)),
            ],
            title="whole design space" if show_contour else None,
            heading=False,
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
                Point, step, and newly drawn gradient/search-direction artists.

            Notes
            -----
            The callback selects one retained transition and places derivative arrows at its
            saved starting point. It replaces the previous arrows and reveals the accepted path
            through this transition. The frame index selects evidence; the record's iteration
            number identifies completed work. This callback stays nested because it shares the
            figure artists and current arrow list.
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
            gradient_scale, direction_scale = _frame_arrow_scales(
                arrow_scale,
                current - previous,
                (step.gradient, step.search_direction),
                bounds_high[:dimension] - bounds_low[:dimension],
            )
            vector_artists.append(
                _spatial_quiver(
                    iteration_axis,
                    previous,
                    gradient_scale * np.asarray(step.gradient, dtype=np.float64),
                    gradient_options,
                )
            )
            vector_artists.append(
                _spatial_quiver(
                    iteration_axis,
                    previous,
                    direction_scale * np.asarray(step.search_direction, dtype=np.float64),
                    search_options,
                )
            )
            # Names at the arrow tips tell the two arrows apart without color.
            for vector, name, options, scale in (
                (step.gradient, r"$\nabla f$", gradient_options, gradient_scale),
                (step.search_direction, r"$d$", search_options, direction_scale),
            ):
                tip = previous + scale * np.asarray(vector, dtype=np.float64)
                color = options.get("color", NEUTRAL_COLOR)
                if dimension == 2:
                    # Past the head along the arrow (the panel has equal scaling, so the data
                    # direction is the drawn direction): the name covers neither its own shaft
                    # nor its head.
                    along = np.asarray(vector, dtype=np.float64)[:2]
                    along = along / max(float(np.linalg.norm(along)), np.finfo(float).tiny)
                    vector_artists.append(
                        iteration_axis.annotate(
                            name,
                            xy=(float(tip[0]), float(tip[1])),
                            xytext=(8.0 * float(along[0]), 8.0 * float(along[1])),
                            horizontalalignment=(
                                "left"
                                if along[0] > 0.3
                                else "right"
                                if along[0] < -0.3
                                else "center"
                            ),
                            verticalalignment=(
                                "bottom"
                                if along[1] > 0.3
                                else "top"
                                if along[1] < -0.3
                                else "center"
                            ),
                            textcoords="offset points",
                            color=color,
                            fontproperties=label_font,
                            path_effects=[withStroke(linewidth=2.5, foreground="white")],
                            annotation_clip=False,
                        )
                    )
                else:
                    # Past the tip along the arrow, so the name covers neither the head nor a
                    # marker at the step end; a white halo keeps it readable over the path.
                    beyond_tip = tip + 0.3 * (tip - previous)
                    vector_artists.append(
                        cast(Axes3D, iteration_axis).text(
                            float(beyond_tip[0]),
                            float(beyond_tip[1]),
                            float(beyond_tip[2]),
                            name,
                            color=color,
                            fontproperties=label_font,
                            path_effects=[withStroke(linewidth=2.5, foreground="white")],
                            zorder=6.0,
                        )
                    )
            # The detail panel zooms to this step, so short late steps and their arrows stay
            # visible; the right panel keeps the whole design space.
            corners = np.vstack(
                (
                    previous,
                    current,
                    previous + gradient_scale * np.asarray(step.gradient, dtype=np.float64),
                    previous
                    + direction_scale * np.asarray(step.search_direction, dtype=np.float64),
                )
            )
            low, high = corners.min(axis=0), corners.max(axis=0)
            spans = np.array([np.ptp(limits) for limits in full_limits])
            # A margin of 20 % of the step box on each side leaves room for the arrow names.
            half = np.maximum(0.7 * (high - low), 1e-6 * spans)
            center = 0.5 * (low + high)
            limit_setters: list[Callable[[float, float], object]] = [
                iteration_axis.set_xlim,
                iteration_axis.set_ylim,
            ]
            if dimension == 3:
                limit_setters.append(cast(Axes3D, iteration_axis).set_zlim)
            # Equal scaling keeps the angles between the step, the gradient, and the level sets
            # true, also in three dimensions (with a cubic box).
            half[:] = float(np.max(half))
            for coordinate, set_limits in enumerate(limit_setters):
                set_limits(
                    center[coordinate] - half[coordinate], center[coordinate] + half[coordinate]
                )
            beyond = bool(
                np.any(center - half < bounds_low[:dimension])
                or np.any(center + half > bounds_high[:dimension])
            )
            detail_legend = iteration_axis.get_legend()
            if detail_legend is not None:
                detail_legend.set_title(
                    f"local view of iteration {step.iteration}:\n"
                    rf"$\|\nabla f\|_2$ = {_number(float(np.linalg.norm(step.gradient)))}, "
                    rf"$\|d\|_2$ = {_number(float(np.linalg.norm(step.search_direction)))}, "
                    f"step length {_number(float(np.linalg.norm(current - previous)))}\n"
                    + (
                        "arrows: directions only, drawn as long as the step"
                        if arrow_scale is None
                        else rf"arrows drawn at {_number(arrow_scale)} $\times$ their vectors"
                    )
                    + ("\ngrey: outside the bounds" if beyond and shaded_outside else "")
                )
            revealed = path[: frame + 2]
            _set_spatial_line(accepted_path, revealed)
            # Landmarks: every stride-th accepted design (row numbers counted from the start).
            landmark_rows = np.arange(stride, revealed.shape[0], stride)
            _set_spatial_line(accepted_points, revealed[landmark_rows])
            if local_window is not None:
                # A window below 3 % of the whole-space span is drawn at that size around its
                # center, so the box stays visible; the legend says so.
                shown_half = np.maximum(half[:2], 0.015 * np.asarray(spans[:2]))
                local_window.set_bounds(
                    float(center[0] - shown_half[0]),
                    float(center[1] - shown_half[1]),
                    float(2.0 * shown_half[0]),
                    float(2.0 * shown_half[1]),
                )
            _set_spatial_line(
                progress_final,
                revealed[-1:] if frame == len(gradient_steps) - 1 else empty,
            )
            figure.suptitle(f"{optimization_method}, iteration {step.iteration}")
            return (
                previous_point,
                current_point,
                final_point,
                step_line,
                accepted_path,
                accepted_points,
                initial_point,
                progress_final,
                *vector_artists,
            )

        if animate:
            _mark_end_of_run_entries(figure)

        controller = (
            plot_create_gif_video_slider(
                figure, len(gradient_steps), update, animation_options=animation_options
            )
            if animate
            else None
        )
        if controller is None:
            update(len(gradient_steps) - 1)

    _finish_owned_figure(figure)
    if controller is not None:
        return controller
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
    alter completed solver counts. Animation reveals successive evaluations; the selected-step
    reference is drawn on every frame, and its legend entry says "(end result)".

    Each saved phase has its own item color and marker: bracketing trials are cyan circles,
    sectioning trials yellow squares, backtracking trials purple downward triangles, and other
    phases grey diamonds. A selected step whose criterion holds is a large green circle with a
    green dashed reference line. A step selected with its criterion unmet is a large open green
    circle with a grey reference line. A no-motion fallback is a red cross with a grey
    reference line, because the search rejected its trials. Faint dotted vertical lines mark
    every trial step. A ``None`` axes creates a figure in the package style; a supplied axes
    keeps the font of its caller.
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
            phase = "bracketing"
        elif saved_phase.startswith(("backtracking", "armijo")):
            phase = "backtracking"
        elif saved_phase.startswith("section"):
            phase = "sectioning"
        else:
            phase = item.search_type.replace("_", " ")
        phase_positions.setdefault(phase, []).append(index)

    if no_motion_fallback:
        selection_label = "no-motion fallback (search rejected)"
        reference_label = f"selected no-motion step, {_number(selected_step)}"
        selection_style: dict[str, object] = {
            "marker": "X",
            "s": 90.0,
            "color": BAD_COLOR,
            "edgecolor": darker_color(BAD_COLOR, 0.6),
            "linewidths": 0.8,
        }
        reference_color: object = NEUTRAL_COLOR
    elif not line_search.converged:
        selection_label = "accepted (criterion unmet)"
        reference_label = f"selected step, {_number(selected_step)}"
        selection_style = {
            "marker": "o",
            "s": 90.0,
            "facecolor": "white",
            "edgecolor": GOOD_COLOR,
            "linewidths": 2.0,
        }
        reference_color = NEUTRAL_COLOR
    else:
        selection_label = "accepted"
        reference_label = f"accepted step, {_number(selected_step)}"
        selection_style = {
            "marker": "o",
            "s": 90.0,
            "color": GOOD_COLOR,
            "edgecolor": "white",
            "linewidths": 1.0,
        }
        reference_color = GOOD_COLOR

    with _figure_context(ax is None):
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
                    {
                        "color": item_color(0),
                        "linewidth": 1.6,
                        "zorder": 2.0,
                        "label": "objective along the search direction",
                    },
                    styles.line_search_curve,
                ),
            )
        phase_artists: list[tuple[np.ndarray, PathCollection]] = []
        for phase, positions in phase_positions.items():
            indices = np.asarray(positions, dtype=np.int64)
            defaults: dict[str, object] = {
                "marker": "D",
                "s": 30.0,
                "color": PHASE_COLOR,
                "edgecolor": NEUTRAL_COLOR,
                "linewidths": 0.6,
                "zorder": 3.0,
            }
            overrides = styles.sectioning_point
            if phase == "bracketing":
                defaults.update(
                    marker="o", s=36.0, color=item_color(1), edgecolor=darker_color(item_color(1))
                )
                overrides = styles.bracketing_point
            elif phase == "sectioning":
                defaults.update(
                    marker="s", s=32.0, color=item_color(2), edgecolor=darker_color(item_color(2))
                )
            elif phase == "backtracking":
                defaults.update(marker="v", s=40.0, color=item_color(3), edgecolor="white")
                overrides = styles.backtracking_point
                if overrides is None:
                    overrides = styles.sectioning_point
            artist = axis.scatter(
                step_sizes[indices],
                objectives[indices],
                label=f"{phase} trial",
                clip_on=False,
                in_layout=False,
                **_artist_options(defaults, overrides),
            )
            phase_artists.append((indices, artist))

        accepted_artist = axis.scatter(
            step_sizes[accepted] if np.any(accepted) else [selected_step],
            objectives[accepted] if np.any(accepted) else [step.objective_value],
            label=selection_label,
            **_artist_options({**selection_style, "zorder": 3.5}, styles.accepted_point),
        )
        # One dotted guide per trial step size; the first one names them in the legend.
        evaluation_lines = [
            axis.axvline(
                value,
                color=PHASE_COLOR,
                linestyle=":",
                linewidth=0.7,
                zorder=1.0,
                label="trial step size" if index == 0 else None,
            )
            for index, value in enumerate(step_sizes)
        ]
        # An animation rings the newest trial, which the legend title names.
        current_ring = None
        if animate:
            current_ring = axis.scatter(
                [],
                [],
                s=150.0,
                facecolors="none",
                edgecolors=NEUTRAL_COLOR,
                linewidths=1.4,
                zorder=4.0,
                clip_on=False,
                in_layout=False,
                label="current trial",
            )
            current_ring.set_visible(False)
        accepted_line = axis.axvline(
            selected_step,
            color=reference_color,
            linestyle="--",
            linewidth=1.4,
            zorder=1.5,
            label=reference_label,
        )
        # The reference is drawn in every frame; its legend entry says "(end result)".
        _mark_persistent(accepted_line)
        axis.set_xlim(*_finite_limits(0.0, maximum_step))
        # Tick labels in the number form of the figure (powers of ten below 0.001).
        axis.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _: _number(value, trailing_zeros=False))
        )
        axis.set_xlabel(r"step size $\alpha$")
        axis.set_ylabel("objective")
        _set_grid(axis, True)
        title = f"iteration {step.iteration}: {len(trace)} trials"
        _legend_above(axis, title=title, max_columns=2)
    if ax is None:
        _finish_owned_figure(figure)
    elif figure.get_layout_engine() is None:
        figure.tight_layout()
    if not animate:
        return _finalize_plot(PlotResult(figure, (axis,)), plot_options, "line_search_progress.png")

    for trace_artist in (
        *(artist for _, artist in phase_artists),
        accepted_artist,
        *evaluation_lines,
    ):
        trace_artist.set_visible(False)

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
        categories. The selected-step reference stays drawn on every frame, as a result of the
        whole search. It reuses the figure artists and masks captured here instead of rerunning
        objective evaluations. The legend title names the phase of the newest trial.
        """
        for indices, artist in phase_artists:
            artist.set_visible(True)
            visible_indices = indices[indices <= frame]
            _set_marker_offsets(
                artist, np.column_stack((step_sizes[visible_indices], objectives[visible_indices]))
            )
        accepted_artist.set_visible(True)
        visible = np.arange(len(trace)) <= frame
        _set_marker_offsets(
            accepted_artist,
            np.column_stack((step_sizes[accepted & visible], objectives[accepted & visible]))
            if np.any(accepted) or frame != len(trace) - 1
            else np.array([[selected_step, step.objective_value]]),
        )
        for index, line in enumerate(evaluation_lines):
            line.set_visible(index <= frame)
        if current_ring is not None:
            newest = np.array([[step_sizes[frame], objectives[frame]]])
            _set_marker_offsets(
                current_ring, newest if np.all(np.isfinite(newest)) else np.empty((0, 2))
            )
        # The legend sync rebuilds the legend each frame, so the current one is looked up.
        current_legend = axis.get_legend()
        if current_legend is not None:
            current_legend.set_title(
                f"iteration {step.iteration}, trial {frame + 1} of {len(trace)}: "
                f"{trace[frame].search_type.replace('_', ' ')}"
            )
        return (
            *(artist for _, artist in phase_artists),
            accepted_artist,
            accepted_line,
            *evaluation_lines,
            *([] if current_ring is None else [current_ring]),
        )

    base_configuration = animation_options or AnimationOptions()
    # The slider of this view steps through trials; a caller label stays.
    slider = base_configuration.slider
    if slider.label == "frame":
        slider = replace(slider, label="trial")
    configuration = replace(
        base_configuration, pause_between_frames=pause_between_frames, slider=slider
    )
    with _figure_context(ax is None):
        _mark_end_of_run_entries(figure)
        return plot_create_gif_video_slider(
            figure, len(trace), update, animation_options=configuration
        )
