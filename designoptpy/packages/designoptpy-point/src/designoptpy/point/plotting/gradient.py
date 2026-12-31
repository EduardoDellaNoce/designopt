# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Plot gradient steps and recorded line searches.

Gradient views show gradient norms, gradient vectors, search directions, and the design path.
Line-search views show the trial steps of one recorded search. The plots use recorded evidence.
Optional backgrounds evaluate the plotted scalar again; :mod:`designoptpy.point.plotting.base`
describes these landscapes.

A gradient points in the direction of the steepest local increase. A descent method builds a
search direction that seeks decrease. Curvature, conjugacy, and bound projection can make this
direction differ from the negative gradient. A raw gradient can stay nonzero at a
bound-constrained optimum, because the box blocks descent. Projected stationarity tests only the
directions that stay inside the box. A gradient norm is therefore diagnostic evidence, not an
optimality certificate.

A line search tries step sizes along the search direction. Bracketing finds an interval that
holds an acceptable step, sectioning refines that interval, and backtracking shrinks the step
until it gives sufficient decrease (the Armijo condition). No phase means that a trial
was accepted. A search that meets its criterion accepts its selected step. A rejected search,
for example failed backtracking or a golden-section step without decrease, keeps the design
unchanged: a no-motion fallback with step zero.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backend_bases import RendererBase
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.backends.backend_mixed import MixedModeRenderer
from matplotlib.collections import PathCollection
from matplotlib.font_manager import FontProperties
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path
from matplotlib.patheffects import withStroke
from matplotlib.text import Annotation
from matplotlib.ticker import FixedLocator, FuncFormatter
from matplotlib.transforms import Transform
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.axes3d import Axes3D

from designoptpy.core.arrays import as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.plotting.figures import (
    ExactDecimalFormatter,
    ItemCount,
    set_omission_note,
    tick_locator,
)
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    GOLDEN_RATIO,
    GOOD_COLOR,
    ISO_RATIO,
    NEUTRAL_COLOR,
    PHASE_COLOR,
    darker_color,
    figure_size,
    item_color,
    text_size,
)
from designoptpy.point.line_search import ApproximateWolfeOptions, _wolfe_limit
from designoptpy.point.results import GradientIteration, LineSearchResult, OptimizationResult

from .animation import AnimationController, AnimationOptions, plot_create_gif_video_slider
from .base import (
    DEFAULT_MAX_LANDSCAPE_EVALUATIONS,
    DENSE_POINTS,
    LANDMARK_COUNT,
    ORDER_COLORMAP,
    LandscapeGrid,
    LegendHandle,
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    _artist_options,
    _background_note,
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
    _OverlaidHandles,
    _plot_objective,
    _plot_objective_contour,
    _set_design_axis_limits,
    _set_grid,
    _set_marker_offsets,
    _target_axes,
    _tick_number,
    _unavailable_symbols,
    _variable_names,
)

WIDE_STEP_RATIO = 50.0
"""Ratio of the largest to the smallest positive trial step above which the step axis of a line
search is symmetric logarithmic: about six halvings or doublings of the step."""

WINDOW_MIN_DRAWN = 0.02
"""Smallest width of a drawn local-view window, as a fraction of the larger whole-space span.
A narrower window would hide under the markers at its center."""


def _gradient_iterations(result: OptimizationResult) -> tuple[GradientIteration, ...]:
    """Return the ``GradientIteration`` records of the retained history, in history order."""
    return tuple(item for item in result.history if isinstance(item, GradientIteration))


@_close_new_figures_on_error
def plot_wolfe_conditions(
    search: LineSearchResult, *, plot_options: PlotOptions | None = None
) -> PlotResult:
    """Compare measured objective changes and slopes with the Wolfe acceptance limits.

    Each panel marks trials that pass its test. Rings mark the accepted trial.
    An approximate search shows the relaxed tests unless ordinary Wolfe or
    sufficient decrease at a bound decided the step. No callback runs again.

    Parameters
    ----------
    search : LineSearchResult
        A built-in Wolfe search with its start and at least one retained trial.
    plot_options : PlotOptions | None
        Styling and file export. None returns the figure without saving it.

    Returns
    -------
    PlotResult
        Objective change and directional derivative against the step size.

    Raises
    ------
    ValueError
        The trace lacks starting evidence, options or trials, or a displayed
        step, objective change, slope or limit exceeds 1e307 in magnitude.
    """
    options = search.wolfe_options
    trace = search.iterations
    if options is None or len(trace) < 2 or trace[0].step_size != 0:
        raise ValueError("A Wolfe search needs a retained start and at least one trial.")
    initial = trace[0].objective
    slope = trace[0].directional_derivative
    if initial is None or slope is None or not np.isfinite([initial, slope]).all() or slope >= 0:
        raise ValueError("A Wolfe search needs a finite starting value and negative slope.")
    steps = np.array([t.step_size for t in trace], dtype=float)
    values = np.array([t.objective for t in trace], dtype=float)
    slopes = np.array([t.directional_derivative for t in trace], dtype=float)
    finite = np.isfinite(values) & np.isfinite(slopes)
    positive = steps[steps > 0]
    if not positive.size or not np.isfinite(steps).all():
        raise ValueError("A Wolfe trace needs finite steps and a positive trial.")
    wide = positive.max() > WIDE_STEP_RATIO * float(positive.min())
    # A straight line in step size becomes curved on the logarithmic part of the axis.
    grid = (
        np.r_[0.0, np.geomspace(positive.min(), positive.max(), 256)]
        if wide
        else np.array([0.0, positive.max()])
    )
    fraction = options.sufficient_decrease_fraction
    with np.errstate(over="ignore", invalid="ignore"):
        change = values - initial
    lower = _wolfe_limit(options.curvature_fraction, slope, lower=True)
    approximate = isinstance(options, ApproximateWolfeOptions)
    ordinary = approximate and search.acceptance_condition in ("wolfe", "bound-endpoint")
    upper = _wolfe_limit(2 * fraction - 1, slope) if approximate else -lower
    # Leave room for axis margins and tick positions beyond the observations.
    limit = (
        _wolfe_limit(options.relative_value_tolerance, abs(initial))
        if isinstance(options, ApproximateWolfeOptions) and not ordinary
        else _wolfe_limit(fraction, slope, float(positive.max()))
    )
    if (
        max(
            positive.max(),
            np.max(np.abs(change[finite])),
            np.max(np.abs(slopes[finite])),
            abs(limit),
        )
        > 1e307
    ):
        raise ValueError("Wolfe plot values must not exceed 1e307 in magnitude.")
    labels = {
        "strong-wolfe": "Strong Wolfe",
        "wolfe": "Ordinary Wolfe",
        "approximate-wolfe": "Approximate Wolfe",
        "bound-endpoint": "First bound accepted",
        None: "No step accepted",
    }
    decision = labels[search.acceptance_condition]

    def step_label(step: float) -> str:
        relation = "=" if float(f"{step:.3g}") == step else r"\approx"
        value = _number(step, trailing_zeros=False).strip("$")
        return rf"$\alpha {relation} {value}$"

    if search.converged:
        decision += f" at {step_label(search.step_size)}"
    with _figure_context(True):
        figure, panels = plt.subplots(2, 1, sharex=True, figsize=figure_size("iso_landscape"))
        top, bottom = panels
        figure.suptitle(decision)
        color = item_color(0)
        limit_color = item_color(3)
        meets_slope = slopes >= lower
        bottom.axhline(lower, ls="--", color=limit_color)
        if not ordinary:
            meets_slope &= slopes <= upper
            bottom.axhline(upper, ls="--", color=limit_color)
            bottom.axhspan(lower, upper, color=color, alpha=0.1)
        if approximate and not ordinary:
            meets_value = change <= limit
            top.axhline(limit, color=limit_color, ls="--")
            # Label the line directly only when the space above it has no measurements.
            if np.all(change[finite] <= limit):
                top.annotate(
                    "Relaxed limit",
                    xy=(0.5, limit),
                    xycoords=("axes fraction", "data"),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    color=limit_color,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
                )
            if search.acceptance_condition == "approximate-wolfe":
                gap = float(change[-1]) - _wolfe_limit(fraction, slope, search.step_size)
                title = "Accepted change meets the relaxed limit but misses Armijo"
                if np.isfinite(gap):
                    title += f" by {_number(gap, trailing_zeros=False)}"
                top.set_title(title, pad=11)
            else:
                top.set_title("Objective change must be at or below the relaxed limit")
            bottom.set_title("Approximate Wolfe requires a slope in the shaded band")
            missed = np.flatnonzero(finite & (steps > 0) & ~meets_slope)
            if missed.size:
                gaps = np.maximum(lower - slopes[missed], slopes[missed] - upper)
                index = missed[gaps.argmin()]
                side = "above" if slopes[index] > upper else "below"
                distance = _number(gaps.min(), trailing_zeros=False)
                bottom.set_title(
                    f"Slope at {step_label(steps[index])} is {distance} {side} the required band"
                )
        else:
            limits = [_wolfe_limit(fraction, slope, float(t)) for t in steps]
            meets_value = (values < initial) & (change <= limits)
            curve = [_wolfe_limit(fraction, slope, float(t)) for t in grid]
            top.plot(grid, curve, "--", color=limit_color)
            top.set_title("Objective change must be at or below the Armijo limit")
            bottom.set_title(
                "Ordinary Wolfe requires a slope at or above the dashed line"
                if ordinary
                else "Strong Wolfe requires a slope in the shaded band"
            )
        if search.acceptance_condition == "bound-endpoint":
            bottom.set_title(
                "Armijo suffices at the first bound despite the low slope"
                if ordinary
                else "The slope misses the band but Armijo suffices at the bound"
            )
        top.set_ylabel(r"$f(\alpha)-f(0)$")
        bottom.set_ylabel(r"$f'(\alpha)$")
        bottom.set_xlabel(r"Step size $\alpha$")
        trials = finite & (steps > 0)
        for axis, data, passed in ((top, change, meets_value), (bottom, slopes, meets_slope)):
            axis.plot(0, data[0], "s", color=NEUTRAL_COLOR, label="Start")
            hit, miss = trials & passed, trials & ~passed
            if hit.any():
                axis.plot(steps[hit], data[hit], "o", ms=5, color=color, label="Pass")
            if miss.any():
                axis.plot(
                    steps[miss],
                    data[miss],
                    "x",
                    ms=6,
                    mew=1.6,
                    color=darker_color(BAD_COLOR),
                    path_effects=[withStroke(linewidth=3, foreground="white")],
                    label="Fail",
                )
            if search.converged:
                axis.plot(
                    search.step_size,
                    data[-1],
                    "o",
                    ms=10,
                    markerfacecolor="none",
                    markeredgewidth=1.6,
                    color=GOOD_COLOR,
                    label="Accepted",
                )
            axis.margins(x=0.06, y=0.16)
            axis.yaxis.set_major_locator(tick_locator(4))
        if wide:
            bottom.set_xscale("symlog", linthresh=float(positive.min()), linscale=0.6)
            bottom.set_xlabel(r"Step size $\alpha$ (symmetric log scale)")
        markers = {line.get_label(): line for axis in panels for line in axis.lines}
        names = [name for name in ("Start", "Pass", "Fail", "Accepted") if name in markers]
        figure.legend(
            [markers[name] for name in names], names, loc="outside lower center", ncols=len(names)
        )
        set_omission_note(figure, [ItemCount.of("trials", ~finite)])
    _finish_owned_figure(figure)
    return _finalize_plot(PlotResult(figure, (top, bottom)), plot_options, "wolfe_conditions.png")


@_close_new_figures_on_error
def plot_gradients(
    result: OptimizationResult, *, optimization_method: str | None = None
) -> PlotResult:
    """Plot the Euclidean gradient norms and the accepted step sizes of a gradient-based result.

    Both panels use the recorded iteration numbers across. The gradient of iteration ``k`` is the
    gradient at the start of that step, before the design update. A panel uses a logarithmic axis
    when its values are positive and span more than two decades, so late, small values stay
    visible.

    Parameters
    ----------
    result : OptimizationResult
        Result whose history holds ``GradientIteration`` records with finite gradients, one entry
        per design variable. A solver keeps them with ``retain_derivatives``.
    optimization_method : str | None
        Method name in the figure title, or None for no title. No solver runs.

    Returns
    -------
    PlotResult
        Figure with a gradient-norm panel and an accepted-step-size panel.

    Raises
    ------
    ValueError
        The history has no gradient record, or a gradient is missing or not finite.

    Notes
    -----
    Above 40 records, the markers are dropped and even and odd iterations become two lines: solid
    blue and dashed dark grey, which differ in lightness and dash also without color vision. A
    value that alternates from step to step, as in the zig-zag of steepest descent, then shows as
    two curves instead of a solid band.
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
        figure, axes_array = plt.subplots(1, 2, figsize=figure_size("double_landscape"))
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
                    linewidth=1.6,
                    label="even iteration",
                )
                axis.plot(
                    iterations[~even],
                    values[~even],
                    color=NEUTRAL_COLOR,
                    linewidth=1.6,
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
        if optimization_method:
            figure.suptitle(optimization_method)
        if dense:
            figure.legend(
                *axes[0].get_legend_handles_labels(),
                loc="outside upper center",
                ncols=2,
                frameon=False,
                title="even and odd iterations as separate lines (a zig-zag shows as two curves)",
                title_fontsize=text_size("legend"),
            )
    _finish_owned_figure(figure)
    return PlotResult(figure=figure, axes=axes)


@_close_new_figures_on_error
def plot_line_search(
    result: OptimizationResult,
    iteration: int = -1,
    *,
    ax: Axes | None = None,
    optimization_method: str | None = None,
) -> PlotResult:
    """Plot the objective samples of one recorded line search against their step sizes.

    The markers are colored by trial order, from light (first) to dark (last), and a thin dotted
    line joins them in trial order; the first and the last trial carry their numbers. A dashed
    line marks the selected design-update step. It is green, with a green circle at the accepted
    trial, when the line-search criterion holds, and grey otherwise, for example for a no-motion
    fallback. A missing objective value is not drawn. :func:`plot_point_line_search_progress`
    shows the phases of the search.

    Parameters
    ----------
    result : OptimizationResult
        Result whose history holds ``GradientIteration`` records with line-search traces.
    iteration : int
        Index into the retained gradient records, with Python indexing: -1 is the last record.
    ax : Axes | None
        Axes that receive the plot, without a legend. None creates a figure with one axes and a
        legend titled ``"iteration {k}: {n} trials"``.
    optimization_method : str | None
        Method name in the title of a created figure, or None for no title. No solver runs.

    Returns
    -------
    PlotResult
        Figure and the axes of the plot. A created figure has an omission note below the panel
        that counts the trials without a finite objective value
        (:func:`~designoptpy.core.plotting.figures.set_omission_note`).

    Raises
    ------
    ValueError
        The history has no gradient record, or the selected record has no line-search trace.
    IndexError
        ``iteration`` is outside the retained gradient records.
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
        order_norm = _order_norm(trial_steps.size)
        axis.scatter(
            trial_steps,
            trial_values,
            c=np.arange(trial_steps.size),
            cmap=ORDER_COLORMAP,
            norm=order_norm,
            s=30.0,
            edgecolors=NEUTRAL_COLOR,
            linewidths=0.5,
            zorder=3.0,
        )
        # The first and the last trial carry their numbers, so the order and its end stay
        # readable where the joined trials turn back.
        for index in sorted({0, trial_steps.size - 1} if trial_steps.size else set()):
            if not np.isfinite(trial_values[index]):
                continue
            axis.annotate(
                str(index + 1),
                xy=(float(trial_steps[index]), float(trial_values[index])),
                # The last trial is often the accepted one; its number sits left of the
                # reference line through it.
                xytext=(-3.0, 6.0) if index > 0 else (0.0, 6.0),
                textcoords="offset points",
                horizontalalignment="right" if index > 0 else "center",
                verticalalignment="bottom",
                fontsize=text_size("text"),
                color=NEUTRAL_COLOR,
                path_effects=[withStroke(linewidth=2.5, foreground="white")],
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
            label=f"{'accepted' if converged else 'selected'} step, "
            f"{_number(step.step_size, trailing_zeros=False)}",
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
                label="accepted trial",
            )
        axis.set_xlabel(r"step size $\alpha$")
        axis.set_ylabel("objective")
        # A margin below the lowest trial keeps it clear of the axis and of the accepted marker.
        axis.margins(y=0.05)
        if ax is None:
            # Two swatches, the first and the last trial color, give the direction of the order.
            order_key = tuple(
                Line2D(
                    [],
                    [],
                    linestyle="None",
                    marker="o",
                    markersize=6.0,
                    markerfacecolor=ORDER_COLORMAP(order_norm(position)),
                    markeredgecolor=NEUTRAL_COLOR,
                    markeredgewidth=0.5,
                )
                for position in (0, trial_steps.size - 1)
            )
            handles, labels = axis.get_legend_handles_labels()
            handles.insert(1, cast(Artist, order_key))
            labels.insert(1, f"trial 1 to {trial_steps.size} (light first, dark last)")
            _legend_above(
                axis,
                handles,
                labels,
                title=f"iteration {step.iteration}: {trial_steps.size} trials",
                max_columns=2,
            )
            if optimization_method:
                figure.suptitle(optimization_method)
            set_omission_note(
                figure,
                [ItemCount.of("trials", ~(np.isfinite(trial_steps) & np.isfinite(trial_values)))],
            )
    if ax is None:
        _finish_owned_figure(figure)
    elif figure.get_layout_engine() is None:
        figure.tight_layout()
    return PlotResult(figure=figure, axes=(axis,))


def _plot_spatial_line(axis: Axes, points: np.ndarray, options: Mapping[str, object]) -> Line2D:
    """Draw a line through points with two or three columns; three columns require ``Axes3D``."""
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
    """Replace the data of a line with points of two or three columns."""
    line.set_data(points[:, 0], points[:, 1])
    if points.shape[1] == 3:
        cast(Any, line).set_3d_properties(points[:, 2])


def _spatial_quiver(
    axis: Axes,
    start: np.ndarray,
    delta: np.ndarray,
    options: Mapping[str, object],
) -> Artist:
    """Draw one arrow from ``start`` with the displacement ``delta``, in data units.

    Two-dimensional arrows are quivers with ``angles="xy"``, ``scale_units="xy"``, and
    ``scale=1``. Three-dimensional arrows are :class:`_Arrow3D` patches with a filled head in the
    screen plane, as the two-dimensional heads. The drawn arrow has the length of ``delta``.
    Caller ``options`` replace these keywords.

    Parameters
    ----------
    axis : Axes
        Target axes; three-coordinate vectors require ``Axes3D``.
    start : np.ndarray
        Arrow origin, shape (2,) or (3,).
    delta : np.ndarray
        Arrow displacement, the shape of ``start``.
    options : Mapping[str, object]
        Matplotlib quiver keywords (two coordinates) or ``FancyArrowPatch`` properties (three).

    Returns
    -------
    Artist
        The arrow.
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
    keyword_options = _artist_options({"arrowstyle": "-|>", "mutation_scale": 14.0}, options)
    arrow = _Arrow3D(start, start + delta, **keyword_options)
    axis.add_artist(arrow)
    return arrow


GRADIENT_SHAFT_DASHES: tuple[float, tuple[float, float]] = (0.0, (1.5, 1.0))
"""Dash pattern of the gradient-arrow shaft, in units of the 1.5-point line width.

Matplotlib scales a dash pattern by the line width, so the dashes are 2.25 points long with
1.5-point gaps: clearly shorter than the 3.7-point dashes of the grey step line.
"""


def _dashed_spatial_arrow(
    axis: Axes,
    start: np.ndarray,
    delta: np.ndarray,
    options: Mapping[str, object],
) -> list[Artist]:
    """Draw one arrow with a patterned shaft and a solid filled head, in data units.

    A quiver arrow is one filled polygon, so its shaft cannot be dashed. This arrow is two
    patches instead: a shaft along the whole vector with the ``linestyle`` of ``options``, and
    an :class:`_ArrowHead` at the tip. Three-dimensional shafts use :class:`_Arrow3D`.

    Parameters
    ----------
    axis : Axes
        Target axes; three-coordinate vectors require ``Axes3D``.
    start : np.ndarray
        Arrow origin, shape (2,) or (3,).
    delta : np.ndarray
        Arrow displacement, the shape of ``start``.
    options : Mapping[str, object]
        ``FancyArrowPatch`` properties of both parts, such as ``color``, ``linestyle``, and
        ``gid``. The head is always solid.

    Returns
    -------
    list[Artist]
        The shaft and the head, or no artist for a zero ``delta``.
    """
    if not np.any(delta):
        return []
    tip = start + delta
    shaft_options = _artist_options({"arrowstyle": "-"}, options)
    head_options = _artist_options(
        {"arrowstyle": "-|>", "mutation_scale": 14.0},
        {**options, "linestyle": "-", "label": "_nolegend_"},
    )
    shaft: Artist
    if start.size == 2:
        shaft = axis.add_patch(
            FancyArrowPatch(
                (float(start[0]), float(start[1])),
                (float(tip[0]), float(tip[1])),
                **{"shrinkA": 0.0, "shrinkB": 0.0, **shaft_options},
            )
        )
    else:
        shaft = axis.add_artist(_Arrow3D(start, tip, **shaft_options))
    # The head lies on the shaft, so it does not change the data limits.
    return [shaft, axis.add_artist(_ArrowHead(start, tip, **head_options))]


class _ArrowHead(FancyArrowPatch):
    """Filled head at the tip of one vector that never reaches behind the vector origin.

    A head of fixed size on a very short vector extends behind the vector origin. Each draw
    measures the vector on the screen, after the three-dimensional projection, and the head path
    that the arrow style builds for it. The draw then shrinks the head until the path and its
    outline end at or ahead of the origin. This cap holds for every arrow style, mutation aspect,
    join style, and cap style. A vector too short for the outline of the smallest head, which
    includes a vector of zero drawn length, gets no head.

    Parameters
    ----------
    start, tip : np.ndarray
        Data coordinates of the vector origin and tip, shape (2,) or (3,); three coordinates
        require ``Axes3D``.
    **options : object
        Settable ``FancyArrowPatch`` properties. ``mutation_scale`` is the largest head size,
        in points.
    """

    def __init__(self, start: np.ndarray, tip: np.ndarray, **options: object) -> None:
        super().__init__((0.0, 0.0), (0.0, 0.0), arrowstyle="-|>", shrinkA=0.0, shrinkB=0.0)
        self.update(options)
        self._ends = (np.asarray(start, dtype=np.float64), np.asarray(tip, dtype=np.float64))
        self._largest_scale = float(self.get_mutation_scale())
        self._plane_ends = (self._ends[0][:2], self._ends[1][:2])

    def do_3d_projection(self, renderer: object = None) -> float:
        """Project both ends into the axes plane; return the nearest depth for the draw order."""
        (x0, y0, z0), (x1, y1, z1) = self._ends
        xs, ys, zs = proj3d.proj_transform((x0, x1), (y0, y1), (z0, z1), self.axes.M)  # type: ignore[union-attr]
        self._plane_ends = (np.array([xs[0], ys[0]]), np.array([xs[1], ys[1]]))
        return float(np.min(zs))

    def draw(self, renderer: RendererBase) -> None:
        """Draw the head, capped to the screen length of the vector."""
        start, tip = self._plane_ends
        screen = self.get_transform().transform(np.vstack((start, tip)))
        length = float(np.hypot(*(screen[1] - screen[0])))
        if not length > 0.0:
            return
        # The patch spans the last thousandth of the vector: the span sets only the direction.
        base = tip - 1e-3 * (tip - start)
        self.set_positions((float(base[0]), float(base[1])), (float(tip[0]), float(tip[1])))
        # FancyArrowPatch.draw sets this pixels-per-point factor; get_path needs it before that.
        self._dpi_cor = float(cast(float, renderer.points_to_pixels(1.0)))
        direction = (screen[1] - screen[0]) / length
        room = length - self._outline_reach(renderer)
        largest = self._largest_scale
        full = self._reach_behind(largest, screen[1], direction)
        if full.size == 0:
            return
        if np.max(full) > room:
            # Each head vertex of the built-in styles moves linearly with the mutation scale.
            # Two scales give that line for each vertex, and the smallest scale at which a
            # vertex reaches the room is the cap.
            half = self._reach_behind(0.5 * largest, screen[1], direction)
            if half.shape != full.shape:
                return
            growth = (full - half) / (0.5 * largest)
            offset = full - growth * largest
            if np.any((growth <= 0.0) & (offset > room)):
                return
            growing = growth > 0.0
            scale = float(np.min((room - offset[growing]) / growth[growing]))
            if not scale > 0.0:
                return
            # A custom style can move its vertices in another way, so check the capped head.
            capped = self._reach_behind(scale, screen[1], direction)
            if capped.size == 0 or np.max(capped) > room + 1e-6:
                return
        super().draw(renderer)

    def _reach_behind(self, scale: float, tip: np.ndarray, direction: np.ndarray) -> np.ndarray:
        """Set the mutation scale; return how far each head vertex lies behind the tip.

        Parameters
        ----------
        scale : float
            Mutation scale of the head, in points; positive.
        tip, direction : np.ndarray
            Screen position of the tip and unit screen direction of the vector, shape (2,).

        Returns
        -------
        np.ndarray
            Distance of each drawn path vertex behind the tip along ``direction``, in pixels.
        """
        self.set_mutation_scale(scale)
        path = self.get_path()
        drawn = np.asarray(path.vertices)
        if path.codes is not None:
            drawn = drawn[np.asarray(path.codes) != Path.CLOSEPOLY]
        return np.asarray((tip - self.get_transform().transform(drawn)) @ direction)

    def _outline_reach(self, renderer: RendererBase) -> float:
        """Return how far the outline of the head can reach beyond its path, in pixels.

        Notes
        -----
        Round and bevel joins and butt and round caps stay within half the line width of the
        path. A projecting cap reaches sqrt(2) half line widths. A miter tip ends at most the
        miter limit times half the line width from its vertex. Matplotlib does not set the miter
        limit: Agg, the raster renderer, uses the line width in pixels; PDF, PostScript, and
        Cairo use 10; SVG uses 4. A vector file can hold rasterized parts: Matplotlib's mixed-mode
        renderer then draws through Agg, and the limit of that active renderer applies.
        """
        width = float(self.get_linewidth()) * float(cast(float, renderer.points_to_pixels(1.0)))
        factor = float(np.sqrt(2.0)) if self.get_capstyle() == "projecting" else 1.0
        if self.get_joinstyle() == "miter":
            # MixedModeRenderer keeps its active (vector or raster) renderer in ``_renderer``.
            active = renderer._renderer if isinstance(renderer, MixedModeRenderer) else renderer
            factor = max(factor, width if isinstance(active, RendererAgg) else 10.0)
        return 0.5 * width * factor


class _ArrowKey(Line2D):
    """Legend proxy of a vector arrow, drawn by :class:`_ArrowKeyHandler`.

    Parameters
    ----------
    color : object
        Matplotlib color of the arrow.
    shaft_style : object
        Matplotlib line style of the shaft, such as ``"-"`` or :data:`GRADIENT_SHAFT_DASHES`.
    """

    def __init__(self, color: object, shaft_style: object) -> None:
        super().__init__([], [], color=cast(Any, color), linewidth=1.5)
        self.shaft_style = shaft_style


class _ArrowKeyHandler(HandlerBase):
    """Legend handler that draws an :class:`_ArrowKey` as a shaft with a filled head."""

    def create_artists(
        self,
        legend: Legend,
        orig_handle: Artist,
        xdescent: float,
        ydescent: float,
        width: float,
        height: float,
        fontsize: float,
        trans: Transform,
    ) -> list[Artist]:
        """Return the shaft and the head of the key of ``orig_handle``."""
        key = cast(_ArrowKey, orig_handle)
        middle = height / 2.0 - ydescent
        left, right = -xdescent, width - xdescent
        common: dict[str, Any] = {
            "color": key.get_color(),
            "linewidth": key.get_linewidth(),
            "shrinkA": 0.0,
            "shrinkB": 0.0,
            "transform": trans,
        }
        shaft = FancyArrowPatch(
            (left, middle), (right, middle), arrowstyle="-", linestyle=key.shaft_style, **common
        )
        head = FancyArrowPatch(
            (right - 1.0, middle), (right, middle), arrowstyle="-|>", mutation_scale=14.0, **common
        )
        return [shaft, head]


# The handler serves only the arrow keys of this module, so other legends are unchanged.
Legend.update_default_handler_map({_ArrowKey: _ArrowKeyHandler()})


class _Arrow3D(FancyArrowPatch):
    """Arrow between two points of three-dimensional axes, drawn in the screen plane.

    Each draw projects both ends with the current view, so the head is a filled triangle on the
    screen, as the heads of the two-dimensional quivers. The arrow ends exactly at both points.

    Parameters
    ----------
    start, end : np.ndarray
        Data coordinates of the tail and the tip, shape (3,).
    **options : object
        Settable ``FancyArrowPatch`` properties, such as ``arrowstyle`` and ``color``.
    """

    def __init__(self, start: np.ndarray, end: np.ndarray, **options: object) -> None:
        super().__init__((0.0, 0.0), (0.0, 0.0), shrinkA=0.0, shrinkB=0.0)
        self.update(options)
        self._ends = (np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64))

    def do_3d_projection(self, renderer: object = None) -> float:
        """Project both ends into the axes plane; return the nearest depth for the draw order."""
        (x0, y0, z0), (x1, y1, z1) = self._ends
        xs, ys, zs = proj3d.proj_transform((x0, x1), (y0, y1), (z0, z1), self.axes.M)  # type: ignore[union-attr]
        self.set_positions((float(xs[0]), float(ys[0])), (float(xs[1]), float(ys[1])))
        return float(np.min(zs))


def _frame_arrow_scales(
    requested: float | None,
    step: np.ndarray,
    vectors: tuple[np.ndarray, np.ndarray],
    bound_spans: np.ndarray,
) -> tuple[float, float]:
    """Return the drawing multipliers of the gradient and the search direction of one step.

    The ``arrow_scale`` parameter of :func:`plot_point_gradient_progress` explains the choice.

    Parameters
    ----------
    requested : float | None
        Finite multiplier of both arrows, or None for automatic multipliers.
    step : np.ndarray
        Step displacement (end minus start), shape (n_variables,).
    vectors : tuple[np.ndarray, np.ndarray]
        Stored gradient and search direction, each shape (n_variables,).
    bound_spans : np.ndarray
        Upper minus lower bound of each variable; infinite spans are allowed.

    Returns
    -------
    tuple[float, float]
        Multipliers of the gradient and of the search direction. A ``requested`` value applies to
        both. Otherwise each multiplier draws its vector as long as the step, or, for a zero step,
        as long as one tenth of the smallest finite positive bound span (1 when there is none). A
        zero or nonfinite vector gets 1.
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
    layout: str = "horizontal",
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
    animate: bool | None = None,
    animation_options: AnimationOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot the recorded gradients, search directions, and accepted designs of a local run.

    The first panel is a local view of one step. It shows the gradient (purple arrow, named by the
    gradient symbol) and the search direction (blue arrow, named ``d``) at the step start (open
    circle), and the step end (dark circle). Its limits follow the step and its arrows, with equal
    scaling of all coordinates (a cubic box for three variables). With a contour, grey marks the
    space outside the bounds, where the field ends. The second panel shows the design path through
    the shown step, from the start (open circle) to the final design (open diamond), and marks the
    step end (dark circle). For two variables, a dashed box at its true size marks the window of
    the local view, and a leader identifies the corresponding panel. A window narrower than
    :data:`WINDOW_MIN_DRAWN` of the span is not drawn; a vertical leader then points to its
    center. Both panels of three variables use an orthographic projection, so the arrows keep
    their relative lengths on the screen. A static figure shows the last retained step; an
    animation shows one step per frame.

    Parameters
    ----------
    result : OptimizationResult
        Result with two or three design variables whose history holds ``GradientIteration``
        records with gradients and search directions.
    optimization_method : str
        Method name in the figure title. No solver runs.
    layout : {"horizontal", "vertical"}, default="horizontal"
        Horizontal places the local step to the left of the path. Vertical places it above
        the path and gives each legend the full figure width.
    design_variable_names : tuple[str, ...] | None
        One axis label per design variable, or None for ``$x_{1}$``, ``$x_{2}$``, and so on.
    arrow_scale : float | None
        Finite multiplier of both the gradient and the search direction, so that their drawn
        lengths stay comparable. None draws each arrow as long as the step (one tenth of the
        smallest finite bound span for a zero step), and the legend states the norms of both
        vectors. Tradeoff: one multiplier keeps the length ratio, but it can hide an arrow. The
        gradient and the search direction can differ in length by orders of magnitude, and an
        early direction can be thousands of times longer than a late step. The scale changes only
        the drawing, not the stored vectors or the method step.
    show_contour : bool
        True draws the landscape background, for two variables only.
    contour_levels : int | Sequence[float]
        Number of contour levels, placed at value quantiles of the landscape, or increasing level
        values.
    contour_resolution : int
        Grid nodes per design coordinate, at least two. The landscape costs
        ``contour_resolution**2`` callback rows. A ``landscape_grid`` replaces it.
    contour_use_design_space_limits : bool
        True spans the landscape over the bounds; False over the recorded history. A
        ``landscape_grid`` replaces it.
    max_landscape_evaluations : int | None
        Largest number of landscape grid points (``contour_resolution**2``, or the points of
        ``landscape_grid``), nonnegative, checked before any callback. None removes the cap.
    landscape_batch_size : int | None
        Largest number of grid rows per callback call, positive. None evaluates the grid in one
        call. The values do not depend on the batch size.
    landscape_grid : LandscapeGrid | None
        Prepared landscape of coordinates ``(0, 1)`` from :func:`objective_landscape`, drawn
        without an objective call. None evaluates the grid.
    use_design_space_as_axis_limits : bool
        True sets the axis limits from the bounds; False from the recorded path, padded by 0.05
        design units on each side.
    style_options : ProgressStyleOptions | None
        Overrides for the contours, the path, the markers, and the arrows.
    animate : bool or None
        None animates unless you supply only ``plot_options``. False gives a static plot.
        True returns an animation controller instead of a static plot.
    animation_options : AnimationOptions | None
        Frame rate, slider, export, and pause options of an animation.
    plot_options : PlotOptions | None
        Styling and export of a static figure.

    Returns
    -------
    PlotResult | AnimationController
        The local-view axes and the path axes, or a controller with one frame per retained
        gradient record.

    Raises
    ------
    TypeError
        The layout is not a string or a landscape option has the wrong type.
    ValueError
        The layout is unknown, the history lacks gradient records, gradients or search directions,
        the problem does not have two or three variables, or ``arrow_scale`` is not finite.
        An invalid landscape or one above ``max_landscape_evaluations`` also raises this error.

    Notes
    -----
    Above 40 accepted designs, the path line is thinner, and markers show only about ten landmark
    designs, so that overlapping markers do not hide the route.
    """

    if animate is None:
        animate = plot_options is None or animation_options is not None

    layout = parse_choice(layout, ("horizontal", "vertical"), name="layout")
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
        """Return the line keywords of one marker series without a connecting line."""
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
        horizontal = layout == "horizontal"
        rows, columns = (1, 2) if horizontal else (2, 1)
        # Side-by-side legends need room for vector norms in scientific notation.
        ratio = ISO_RATIO if dimension == 3 else GOLDEN_RATIO
        size = (9.6, 9.6 / ratio) if horizontal else figure_size("iso_portrait")
        figure = plt.figure(figsize=size)
        iteration_axis = figure.add_subplot(rows, columns, 1, projection=projection)
        progress_axis = figure.add_subplot(rows, columns, 2, projection=projection)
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
                # An orthographic projection keeps the relative lengths of the arrows on the
                # screen, as the note "as long as the step" states. The local view has equal
                # spans on all three axes, so a cubic box keeps its directions true. Side-by-side
                # panels need more room at the right edge for the third axis label.
                axis.set_proj_type("ortho")
                axis.set_box_aspect(
                    (1.0, 1.0, 1.0) if axis is iteration_axis else None,
                    zoom=0.78 if horizontal else 0.88,
                )
                # Few ticks keep the labels of the three axes apart; the local view has the
                # longest tick labels, so it takes three ticks per axis.
                for coordinate_axis in (axis.xaxis, axis.yaxis, axis.zaxis):
                    coordinate_axis.set_major_locator(
                        tick_locator(3 if axis is iteration_axis else 4)
                    )
                    coordinate_axis.labelpad = 10.0
                    # Matplotlib strokes a pane as an open polygon, so the outer edge of the side
                    # pane is missing and the box looks cut there. A closed grey edge (half
                    # transparent, as the pane) outlines every back face.
                    coordinate_axis.pane.set_closed(True)
                    coordinate_axis.pane.set_edgecolor("0.45")
                    coordinate_axis.pane.set_linewidth(0.8)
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
                    "linewidth": 1.2 if dense else 1.4,
                    "label": "design path",
                    # Above the landmark markers, so a zig-zag smaller than a marker shows.
                    "zorder": 4.2,
                },
                styles.path,
            ),
        )
        # A dense path marks about ten landmark designs instead of every accepted design.
        stride = int(np.ceil((path.shape[0] - 1) / LANDMARK_COUNT)) if dense else 1
        accepted_style = marker_style(
            "o",
            4.0,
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
        # The step end of the local view, so the current step can be found on the path.
        step_end_style = marker_style("o", 6.0, NEUTRAL_COLOR, "white", "step end")
        step_end_style["markeredgewidth"] = 1.0
        step_end_style["zorder"] = 4.4
        progress_step_end = _plot_spatial_line(
            progress_axis, empty, _artist_options(step_end_style, styles.optimum_candidate)
        )
        # The frame callback creates the arrow names later, outside the style context, so
        # they take this font of the figure.
        label_font = FontProperties(
            family=plt.rcParams["font.family"],
            size=plt.rcParams["axes.labelsize"],
            math_fontfamily=plt.rcParams["mathtext.fontset"],
        )
        # The arrows lie above the step-end and final-design markers, so their heads stay visible.
        # The gradient arrow has a short-dashed shaft (GRADIENT_SHAFT_DASHES), so it differs from
        # the solid search-direction arrow also when color is lost.
        gradient_options = _artist_options(
            {
                "color": item_color(3),
                "linewidth": 1.5,
                "linestyle": GRADIENT_SHAFT_DASHES,
                "label": "gradient (ascent)",
                "zorder": 4.3,
            },
            styles.gradient_arrow,
        )
        search_options = _artist_options(
            {"color": item_color(0), "linewidth": 1.5, "label": "search direction", "zorder": 4.3},
            styles.search_direction_arrow,
        )
        # Proxy symbols list the arrows, which each frame creates again. Each key draws the
        # shaft (solid or dashed) and the filled head of its arrow.
        arrow_symbols = [
            _ArrowKey(options.get("color", NEUTRAL_COLOR), options.get("linestyle", "-"))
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
        window_name: Annotation | None = None
        if dimension == 2:
            iteration_axis.set_aspect("equal", adjustable="box")
            # Few ticks: the local view can be narrow, with long tick labels.
            for coordinate_axis in (iteration_axis.xaxis, iteration_axis.yaxis):
                coordinate_axis.set_major_locator(tick_locator(4))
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
            )
            progress_axis.add_patch(local_window)
            # A short leader names the window beside it, clear of the markers inside it.
            window_name = progress_axis.annotate(
                "local view (left panel)" if horizontal else "local view (upper panel)",
                xy=(0.0, 0.0),
                xytext=(0.0, 0.0),
                textcoords="offset points",
                fontsize=text_size("text"),
                color=NEUTRAL_COLOR,
                # An opaque box, not a halo: contour lines also pass between the glyphs.
                bbox={"boxstyle": "square,pad=0.15", "facecolor": "white", "edgecolor": "none"},
                arrowprops={"arrowstyle": "-", "color": NEUTRAL_COLOR, "linewidth": 0.8},
                zorder=4.6,
                annotation_clip=False,
            )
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
            max_columns=3,
        )
        _legend_above(
            progress_axis,
            [
                accepted_path,
                initial_point,
                accepted_points,
                progress_step_end,
                progress_final,
                *_unavailable_symbols((progress_axis,)),
            ],
            title=(
                f"whole design space; {_background_note('objective')}"
                if show_contour
                else "whole design space"
            ),
            heading=False,
        )

        def update(frame: int) -> tuple[Artist, ...]:
            """Draw gradient step ``frame`` and the design path through it; return the artists."""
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
            vector_artists.extend(
                _dashed_spatial_arrow(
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
            # visible; the path panel keeps the whole design space.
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
                norm_g = float(np.linalg.norm(step.gradient))
                norm_d = float(np.linalg.norm(step.search_direction))
                detail_legend.set_title(
                    f"local view of iteration {step.iteration}:\n"
                    rf"$\|\nabla f\|_2$ = {_number(norm_g, trailing_zeros=False)}, "
                    rf"$\|d\|_2$ = {_number(norm_d, trailing_zeros=False)}, "
                    r"step length $\|\alpha d\|_2$ = "
                    f"{_number(float(np.linalg.norm(current - previous)), trailing_zeros=False)}\n"
                    + (
                        "arrows: directions only, as long as the step"
                        if arrow_scale is None
                        else rf"arrows drawn at {_number(arrow_scale, trailing_zeros=False)}"
                        r" $\times$ their vectors"
                    )
                    + ("\ngrey: outside the bounds" if beyond and shaded_outside else "")
                )
            revealed = path[: frame + 2]
            _set_spatial_line(accepted_path, revealed)
            # Landmarks: every stride-th accepted design (row numbers counted from the start).
            landmark_rows = np.arange(stride, revealed.shape[0], stride)
            _set_spatial_line(accepted_points, revealed[landmark_rows])
            _set_spatial_line(progress_step_end, revealed[-1:])
            if local_window is not None and window_name is not None:
                # The window has its true size. A window too small to see is not drawn; the
                # leader then stops just outside the markers at its center.
                drawn = bool(2.0 * half[0] >= WINDOW_MIN_DRAWN * float(np.max(spans[:2])))
                shown_half = half[:2] if drawn else np.zeros(2)
                local_window.set_visible(drawn)
                local_window.set_bounds(
                    float(center[0] - shown_half[0]),
                    float(center[1] - shown_half[1]),
                    float(2.0 * shown_half[0]),
                    float(2.0 * shown_half[1]),
                )
                # The name sits off the corner that points to the middle of the panel. Without
                # a drawn window, a vertical leader keeps the name off the last path segment,
                # which reaches the step end from the side.
                middle = np.array([np.mean(full_limits[0]), np.mean(full_limits[1])])
                toward = np.where(center[:2] <= middle, 1.0, -1.0)
                if not drawn:
                    toward[0] = 0.0
                corner = center[:2] + toward * shown_half
                window_name.xy = (float(corner[0]), float(corner[1]))
                gap, length = (0.0, 10.0) if drawn else (5.0, 16.0)
                if window_name.arrow_patch is not None:
                    window_name.arrow_patch.shrinkB = gap
                window_name.set_position(
                    ((length + gap) * float(toward[0]), (length + gap) * float(toward[1]))
                )
                window_name.set_horizontalalignment(
                    "center" if toward[0] == 0 else "left" if toward[0] > 0 else "right"
                )
                window_name.set_verticalalignment("bottom" if toward[1] > 0 else "top")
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
                progress_step_end,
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
    animate: bool | None = None,
    animation_options: AnimationOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot or animate the trials of one recorded line search, by phase.

    The module docstring explains the phases and the no-motion fallback. Each phase has its own
    item color and marker: bracketing trials are cyan circles, sectioning trials yellow squares,
    backtracking trials (Armijo records included) purple downward triangles, and other saved
    phases grey diamonds under their own names. Faint dotted vertical lines mark every trial step.
    A missing objective value is not drawn. The selected step is drawn apart from its phase:

    - criterion met: a large open green circle with a green center dot and a green dashed
      reference line;
    - criterion unmet: a large dashed green circle with a green center dot and a grey reference
      line;
    - no-motion fallback: a red cross and a grey reference line, because the search rejected its
      trials.

    The circle surrounds the neighboring trial markers, and its center dot marks the selected
    step among them. The selected trial has no phase marker, so its legend entry names the phase,
    for example "accepted trial, quadratic interpolation".

    The step axis is linear, with one shared power of ten for its tick labels. When the largest
    trial step is more than :data:`WIDE_STEP_RATIO` times the smallest positive one, as after a
    long bracketing that halves or doubles the step, the axis is symmetric logarithmic: linear
    from zero to the smallest positive trial step and logarithmic above it, so that each halving
    takes the same width. The legend title then states this scale. The objective axis is
    logarithmic when the positive values span more than two decades; it then starts at or below a
    power of ten, so a labeled decade lies below every value.

    An animation reveals one trial per frame, rings the newest trial, and names it and its phase
    in the legend title ("trial j of n (ringed): phase"). The reference line stays on every
    frame, and its legend entry ends in "(end result)".

    Parameters
    ----------
    result : OptimizationResult
        Result whose history holds ``GradientIteration`` records with line-search traces.
    iteration : int
        Index into the retained gradient records, with Python indexing: -1 is the last record.
    ax : Axes | None
        Axes that receive the plot; they keep the font of the caller. An animation adds its slider
        to their figure. None creates a figure in the package style.
    plot_objective_value_along_line : bool
        True draws the plotted scalar along the search direction, from step zero to the largest
        trial or selected step. The curve calls the callbacks again (see
        :mod:`designoptpy.point.plotting.base`), and every value must be finite.
    objective_value_along_line_discretization : int
        Number of curve samples, at least two, evenly spaced along the displayed step axis.
    pause_between_frames : bool
        Replaces ``pause_between_frames`` of ``animation_options`` (see :class:`AnimationOptions`).
    style_options : ProgressStyleOptions | None
        Overrides for the curve, the phase markers, and the selected step.
    animate : bool or None
        None animates unless you supply only ``plot_options``. False gives a static plot.
        True returns an animation controller instead of a static plot.
    animation_options : AnimationOptions | None
        Frame rate, slider, and export options of an animation. A slider label left at
        ``"frame"`` becomes ``"trial"``.
    plot_options : PlotOptions | None
        Styling and export of a static figure.

    Returns
    -------
    PlotResult | AnimationController
        The static plot, or a controller with one frame per trial. A created figure has an
        omission note below the panel that counts the shown trials without a finite objective
        value (:func:`~designoptpy.core.plotting.figures.set_omission_note`).

    Raises
    ------
    ValueError
        The history has no gradient record, the selected record has no trial,
        ``objective_value_along_line_discretization`` is not an integer of at least two, or the
        curve does not have one finite value per sample.
    IndexError
        ``iteration`` is outside the retained gradient records.
    """

    if animate is None:
        animate = plot_options is None or animation_options is not None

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

    def phase_name(search_type: str) -> str:
        """Return the phase category of a saved trial phase."""
        saved_phase = search_type.casefold()
        if saved_phase.startswith("bracket"):
            return "bracketing"
        if saved_phase.startswith(("backtracking", "armijo")):
            return "backtracking"
        if saved_phase.startswith("section"):
            return "sectioning"
        return search_type.replace("_", " ")

    # Keep the saved mechanism visible. Backtracking tests sufficient decrease;
    # sectioning refines an interval. Neither category implies trial acceptance.
    phase_positions: dict[str, list[int]] = {}
    for index, item in enumerate(trace):
        if not accepted[index]:
            phase_positions.setdefault(phase_name(item.search_type), []).append(index)
    # The selected trial has no phase marker, so its entry names the phase.
    accepted_phase = (
        f", {phase_name(trace[int(matches[-1])].search_type)}"
        if matches.size and not no_motion_fallback
        else ""
    )

    positive_steps = step_sizes[np.isfinite(step_sizes) & (step_sizes > 0.0)]
    wide_steps = bool(
        positive_steps.size
        and float(np.max(positive_steps)) > WIDE_STEP_RATIO * float(np.min(positive_steps))
    )
    if no_motion_fallback:
        selection_label = "no-motion fallback (search rejected)"
        reference_label = f"selected no-motion step, {_number(selected_step, trailing_zeros=False)}"
        selection_style: dict[str, object] = {
            "marker": "X",
            "s": 90.0,
            "color": BAD_COLOR,
            "edgecolor": darker_color(BAD_COLOR, 0.6),
            "linewidths": 0.8,
        }
        reference_color: object = NEUTRAL_COLOR
    elif not line_search.converged:
        selection_label = f"accepted trial{accepted_phase} (criterion unmet)"
        reference_label = f"selected step, {_number(selected_step, trailing_zeros=False)}"
        # Open rings: the trial markers under and beside the selected trial stay visible.
        selection_style = {
            "marker": "o",
            "s": 150.0,
            "facecolor": "none",
            "edgecolor": GOOD_COLOR,
            "linewidths": 1.6,
            "linestyle": "--",
        }
        reference_color = NEUTRAL_COLOR
    else:
        selection_label = f"accepted trial{accepted_phase}"
        reference_label = f"accepted step, {_number(selected_step, trailing_zeros=False)}"
        selection_style = {
            "marker": "o",
            "s": 150.0,
            "facecolor": "none",
            "edgecolor": GOOD_COLOR,
            "linewidths": 2.0,
        }
        reference_color = GOOD_COLOR

    with _figure_context(ax is None):
        figure, axis = _target_axes(ax)
        if ax is None and animate:
            # The slider takes room below the panel, so an animation figure is ISO landscape
            # (sqrt 2), and the data keep about the height of the static figure.
            figure.set_size_inches(figure.get_figwidth(), figure.get_figwidth() / ISO_RATIO)
        scale_note = ""
        if wide_steps:
            threshold = float(np.min(positive_steps))
            axis.set_xscale("symlog", linthresh=threshold, linscale=0.6)
            # A long tick marks where the axis turns from linear to logarithmic.
            axis.xaxis.set_minor_locator(FixedLocator([threshold]))
            axis.tick_params(axis="x", which="minor", length=9.0, width=1.4, color=NEUTRAL_COLOR)
            scale_note = (
                f"\nstep axis: linear up to {_number(threshold, trailing_zeros=False)} "
                "(long tick), logarithmic above"
            )
        else:
            # One power of ten for all tick labels (for example 0.5, 1, 1.5 with x 10^-3).
            formatter = ExactDecimalFormatter(useMathText=True)
            formatter.set_powerlimits((-2, 4))
            axis.xaxis.set_major_formatter(formatter)
            axis.xaxis.set_major_locator(tick_locator(5))
        # Two percent of the shown span on each side keeps the markers at zero and at the
        # largest step whole.
        display = axis.xaxis.get_transform()
        low, high = display.transform(np.asarray(_finite_limits(0.0, maximum_step)))
        margin = 0.02 * (high - low)
        axis.set_xlim(*display.inverted().transform(np.array([low - margin, high + margin])))
        plotted_objectives = [objectives, np.array([step.objective_value])]
        if plot_objective_value_along_line:
            current_design = np.asarray(step.starting_point, dtype=np.float64).reshape(-1)
            # Samples evenly spaced on the displayed axis, so a logarithmic part is smooth too.
            display = axis.xaxis.get_transform()
            ends = display.transform(np.array([0.0, maximum_step]))
            line_steps = display.inverted().transform(
                np.linspace(ends[0], ends[1], objective_value_along_line_discretization)
            )
            line_steps[0], line_steps[-1] = 0.0, maximum_step
            line_designs = current_design + line_steps[:, None] * step.search_direction
            line_objectives = as_float_array(
                _plot_objective(result)(line_designs), name="objective"
            ).reshape(-1)
            if line_objectives.size != line_steps.size or np.any(~np.isfinite(line_objectives)):
                raise ValueError("objective must return one finite scalar per line sample.")
            plotted_objectives.append(line_objectives)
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
                # A white halo around each trial marker keeps two nearly equal steps apart: the
                # later marker cuts a white gap into the earlier one instead of merging with it.
                "path_effects": [withStroke(linewidth=2.0, foreground="white")],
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
        # A selection ring surrounds the neighboring trial markers too, so a small dot marks the
        # selected step at its center. Its key shares the entry of the ring.
        center_dot = (
            axis.scatter(
                np.asarray(accepted_artist.get_offsets())[:, 0],
                np.asarray(accepted_artist.get_offsets())[:, 1],
                marker="o",
                s=14.0,
                color=GOOD_COLOR,
                edgecolor="white",
                linewidths=0.6,
                zorder=3.6,
            )
            if selection_style.get("marker") == "o"
            else None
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
        # An animation rings the newest trial. The legend title names it ("(ringed)"), so the
        # ring needs no legend entry of its own.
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
        if wide_steps:
            # Decade tick labels in the number form of the figure.
            axis.xaxis.set_major_formatter(FuncFormatter(_tick_number))
        axis.set_xlabel(r"step size $\alpha$")
        axis.set_ylabel("objective")
        # Trials far from the minimum can be decades above the others, which a linear axis would
        # flatten onto one line.
        all_objectives = np.concatenate(plotted_objectives)
        if _log_if_wide(axis, all_objectives):
            # The axis starts at or below a power of ten, so a labeled decade lies below every
            # value. The trials near the minimum then read against a label, not only against
            # unlabeled minor ticks. A 5 % logarithmic margin keeps the extreme markers off the
            # axis lines.
            finite = all_objectives[np.isfinite(all_objectives)]
            low, high = np.log10(float(finite.min())), np.log10(float(finite.max()))
            margin = 0.05 * (high - low)
            axis.set_ylim(10.0 ** min(np.floor(low), low - margin), 10.0 ** (high + margin))
        else:
            # The accepted-trial ring usually sits at the lowest objective. An 8 % margin below
            # (5 % above) keeps the whole ring off the axis line, as in DesignOptRs.
            finite = all_objectives[np.isfinite(all_objectives)]
            if finite.size:
                low, high = _finite_limits(float(finite.min()), float(finite.max()))
                axis.set_ylim(low - 0.08 * (high - low), high + 0.05 * (high - low))
        _set_grid(axis, True)
        title = f"iteration {step.iteration}: {len(trace)} trials{scale_note}"
        # The reference line and the selected trial follow the curve, so the three longest
        # entries share the first column and the legend keeps two columns also with the
        # "(end result)" and "(at end)" marks.
        found, labels = axis.get_legend_handles_labels()
        handles: list[LegendHandle] = list(found)
        moved: tuple[Artist, ...] = (accepted_line, accepted_artist)
        for target, moved_artist in enumerate(moved, start=1):
            position = handles.index(moved_artist)
            handles.insert(target, handles.pop(position))
            labels.insert(target, labels.pop(position))
        if center_dot is not None:
            handles[handles.index(accepted_artist)] = _OverlaidHandles(
                (accepted_artist, center_dot)
            )
        _legend_above(axis, handles, labels, title=title, max_columns=3)
        # A trial without a finite objective value has no marker. The shown trials only grow
        # with the frame, so the whole trace bounds the note of an animation.
        trial_missing = ~(np.isfinite(step_sizes) & np.isfinite(objectives))
        bound = [ItemCount.of("trials", trial_missing)]
        if ax is None:
            set_omission_note(figure, bound, bound=bound if animate else None)
    if ax is None:
        _finish_owned_figure(figure)
    elif figure.get_layout_engine() is None:
        figure.tight_layout()
    if not animate:
        return _finalize_plot(PlotResult(figure, (axis,)), plot_options, "line_search_progress.png")

    for trace_artist in (
        *(artist for _, artist in phase_artists),
        accepted_artist,
        *([] if center_dot is None else [center_dot]),
        *evaluation_lines,
    ):
        trace_artist.set_visible(False)

    def update(frame: int) -> tuple[Artist, ...]:
        """Reveal the trials through ``frame``, ring the newest trial, and return the artists."""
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
        if center_dot is not None:
            center_dot.set_visible(True)
            _set_marker_offsets(center_dot, np.asarray(accepted_artist.get_offsets()))
        for index, line in enumerate(evaluation_lines):
            line.set_visible(index <= frame)
        if ax is None:
            set_omission_note(
                figure, [ItemCount.of("trials", trial_missing[: frame + 1])], bound=bound
            )
        if current_ring is not None:
            newest = np.array([[step_sizes[frame], objectives[frame]]])
            _set_marker_offsets(
                current_ring, newest if np.all(np.isfinite(newest)) else np.empty((0, 2))
            )
        # The legend sync rebuilds the legend each frame, so the current one is looked up.
        current_legend = axis.get_legend()
        if current_legend is not None:
            current_legend.set_title(
                f"iteration {step.iteration}, trial {frame + 1} of {len(trace)} (ringed): "
                f"{trace[frame].search_type.replace('_', ' ')}{scale_note}"
            )
        return (
            *(artist for _, artist in phase_artists),
            accepted_artist,
            *([] if center_dot is None else [center_dot]),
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
