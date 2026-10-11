"""Draw one-, two-, and three-dimensional box views.

Functions accept ``Box`` objects or two-row arrays with lower and upper bound rows.
Dimension indices are zero based. Functions update supplied axes and return the created graphics
objects.
They do not display or close figures. Box vertices and intervals define the displayed geometry.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from designopt.core.plotting.colors import sso_color


def _box_array(box: object) -> np.ndarray:
    """Coerce a box to a finite ``(2, dimension)`` bound array."""
    if hasattr(box, "lower") and hasattr(box, "upper"):
        values = np.vstack((box.lower, box.upper))
    else:
        values = np.asarray(box, dtype=float)
    if (
        values.ndim != 2
        or values.shape[0] != 2
        or values.shape[1] == 0
        or np.any(~np.isfinite(values))
        or np.any(values[0] > values[1])
    ):
        raise ValueError("box must contain finite ordered lower and upper rows")
    return values


def plot_box(
    axes: Axes,
    box: object,
    *,
    color: str | None = None,
    alpha: float = 0.0,
    line_width: float = 2.0,
    dimensions: tuple[int, ...] | None = None,
    **kwargs: object,
) -> tuple[Artist, ...]:
    """Plot a closed box or a selected one-to-three-dimensional projection.
    Matplotlib calls plotted lines, patches, and collections Artist objects.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes supplied by the caller. The function draws into these axes.
    box : object
        Lower and upper bounds for each design coordinate.
    color : str | None
        A Matplotlib color or a color sequence aligned with the plotted series.
    alpha : float
        Matplotlib opacity in the inclusive range ``[0, 1]``.
    line_width : float
        Matplotlib line width in points.
    dimensions : tuple[int, ...] | None
        Unique zero-based box coordinates to project. ``None`` selects the
        first one to three coordinates.
    **kwargs : object
        Matplotlib line, patch, or collection properties. These override the
        generated color, opacity, and line-width defaults; ``y_value`` (or
        ``YValue``) sets the vertical coordinate of a one-dimensional box.

    Returns
    -------
    tuple[Artist, ...]
        Artists created for the selected one-, two-, or three-dimensional box view.
    """

    values = _box_array(box)
    selected = tuple(range(min(3, values.shape[1]))) if dimensions is None else dimensions
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(index < 0 or index >= values.shape[1] for index in selected)
    ):
        raise ValueError("dimensions must contain unique valid box indices")
    values = values[:, selected]
    dimension = values.shape[1]
    if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between zero and one")
    if not np.isfinite(line_width) or line_width <= 0.0:
        raise ValueError("line_width must be finite and positive")
    selected_color = color or "black"
    style = dict(cast(dict[str, Any], kwargs))
    if dimension == 1:
        y_value = np.asarray(style.pop("y_value", style.pop("YValue", 0.0)))
        if (
            y_value.ndim != 0
            or not np.issubdtype(y_value.dtype, np.number)
            or np.iscomplexobj(y_value)
            or not np.isfinite(y_value)
        ):
            raise ValueError("y_value must be a finite scalar")
        line = axes.plot(
            values[:, 0],
            np.full(2, float(y_value.item())),
            **{"color": style.pop("c", selected_color), "linewidth": line_width, **style},
        )[0]
        return (line,)
    if dimension == 2:
        defaults: dict[str, Any] = {
            "facecolor": to_rgba(selected_color, alpha),
            "edgecolor": selected_color,
            "linewidth": line_width,
        }
        defaults.update(style)
        rectangle = Rectangle(
            values[0],
            *(values[1] - values[0]),
            **defaults,
        )
        axes.add_patch(rectangle)
        axes.autoscale_view()
        return (rectangle,)
    if dimension == 3:
        corners = np.array(
            [[x, y, z] for x in values[:, 0] for y in values[:, 1] for z in values[:, 2]]
        )
        faces = [
            (0, 1, 3, 2),
            (4, 5, 7, 6),
            (0, 1, 5, 4),
            (2, 3, 7, 6),
            (0, 2, 6, 4),
            (1, 3, 7, 5),
        ]
        defaults = {
            "facecolors": to_rgba(selected_color, alpha),
            "edgecolors": selected_color,
            "linewidths": line_width,
        }
        defaults.update(style)
        collection = Poly3DCollection([corners[list(face)] for face in faces], **defaults)
        add_collection = getattr(axes, "add_collection3d", None)
        if add_collection is None:
            raise TypeError("three-dimensional box plotting requires 3-D axes")
        add_collection(collection)
        auto_scale = getattr(axes, "auto_scale_xyz", None)
        if auto_scale is not None:
            auto_scale(values[:, 0], values[:, 1], values[:, 2])
        return (collection,)
    raise ValueError("box plotting supports one to three dimensions")


def plot_intervals(
    axes: Axes,
    boxes: Sequence[object] | object,
    *,
    domain: object | None = None,
    labels: Sequence[str] | None = None,
    normalize: bool = True,
    design_space_lower_bound: object | None = None,
    design_space_upper_bound: object | None = None,
    normalize_intervals: bool | None = None,
    variable_labels: Sequence[str] | None = None,
    label_options: dict[str, Any] | None = None,
    text_formatting: str = " %.g",
    text_options: dict[str, Any] | None = None,
    plot_corridor: bool = True,
    line_options: dict[str, Any] | None = None,
    corridor_options: dict[str, Any] | None = None,
    design_space_options: dict[str, Any] | None = None,
    design_intervals_options: dict[str, Any] | None = None,
    **kwargs: object,
) -> tuple[Artist, ...]:
    """Plot design intervals and their design-space ranges.

    The single-box route can
    normalize each variable independently, draw the design-space and interval
    verticals, connect both interval boundaries, and annotate all four values.
    The older multi-box Python route remains available as a compact comparison.
    ``domain`` is shorthand for both design-space bounds, while ``labels`` is
    retained as an alias for ``variable_labels``.
    A corridor is the pair of lines connecting lower and upper bounds across variables.
    These lines show how interval endpoints vary between variables. They do not add shaded area.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes supplied by the caller. The function draws into these axes.
    boxes : Sequence[object] | object
        Ordered box collection aligned with the corresponding variants or runs.
    domain : object | None
        Outer design-space box or a two-row array of lower and upper bounds.
    labels : Sequence[str] | None
        Display labels aligned with the corresponding labels entries.
    normalize : bool
        Scale displayed bounds by their design-space span. For a single box,
        ``normalize_intervals`` takes precedence when explicitly supplied.
    design_space_lower_bound : object | None
        Lower bound, broadcast according to the documented data shape.
    design_space_upper_bound : object | None
        Upper bound, broadcast according to the documented data shape.
    normalize_intervals : bool | None
        Explicit single-box normalization override. ``None`` inherits
        ``normalize``; otherwise the value selects raw or per-variable
        design-space coordinates.
    variable_labels : Sequence[str] | None
        Display labels aligned with the corresponding variable labels entries.
    label_options : dict[str, Any] | None
        Matplotlib keyword options applied to interval labels.
    text_formatting : str
        Numeric format string for the interval annotations.
    text_options : dict[str, Any] | None
        Matplotlib keyword options applied to interval annotations.
    plot_corridor : bool
        Draw lines connecting the lower and upper interval endpoints across
        variables in the single-box view.
    line_options : dict[str, Any] | None
        Matplotlib keyword options for the plotted lines.
    corridor_options : dict[str, Any] | None
        Matplotlib line properties applied to both connecting corridor boundaries.
    design_space_options : dict[str, Any] | None
        Style options for the outer design-space interval.
    design_intervals_options : dict[str, Any] | None
        Style options for the retained design intervals.
    **kwargs : object
        Common Matplotlib line properties. In the single-box view they
        override ``line_options`` and are themselves overridden by the
        corridor, design-space, or design-interval-specific options.

    Returns
    -------
    tuple[Artist, ...]
        Interval, corridor, design-space, and annotation artists in creation order.

    Notes
    -----
    In the single-box view, normalization maps each value to ``(value - lower) / (upper - lower)``.
    Each interval then shows a fraction of its own design-space span, independent of variable units.
    Connecting lines compare endpoints across variables; they do not imply a physical relation
    between those coordinates.
    """

    try:
        single = _box_array(boxes)
    except (TypeError, ValueError):
        if not isinstance(boxes, Sequence) or len(boxes) == 0:
            return ()
        arrays = [_box_array(box) for box in boxes]
        single_input = False
    else:
        arrays = [single]
        single_input = True
    dimension = arrays[0].shape[1]
    if any(item.shape[1] != dimension for item in arrays):
        raise ValueError("all boxes must share the same dimension")
    reference = None if domain is None else _box_array(domain)
    if reference is not None and reference.shape[1] != dimension:
        raise ValueError("boxes and domain must share the same dimension")
    if single_input:
        return _plot_single_interval_box(
            axes,
            arrays[0],
            reference=reference,
            labels=variable_labels if variable_labels is not None else labels,
            normalize=normalize if normalize_intervals is None else normalize_intervals,
            design_space_lower_bound=design_space_lower_bound,
            design_space_upper_bound=design_space_upper_bound,
            label_options=label_options,
            text_formatting=text_formatting,
            text_options=text_options,
            plot_corridor=plot_corridor,
            line_options=line_options,
            corridor_options=corridor_options,
            design_space_options=design_space_options,
            design_intervals_options=design_intervals_options,
            extra_line_options=cast(dict[str, Any], kwargs),
        )
    scale_lower = (
        np.min(np.vstack([item[0] for item in arrays]), axis=0)
        if reference is None
        else reference[0]
    )
    scale_upper = (
        np.max(np.vstack([item[1] for item in arrays]), axis=0)
        if reference is None
        else reference[1]
    )
    scale = np.where(scale_upper > scale_lower, scale_upper - scale_lower, 1.0)
    artists: list[Artist] = []
    style = cast(dict[str, Any], kwargs)
    for index, values in enumerate(arrays):
        shown = (values - scale_lower) / scale if normalize else values
        label = labels[index] if labels is not None and not single_input else None
        artists.extend(axes.plot(np.arange(dimension), shown[0], marker="v", label=label, **style))
        artists.extend(axes.plot(np.arange(dimension), shown[1], marker="^", **style))
    axes.set_xticks(np.arange(dimension))
    return tuple(artists)


def _plot_single_interval_box(
    axes: Axes,
    intervals: np.ndarray,
    *,
    reference: np.ndarray | None,
    labels: Sequence[str] | None,
    normalize: bool,
    design_space_lower_bound: object | None,
    design_space_upper_bound: object | None,
    label_options: dict[str, Any] | None,
    text_formatting: str,
    text_options: dict[str, Any] | None,
    plot_corridor: bool,
    line_options: dict[str, Any] | None,
    corridor_options: dict[str, Any] | None,
    design_space_options: dict[str, Any] | None,
    design_intervals_options: dict[str, Any] | None,
    extra_line_options: dict[str, Any],
) -> tuple[Artist, ...]:
    """Render the single-box interval visualization."""

    dimension = intervals.shape[1]
    lower_source = reference[0] if reference is not None else intervals[0]
    upper_source = reference[1] if reference is not None else intervals[1]
    lower = _interval_bound(design_space_lower_bound, lower_source, dimension, "lower")
    upper = _interval_bound(design_space_upper_bound, upper_source, dimension, "upper")
    if np.any(lower >= upper):
        raise ValueError("every design-space lower bound must be below its upper bound")
    if np.any(intervals[0] < lower) or np.any(intervals[1] > upper):
        raise ValueError("design intervals must lie inside the design-space bounds")
    if labels is None:
        tick_labels = tuple(f"$x_{{{index + 1}}}$" for index in range(dimension))
    else:
        if len(labels) != dimension:
            raise ValueError("variable labels must match the interval dimension")
        tick_labels = tuple(str(label) for label in labels)
    if not isinstance(text_formatting, str):
        raise TypeError("text_formatting must be text")

    span = upper - lower
    shown_intervals = (intervals - lower) / span if normalize else intervals
    shown_lower = np.zeros(dimension) if normalize else lower
    shown_upper = np.ones(dimension) if normalize else upper
    positions = np.arange(1, dimension + 1, dtype=float)
    shared = dict(line_options or {})
    shared.update(extra_line_options)
    corridor_style: dict[str, Any] = {
        "linewidth": 1.5,
        "marker": "o",
        "color": sso_color("candidate"),
    }
    corridor_style.update(shared)
    corridor_style.update(corridor_options or {})
    space_style: dict[str, Any] = {"linewidth": 1.5, "color": "black"}
    space_style.update(shared)
    space_style.update(design_space_options or {})
    interval_style: dict[str, Any] = {
        "linewidth": 1.5,
        "color": sso_color("feasible"),
    }
    interval_style.update(shared)
    interval_style.update(design_intervals_options or {})
    artists: list[Artist] = []
    if plot_corridor:
        artists.extend(axes.plot(positions, shown_intervals[0], **corridor_style))
        artists.extend(axes.plot(positions, shown_intervals[1], **corridor_style))
    configured_text: dict[str, Any] = {
        "fontsize": 12,
        "horizontalalignment": "left",
        "verticalalignment": "center",
    }
    configured_text.update(text_options or {})
    for index, position in enumerate(positions):
        artists.extend(
            axes.plot(
                [position, position],
                [shown_lower[index], shown_upper[index]],
                **space_style,
            )
        )
        artists.extend(
            axes.plot(
                [position, position],
                shown_intervals[:, index],
                **interval_style,
            )
        )
        for shown, raw in (
            (shown_lower[index], lower[index]),
            (shown_upper[index], upper[index]),
            (shown_intervals[0, index], intervals[0, index]),
            (shown_intervals[1, index], intervals[1, index]),
        ):
            artists.append(axes.text(position, shown, text_formatting % raw, **configured_text))
    axes.set_xticks(positions, tick_labels, **(label_options or {}))
    axes.set_xlim(0.5, dimension + 0.5)
    axes.set_yticks([])
    axes.spines["left"].set_visible(False)
    return tuple(artists)


def _interval_bound(
    supplied: object | None,
    default: np.ndarray,
    dimension: int,
    name: str,
) -> np.ndarray:
    """Replicate a scalar or validate one design-space bound.

    A scalar bound is explicitly repeated for every design coordinate. This is scalar replication.
    Supplied vectors must already have the required length.
    """

    values = np.asarray(default if supplied is None else supplied, dtype=float)
    if values.ndim == 0:
        values = np.full(dimension, float(values))
    if values.shape != (dimension,) or np.any(~np.isfinite(values)):
        raise ValueError(f"design-space {name} bound must be a finite scalar or vector")
    return values
