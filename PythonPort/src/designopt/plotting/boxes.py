"""One-, two-, and three-dimensional box visualization.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from designopt.plotting.colors import sso_color


def _box_array(box: object) -> np.ndarray:
    if hasattr(box, "lower") and hasattr(box, "upper"):
        values = np.vstack((box.lower, box.upper))
    else:
        values = np.asarray(box, dtype=float)
    if values.ndim != 2 or values.shape[0] != 2 or np.any(values[0] > values[1]):
        raise ValueError("box must contain ordered lower and upper rows")
    return values


def plot_box(
    axes: Axes,
    box: object,
    *,
    color: str | None = None,
    alpha: float = 0.2,
    line_width: float = 2.0,
    dimensions: tuple[int, ...] | None = None,
    **kwargs: object,
) -> tuple[Artist, ...]:
    """Plot a closed box or a selected one-to-three-dimensional projection."""

    values = _box_array(box)
    selected = (
        tuple(range(min(3, values.shape[1]))) if dimensions is None else dimensions
    )
    if not selected or len(set(selected)) != len(selected) or any(
        index < 0 or index >= values.shape[1] for index in selected
    ):
        raise ValueError("dimensions must contain unique valid box indices")
    values = values[:, selected]
    dimension = values.shape[1]
    selected_color = color or sso_color("candidate")
    style = cast(dict[str, Any], kwargs)
    if dimension == 1:
        line = axes.plot(
            values[:, 0],
            np.zeros(2),
            color=selected_color,
            linewidth=line_width,
            **style,
        )[0]
        return (line,)
    if dimension == 2:
        rectangle = Rectangle(
            values[0],
            *(values[1] - values[0]),
            facecolor=selected_color,
            edgecolor=selected_color,
            linewidth=line_width,
            alpha=alpha,
            **style,
        )
        axes.add_patch(rectangle)
        return (rectangle,)
    if dimension == 3:
        corners = np.array(
            [[x, y, z] for x in values[:, 0] for y in values[:, 1] for z in values[:, 2]]
        )
        edges = [
            (left, right)
            for left in range(8)
            for right in range(left + 1, 8)
            if np.count_nonzero(corners[left] != corners[right]) == 1
        ]
        artists = tuple(
            axes.plot(
                *corners[[left, right]].T,
                color=selected_color,
                linewidth=line_width,
                **style,
            )[0]
            for left, right in edges
        )
        return artists
    raise ValueError("box plotting supports one to three dimensions")


def plot_intervals(
    axes: Axes,
    boxes: Sequence[object] | object,
    *,
    domain: object | None = None,
    labels: Sequence[str] | None = None,
    normalize: bool = False,
    **kwargs: object,
) -> tuple[Artist, ...]:
    """Plot one or more interval boxes as a parallel-coordinate summary."""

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
        artists.extend(
            axes.plot(np.arange(dimension), shown[0], marker="v", label=label, **style)
        )
        artists.extend(axes.plot(np.arange(dimension), shown[1], marker="^", **style))
    tick_labels = labels if single_input and labels is not None else None
    axes.set_xticks(np.arange(dimension), tick_labels)
    return tuple(artists)
