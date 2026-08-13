"""One-, two-, and three-dimensional box visualization.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence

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
) -> tuple[Artist, ...]:
    """Plot a closed box in one, two, or three dimensions."""
    values = _box_array(box)
    dimension = values.shape[1]
    selected_color = color or sso_color("candidate")
    if dimension == 1:
        line = axes.plot(values[:, 0], np.zeros(2), color=selected_color, linewidth=line_width)[0]
        return (line,)
    if dimension == 2:
        rectangle = Rectangle(
            values[0],
            *(values[1] - values[0]),
            facecolor=selected_color,
            edgecolor=selected_color,
            linewidth=line_width,
            alpha=alpha,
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
            axes.plot(*corners[[left, right]].T, color=selected_color, linewidth=line_width)[0]
            for left, right in edges
        )
        return artists
    raise ValueError("box plotting supports one to three dimensions")


def plot_intervals(
    axes: Axes,
    boxes: Sequence[object],
    *,
    labels: Sequence[str] | None = None,
    normalize: bool = False,
) -> tuple[Artist, ...]:
    """Plot interval bounds as a parallel-coordinate summary."""
    if not boxes:
        return ()
    arrays = [_box_array(box) for box in boxes]
    dimension = arrays[0].shape[1]
    if any(item.shape[1] != dimension for item in arrays):
        raise ValueError("all boxes must share the same dimension")
    scale_lower = np.min(np.vstack([item[0] for item in arrays]), axis=0)
    scale_upper = np.max(np.vstack([item[1] for item in arrays]), axis=0)
    scale = np.where(scale_upper > scale_lower, scale_upper - scale_lower, 1.0)
    artists: list[Artist] = []
    for index, values in enumerate(arrays):
        shown = (values - scale_lower) / scale if normalize else values
        label = labels[index] if labels is not None else None
        artists.extend(axes.plot(np.arange(dimension), shown[0], marker="v", label=label))
        artists.extend(axes.plot(np.arange(dimension), shown[1], marker="^"))
    axes.set_xticks(np.arange(dimension))
    return tuple(artists)
