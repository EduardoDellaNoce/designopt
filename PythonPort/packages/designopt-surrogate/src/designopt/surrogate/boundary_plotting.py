"""Surrogate requirement-boundary visualization.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from designopt.surrogate.models import SurrogateModel
from matplotlib.artist import Artist
from matplotlib.axes import Axes


def plot_surrogate_boundary(
    axes: Axes,
    model: SurrogateModel,
    performance_limit: float,
    *,
    measure_index: int = 0,
    fixed_variables: np.ndarray | None = None,
    interpolation_points: int = 100,
    **artist_options: object,
) -> tuple[Artist, ...]:
    """Plot a learned boundary with up to two free design dimensions.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes modified by the plotted markers or contour.
    model : SurrogateModel
        Fitted model whose retained designs define the plotting bounds.
    performance_limit : float
        Predicted measure level to locate.
    measure_index : int, default=0
        Zero-based prediction column used for the boundary.
    fixed_variables : array_like, optional
        One value per design variable. NaN marks a free coordinate; exactly one
        or two coordinates must be free. All coordinates are free when omitted.
    interpolation_points : int, default=100
        Number of grid coordinates along each free dimension; must be at least
        two.
    **artist_options : object
        Keyword properties forwarded to :meth:`Axes.plot` in one dimension or
        :meth:`Axes.contour` in two dimensions.

    Returns
    -------
    tuple of matplotlib.artist.Artist
        Created crossing-marker lines for one free dimension, or the child
        artists of the two-dimensional contour set. The tuple can be empty when
        the requested level is not crossed.

    Notes
    -----
    The method modifies ``axes`` in place and does not extrapolate the grid
    beyond the coordinate-wise extrema of the model's training designs.
    """
    if model.design_samples is None:
        raise RuntimeError("the surrogate has not been fitted")
    if interpolation_points < 2:
        raise ValueError("interpolation_points must be at least two")
    train = model.design_samples
    lower = np.min(train, axis=0)
    upper = np.max(train, axis=0)
    fixed = (
        np.full(train.shape[1], np.nan)
        if fixed_variables is None
        else np.asarray(fixed_variables, dtype=float).reshape(-1)
    )
    if fixed.shape != (train.shape[1],):
        raise ValueError("fixed_variables must match the design dimension")
    free = np.flatnonzero(np.isnan(fixed))
    if not 1 <= free.size <= 2:
        raise ValueError("one or two design variables must remain free")
    intervals = [np.linspace(lower[index], upper[index], interpolation_points) for index in free]
    if free.size == 1:
        complete = np.tile(fixed, (interpolation_points, 1))
        complete[:, free[0]] = intervals[0]
        prediction = model.predict(complete).mean[:, measure_index]
        crossings = np.flatnonzero(np.diff(np.sign(prediction - performance_limit)) != 0)
        crossing_values = intervals[0][crossings]
        options = cast(dict[str, Any], artist_options)
        return tuple(axes.plot(crossing_values, np.zeros(crossings.size), ".", **options))
    first, second = np.meshgrid(intervals[0], intervals[1])
    complete = np.tile(fixed, (first.size, 1))
    complete[:, free[0]] = first.ravel()
    complete[:, free[1]] = second.ravel()
    prediction = model.predict(complete).mean[:, measure_index].reshape(first.shape)
    options = cast(dict[str, Any], artist_options)
    contours = axes.contour(first, second, prediction, levels=[performance_limit], **options)
    return tuple(contours.get_children())
