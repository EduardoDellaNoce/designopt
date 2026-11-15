# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Plot predicted requirement boundaries with up to three free design coordinates.

The module predicts on a bounded grid and locates the requested response level.
It uses interpolation for line crossings, contours for planes, and tetrahedral subdivision
for surfaces.

A level set contains points with the same predicted response. In three dimensions, that
set forms an isosurface.
Tetrahedral subdivision splits each grid cell into four-corner solids to interpolate the
surface.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from designoptpy.core.plotting.level_sets import marching_tetrahedra
from designoptpy.surrogate.model_protocols import (
    RetainedPredictionModel,
    _real_numeric_array,
    _selected_mean,
)


def plot_surrogate_boundary(
    axes: Axes,
    model: RetainedPredictionModel,
    performance_limit: float,
    *,
    measure_index: int = 0,
    fixed_variables: np.ndarray | None = None,
    interpolation_points: int = 100,
    isosurface_points: int | None = None,
    y_value: float = 0.0,
    domain_bounds: np.ndarray | None = None,
    **artist_options: object,
) -> tuple[Artist, ...]:
    """Plot a learned boundary with up to three free design dimensions.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes modified by the plotted markers, contour, or surface collection.
        Three free dimensions require three-dimensional axes.
    model : RetainedPredictionModel
        Fitted model whose retained designs define the plotting bounds.
    performance_limit : float
        Finite predicted measure level to locate. Only the three-dimensional route
        checks finiteness. In one or two dimensions, a NaN or infinite level finds no
        crossing and returns the empty result described below.
    measure_index : int, default=0
        Zero-based prediction column used for the boundary.
    fixed_variables : array_like, optional
        One value per design variable. NaN marks a free coordinate; one, two, or
        three coordinates must be free. All coordinates are free when omitted.
    interpolation_points : int, default=100
        Number of grid coordinates along each free dimension of the one- and
        two-coordinate routes; must be at least two. The model predicts
        ``interpolation_points ** k`` designs for ``k`` free coordinates.
    isosurface_points : int or None, default=None
        Number of grid coordinates along each free dimension of the three-coordinate
        route; must be at least two. None (the default) uses ``interpolation_points``,
        so the default surface is unchanged: one million predictions and about
        ``8 * 10**6 * (n_dimensions + 16)`` bytes of grid arrays. Tradeoff: a smaller
        value divides the prediction work by the cube of the resolution ratio and the
        marching-tetrahedra work by about its square, but it places the surface less
        accurately. The isosurface of ``plot_top_down_iteration_progress`` uses 21.
    y_value : float, default=0.0
        Vertical coordinate used for the one-dimensional crossing markers.
    domain_bounds : ndarray of shape (2, n_dimensions), optional
        Finite ordered plotting bounds; defaults to training-data extrema.
    **artist_options : object
        Keyword properties forwarded to :meth:`Axes.plot` in one dimension,
        :meth:`Axes.contour` in two dimensions, or
        :class:`~mpl_toolkits.mplot3d.art3d.Poly3DCollection` in three.

    Returns
    -------
    tuple of matplotlib.artist.Artist
        One free dimension: the crossing-marker line, which has no points when the
        level is not crossed. Two: the contour set, or an empty tuple when the
        sampled prediction does not reach the level. Three: the isosurface
        collection, which has no polygons when the level is not crossed.

    Raises
    ------
    RuntimeError
        If the model has no fitted design samples.
    ValueError
        If interpolation_points, isosurface_points, fixed_variables, or domain_bounds is
        invalid, or if the level is not finite with three free coordinates.
    IndexError
        If measure_index is negative or outside the model prediction columns.

    Notes
    -----
    The method modifies ``axes`` in place. Training extrema define the default
    domain; explicit domain_bounds select a larger or smaller plotting box.
    The function never closes caller-created figures or axes. Exact sampled level points are
    emitted once; a constant-on-level 1-D field emits all sampled nodes. The
    three-dimensional isosurface reuses the package's marching-tetrahedra level-set
    extraction, so no additional dependency is required.

    The first prediction-column index is zero. The grid predictions read only the mean of the
    plotted output and pass ``measure_index`` to the model. A model that provides
    ``predict_mean(design_samples, measure_index)`` skips its uncertainty step and the
    other outputs. Otherwise a model that provides ``predict_selected`` computes only the
    plotted output. Other models predict every output, and the plot keeps the plotted
    column. On every route, a negative or unavailable index raises ``IndexError``.
    An isosurface contains points with the same predicted response.
    Marching tetrahedra splits each grid cell into four-corner solids and interpolates
    edges crossing that response level.
    The caller creates the supplied axes and remains responsible for closing their
    figure.
    """
    if model.design_samples is None:
        raise RuntimeError("the surrogate has not been fitted")
    for name, value in (
        ("interpolation_points", interpolation_points),
        (
            "isosurface_points",
            interpolation_points if isosurface_points is None else isosurface_points,
        ),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError(f"{name} must be at least two")
    train = model.design_samples
    lower = np.min(train, axis=0)
    upper = np.max(train, axis=0)
    if domain_bounds is not None:
        bounds = np.asarray(domain_bounds)
        if (
            np.iscomplexobj(bounds)
            or bounds.shape != (2, train.shape[1])
            or not np.issubdtype(bounds.dtype, np.number)
            or np.any(~np.isfinite(bounds))
            or np.any(bounds[0] > bounds[1])
        ):
            raise ValueError("domain_bounds must contain finite ordered design bounds")
        lower, upper = bounds
    fixed = (
        np.full(train.shape[1], np.nan)
        if fixed_variables is None
        else _real_numeric_array(fixed_variables, "fixed_variables").reshape(-1)
    )
    if fixed.shape != (train.shape[1],) or np.any(np.isinf(fixed)):
        raise ValueError("fixed_variables must match the design dimension")
    free = np.flatnonzero(np.isnan(fixed))
    if not 1 <= free.size <= 3:
        raise ValueError("one, two, or three design variables must remain free")
    points = interpolation_points
    if free.size == 3 and isosurface_points is not None:
        points = isosurface_points
    intervals = [np.linspace(lower[index], upper[index], points) for index in free]
    if free.size == 1:
        complete = np.tile(fixed, (interpolation_points, 1))
        complete[:, free[0]] = intervals[0]
        prediction = _selected_mean(model, complete, measure_index)
        response_scale = max(float(np.max(np.abs(prediction))), abs(performance_limit)) or 1.0
        residual = prediction / response_scale - performance_limit / response_scale
        crossings = np.flatnonzero(
            (residual[:-1] != 0)
            & (residual[1:] != 0)
            & (np.signbit(residual[:-1]) != np.signbit(residual[1:]))
        )
        left = np.abs(residual[crossings])
        right = np.abs(residual[crossings + 1])
        magnitude = np.maximum(left, right)
        left, right = left / magnitude, right / magnitude
        fraction = left / (left + right)
        crossing_values = np.unique(
            np.concatenate(
                (
                    intervals[0][residual == 0],
                    intervals[0][crossings]
                    + fraction * (intervals[0][crossings + 1] - intervals[0][crossings]),
                )
            )
        )
        options = cast(dict[str, Any], artist_options)
        return tuple(
            axes.plot(
                crossing_values, np.full(crossing_values.size, float(y_value)), ".", **options
            )
        )
    if free.size == 3:
        grids = np.meshgrid(*intervals, indexing="ij")
        complete = np.tile(fixed, (grids[0].size, 1))
        for values, index in zip(grids, free, strict=True):
            complete[:, index] = values.ravel()
        prediction = _selected_mean(model, complete, measure_index).reshape(grids[0].shape)
        triangles = marching_tetrahedra(
            grids[0],
            grids[1],
            grids[2],
            prediction,
            float(performance_limit),
        )
        collection = Poly3DCollection(triangles, **cast(dict[str, Any], artist_options))
        surface_axes = cast(Any, axes)
        surface_axes.add_collection3d(collection)
        surface_axes.set_xlim(float(intervals[0][0]), float(intervals[0][-1]))
        surface_axes.set_ylim(float(intervals[1][0]), float(intervals[1][-1]))
        surface_axes.set_zlim(float(intervals[2][0]), float(intervals[2][-1]))
        return (collection,)
    first, second = np.meshgrid(intervals[0], intervals[1])
    complete = np.tile(fixed, (first.size, 1))
    complete[:, free[0]] = first.ravel()
    complete[:, free[1]] = second.ravel()
    prediction = _selected_mean(model, complete, measure_index).reshape(first.shape)
    options = cast(dict[str, Any], artist_options)
    if not np.min(prediction) <= performance_limit <= np.max(prediction):
        return ()
    contours = axes.contour(first, second, prediction, levels=[performance_limit], **options)
    return (contours,)
