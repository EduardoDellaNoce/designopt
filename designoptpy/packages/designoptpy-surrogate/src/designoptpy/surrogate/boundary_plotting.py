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

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import LightSource
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from designoptpy.core.plotting.level_sets import marching_tetrahedra
from designoptpy.core.plotting.style import NEUTRAL_COLOR, item_color
from designoptpy.surrogate.model_protocols import (
    RetainedPredictionModel,
    _real_numeric_array,
    _selected_mean,
)

# Default looks of the predicted boundary. A level set is a prediction, not a good or bad
# design, so it takes the neutral dark grey (a line or markers) or the first item color (a
# surface). Caller options replace each default.
_CROSSING_STYLE: dict[str, object] = {
    "linestyle": "none",
    "marker": "o",
    "markersize": 7.0,
    "color": NEUTRAL_COLOR,
    "markerfacecolor": "white",
    "markeredgewidth": 1.6,
    "zorder": 3,
}
_CONTOUR_STYLE: dict[str, object] = {"colors": NEUTRAL_COLOR, "linewidths": 1.8}
_SURFACE_STYLE: dict[str, object] = {
    "facecolors": item_color(0),
    "edgecolor": "none",
    "alpha": 0.35,
    "shade": True,
    "lightsource": LightSource(azdeg=315.0, altdeg=45.0),
}


def _number(value: float) -> str:
    """Return a number with three significant digits for a label, without ``e`` notation.

    Parameters
    ----------
    value : float
        Number to show. NaN and infinity give ``"unavailable"`` and ``"$\\infty$"``.

    Returns
    -------
    str
        Text such as ``"0.466"``, ``"$-12.3$"``, or ``"$2.37 \\times 10^{-5}$"``. Magnitudes
        from 0.001 to below 10 000 (and zero) keep the plain form; others use a power of ten,
        because Python's ``"2.37e-05"`` reads poorly in a figure. The text is mathematical
        text, because the Computer Modern text font has no minus sign.
    """
    if np.isnan(value):
        return "unavailable"
    if np.isinf(value):
        return "$-\\infty$" if value < 0 else "$\\infty$"
    if value == 0.0:
        return "$0$"
    if 1e-3 <= abs(value) < 1e3:
        return f"${value:#.3g}$".replace(".$", "$")
    if 1e3 <= abs(value) < 1e4:
        # Four integer digits, rounded to three significant digits: 1234.5 gives 1230.
        return f"${float(f'{value:.3g}'):.0f}$"
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"${mantissa} \times 10^{{{int(exponent)}}}$"


def _with_defaults(defaults: dict[str, object], options: dict[str, object]) -> dict[str, Any]:
    """Return the caller options on top of the default style of one boundary type.

    Parameters
    ----------
    defaults : dict
        Default Matplotlib properties of the artist.
    options : dict
        Caller properties. Each one replaces its default.

    Returns
    -------
    dict
        Combined properties. A caller property also removes the defaults of its aliases,
        for example ``facecolor`` removes the default ``facecolors``. A caller color
        (``color``, ``colors``, ``cmap``, ``facecolor``, or ``facecolors``) also removes the
        default surface shading, so the caller color is drawn exactly as given;
        ``shade=True`` with ``facecolors`` requests the shading again.

    Notes
    -----
    Matplotlib rejects a property together with its alias, and ``colors`` together with
    ``cmap`` in a contour, so a default steps aside for any caller property of its group.
    """
    groups = (
        {"c", "color", "colors", "cmap", "facecolor", "facecolors", "fc", "shade", "lightsource"},
        {"edgecolor", "edgecolors", "ec"},
        {"linewidth", "linewidths", "lw"},
        {"linestyle", "linestyles", "ls"},
        {"markerfacecolor", "mfc"},
        {"markeredgecolor", "mec"},
        {"markeredgewidth", "mew"},
        {"markersize", "ms"},
    )
    combined = dict(defaults)
    for group in groups:
        given = group & set(options)
        if given and given != {"shade"} and given != {"lightsource"}:
            for key in group:
                combined.pop(key, None)
    combined.update(options)
    return combined


def _oriented_triangles(
    triangles: Sequence[np.ndarray],
    grids: Sequence[np.ndarray],
    values: np.ndarray,
    elevation: float,
    azimuth: float,
) -> np.ndarray:
    """Return isosurface triangles oriented consistently, with the near side facing the camera.

    Parameters
    ----------
    triangles : sequence of ndarray of shape (3, 3)
        Triangles from :func:`~designoptpy.core.plotting.level_sets.marching_tetrahedra`,
        one vertex per row, in the coordinates of ``grids``.
    grids : sequence of three ndarray
        Coordinate arrays of the grid in ``"ij"`` indexing, as given to the extraction.
    values : ndarray
        Field values on the grid, with the shape of each coordinate array.
    elevation, azimuth : float
        Camera angles of the three-dimensional axes, in degrees.

    Returns
    -------
    ndarray of shape (n_triangles, 3, 3)
        The same triangles, some with their vertex order reversed. All normals point to
        the same side of the surface: the side that the camera sees on the half of the
        surface nearer to it. No input gives an empty ``(0, 3, 3)`` array.

    Notes
    -----
    The extraction does not order the vertices of a triangle consistently. A shaded
    surface computes each face brightness from the face normal, which follows the
    vertex order by the right-hand rule, so mixed orders give a speckled surface. The
    function compares each normal with the field gradient at the grid node nearest to
    the triangle centroid and reverses the triangles that point the other way. The
    gradient uses central differences in grid-index units, divided by the grid step; a
    zero step (a constant coordinate) counts as one.

    Pointing toward larger values is outward for a field that grows outward and inward
    for one that grows inward, such as a classifier score that is positive inside. The
    light source would then light the surface from above in one case and from below in
    the other. The function therefore reverses all triangles when the near half of the
    surface faces away from the camera, so the shading never depends on the sign
    convention of the field. Coordinates are divided by the grid extent first, because
    the axes draw each coordinate range at a similar length.
    """
    array = np.asarray(triangles, dtype=float).reshape(-1, 3, 3)
    if array.shape[0] == 0:
        return array
    axes_values = [np.asarray(grid, dtype=float) for grid in grids]
    origins = np.array([grid.flat[0] for grid in axes_values])
    steps = np.array(
        [
            axes_values[0][1, 0, 0] - axes_values[0][0, 0, 0],
            axes_values[1][0, 1, 0] - axes_values[1][0, 0, 0],
            axes_values[2][0, 0, 1] - axes_values[2][0, 0, 0],
        ]
    )
    steps = np.where(steps == 0.0, 1.0, steps)
    gradient = np.stack(np.gradient(values), axis=-1) / steps
    nodes = np.rint((array.mean(axis=1) - origins) / steps).astype(int)
    nodes = np.clip(nodes, 0, np.array(values.shape) - 1)
    local = gradient[nodes[:, 0], nodes[:, 1], nodes[:, 2]]
    normals = np.cross(array[:, 1] - array[:, 0], array[:, 2] - array[:, 0])
    flip = np.einsum("ij,ij->i", normals, local) < 0.0
    array[flip] = array[flip][:, ::-1]
    extent = np.array([np.ptp(grid) for grid in axes_values])
    scaled = array / np.where(extent > 0.0, extent, 1.0)
    camera = _camera_direction(elevation, azimuth)
    depth = scaled.mean(axis=1) @ camera
    near = depth >= np.median(depth)
    facing = np.cross(scaled[:, 1] - scaled[:, 0], scaled[:, 2] - scaled[:, 0]) @ camera
    if np.mean(facing[near]) < 0.0:
        array = array[:, ::-1].copy()
    return array


def _camera_direction(elevation: float, azimuth: float) -> np.ndarray:
    """Return the unit vector from the center of three-dimensional axes to the camera.

    Parameters
    ----------
    elevation, azimuth : float
        Camera angles in degrees, as in :meth:`Axes3D.view_init`.

    Returns
    -------
    ndarray of shape (3,)
        Direction ``(cos e cos a, cos e sin a, sin e)``.
    """
    elevation_radians, azimuth_radians = np.radians(elevation), np.radians(azimuth)
    return np.array(
        [
            np.cos(elevation_radians) * np.cos(azimuth_radians),
            np.cos(elevation_radians) * np.sin(azimuth_radians),
            np.sin(elevation_radians),
        ]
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
        :class:`~mpl_toolkits.mplot3d.art3d.Poly3DCollection` in three. They replace the
        defaults: white circles with a dark grey edge for the crossings, a dark grey line
        of 1.8 points for the contour, and a blue surface, 35 % opaque, shaded by a
        light from the upper left. A caller color also turns off the default shading.
        The crossings default to the legend label ``"predicted crossings of <level>"``
        and the surface to ``"predicted level <level>"``; ``label`` replaces them. A
        contour set has no legend entry in Matplotlib, so a caller names it with a proxy
        line.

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
    domain; explicit domain_bounds select a larger or smaller plotting box. With two free
    coordinates and a drawn contour, the axes limits become the plotting box widened by
    3 % on each side, so that markers on the box faces stay whole. With three free
    coordinates, the axes limits become the plotting box, and each axis gets at most
    four round ticks, so that the tick labels of neighbouring axes do not collide.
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
    figure. The function changes no font or axis label, so the figure keeps the caller's
    style; it uses only the colors of :mod:`designoptpy.core.plotting.style`. The
    boundary is a prediction, so it takes neutral colors and never the green or red of
    good and bad designs.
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
        options = _with_defaults(
            {**_CROSSING_STYLE, "label": f"predicted crossings of {_number(performance_limit)}"},
            artist_options,
        )
        return tuple(
            axes.plot(crossing_values, np.full(crossing_values.size, float(y_value)), **options)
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
        camera_axes = cast(Any, axes)
        faces = _oriented_triangles(
            triangles, grids, prediction, float(camera_axes.elev), float(camera_axes.azim)
        )
        surface_options = _with_defaults(
            {**_SURFACE_STYLE, "label": f"predicted level {_number(performance_limit)}"},
            artist_options,
        )
        if len(faces) == 0:
            # Shading needs at least one face; an empty surface has nothing to shade.
            surface_options.pop("shade", None)
        collection = Poly3DCollection(faces, **surface_options)
        surface_axes = cast(Any, axes)
        surface_axes.add_collection3d(collection)
        surface_axes.set_xlim(float(intervals[0][0]), float(intervals[0][-1]))
        surface_axes.set_ylim(float(intervals[1][0]), float(intervals[1][-1]))
        surface_axes.set_zlim(float(intervals[2][0]), float(intervals[2][-1]))
        # At most four round ticks per axis keep the tick labels of neighbouring axes apart.
        for coordinate_axis in (surface_axes.xaxis, surface_axes.yaxis, surface_axes.zaxis):
            coordinate_axis.set_major_locator(
                MaxNLocator(nbins=3, steps=[1.0, 2.0, 2.5, 5.0, 10.0])
            )
        return (collection,)
    first, second = np.meshgrid(intervals[0], intervals[1])
    complete = np.tile(fixed, (first.size, 1))
    complete[:, free[0]] = first.ravel()
    complete[:, free[1]] = second.ravel()
    prediction = _selected_mean(model, complete, measure_index).reshape(first.shape)
    options = _with_defaults(_CONTOUR_STYLE, artist_options)
    if not np.min(prediction) <= performance_limit <= np.max(prediction):
        return ()
    contours = axes.contour(first, second, prediction, levels=[performance_limit], **options)
    # The contour sets tight limits; a margin of 3 % keeps markers on the box faces whole.
    for set_limits, interval in ((axes.set_xlim, intervals[0]), (axes.set_ylim, intervals[1])):
        # A constant coordinate gets a margin from its magnitude, so the limits differ.
        margin = 0.03 * float(interval[-1] - interval[0]) or 0.03 * max(
            abs(float(interval[0])), 1.0
        )
        set_limits(float(interval[0]) - margin, float(interval[-1]) + margin)
    return (contours,)
