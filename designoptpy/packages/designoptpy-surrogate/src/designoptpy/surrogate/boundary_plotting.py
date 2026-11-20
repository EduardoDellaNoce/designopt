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

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import LightSource, to_rgba, to_rgba_array
from matplotlib.contour import ContourSet
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Transform
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D

from designoptpy.core.arrays import FloatArray
from designoptpy.core.plotting.level_sets import marching_tetrahedra
from designoptpy.core.plotting.style import NEUTRAL_COLOR, PHASE_COLOR, item_color
from designoptpy.core.validation import validate_integer
from designoptpy.surrogate.model_protocols import (
    RetainedPredictionModel,
    _real_numeric_array,
    _selected_mean,
)

# Default looks of the predicted boundary. A level set is a computed result, not a good
# or bad design, so it takes the blue of computed results in every dimension: the edge of
# the crossing markers, the contour line, and the surface. Caller options replace each
# default.
_CROSSING_STYLE: dict[str, object] = {
    "linestyle": "none",
    "marker": "o",
    "markersize": 7.0,
    "color": item_color(0),
    "markerfacecolor": "white",
    "markeredgewidth": 1.6,
    "zorder": 3,
}
_CONTOUR_STYLE: dict[str, object] = {"colors": item_color(0), "linewidths": 1.8}
# Fill and edge of a region where a map predicts nothing (outside the queried box): the
# light grey at 55 % opacity. The progress maps and the classifier side maps share it.
_UNPREDICTED_COLOR = (*to_rgba(PHASE_COLOR)[:3], 0.55)
_UNPREDICTED_EDGE = "#8c8c8c"
_SURFACE_STYLE: dict[str, object] = {
    "facecolors": item_color(0),
    "edgecolor": "none",
    "alpha": 0.35,
    "shade": True,
    "lightsource": LightSource(azdeg=315.0, altdeg=45.0),
}


def _contour_legend_line(axes: Axes, contour: ContourSet, label: str) -> Line2D:
    """Add an empty line that carries the legend entry of a contour set.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes of the contour.
    contour : matplotlib.contour.ContourSet
        Drawn contour set with one level.
    label : str
        Legend text.

    Returns
    -------
    matplotlib.lines.Line2D
        The added line. It has no data, so it draws nothing and does not change the axes
        limits, and it copies the drawn color, width, and dash pattern of the contour.

    Notes
    -----
    A Matplotlib legend cannot show a contour set. A line without data, added to the
    axes, is a proxy artist: ``axes.legend()`` or ``figure.legend()`` finds it and draws
    its key like the contour line.
    """
    colors = np.asarray(contour.get_edgecolor(), dtype=np.float64).reshape(-1, 4)
    widths = np.asarray(contour.get_linewidth(), dtype=np.float64).reshape(-1)
    styles = contour.get_linestyle()
    line = Line2D(
        [],
        [],
        color=tuple(colors[0]) if colors.shape[0] else NEUTRAL_COLOR,
        linewidth=float(widths[0]) if widths.size else 1.8,
        linestyle=cast(Any, styles[0] if len(styles) else "solid"),
        label=label,
    )
    axes.add_line(line)
    return line


class _ShadedSurface(Poly3DCollection):  # type: ignore[misc]  # untyped base class
    """Surface collection whose legend key keeps one color, whatever the shading.

    Parameters
    ----------
    faces : ndarray of shape (n_triangles, 3, 3)
        Triangles of the surface.
    **options : object
        Keyword properties of :class:`~mpl_toolkits.mplot3d.art3d.Poly3DCollection`.

    Notes
    -----
    A legend draws a surface key in the first drawn face color, which the shading makes
    depend on the surface shape and the camera. This collection stores the unshaded face
    color at the surface opacity in :attr:`face_color` and a fixed key color near the
    lit mid-tone (75 % brightness, at least 62 % opacity) in :attr:`key_color`; the
    legend handler :class:`_FixedColorKey`, registered for this class only, draws the
    key in it, so the key matches the drawn surface in every figure.
    """

    key_color: tuple[float, float, float, float]
    face_color: tuple[float, float, float, float]
    triangles: np.ndarray

    def __init__(self, faces: np.ndarray, **options: object) -> None:
        """Create the surface and record its key color.

        Parameters
        ----------
        faces : ndarray of shape (n_triangles, 3, 3)
            Triangles of the surface.
        **options : object
            Keyword properties of the collection.

        Returns
        -------
        None
            No return value.
        """
        super().__init__(faces, **cast(dict[str, Any], options))
        # The triangles stay available for the depth test of markers drawn later.
        self.triangles = np.asarray(faces, dtype=float).reshape(-1, 3, 3)
        value = next(
            (options[key] for key in ("facecolors", "facecolor", "fc", "color") if key in options),
            None,
        )
        colors = to_rgba_array(cast(Any, value)) if value is not None else np.zeros((0, 4))
        if colors.shape[0] == 0:
            colors = to_rgba_array(self.get_facecolor())
        rgba = colors[0] if colors.shape[0] else np.array(to_rgba(NEUTRAL_COLOR))
        opacity = self.get_alpha()
        self.face_color = (
            float(rgba[0]),
            float(rgba[1]),
            float(rgba[2]),
            float(rgba[3] if opacity is None else opacity),
        )
        # The key shows the lit mid-tone: the face color at 75 % brightness and at least
        # 62 % opacity, as the key of the shaded surface of the progress view.
        self.key_color = (
            0.75 * self.face_color[0],
            0.75 * self.face_color[1],
            0.75 * self.face_color[2],
            max(self.face_color[3], 0.62),
        )


class _FixedColorKey(HandlerBase):
    """Legend handler that draws a :class:`_ShadedSurface` key in its fixed color."""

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
        """Return one rectangle in the key color of the surface.

        Parameters
        ----------
        legend : matplotlib.legend.Legend
            Legend that draws the key.
        orig_handle : Artist
            The surface (a :class:`_ShadedSurface`).
        xdescent, ydescent, width, height : float
            Key box in display units, as Matplotlib passes it.
        fontsize : float
            Legend font size in points (unused by this key).
        trans : matplotlib.transforms.Transform
            Transform of the key box.

        Returns
        -------
        list of Artist
            One filled rectangle without edge.
        """
        key = Rectangle(
            (-xdescent, -ydescent),
            width,
            height,
            facecolor=cast(_ShadedSurface, orig_handle).key_color,
            edgecolor="none",
            transform=trans,
        )
        return [key]


# The handler serves only the surfaces of this module, so other legends are unchanged.
Legend.update_default_handler_map({_ShadedSurface: _FixedColorKey()})


def _prediction_range_outline(
    axes: Axes, lower: np.ndarray, upper: np.ndarray, label: str
) -> Rectangle:
    """Outline the box where a two-dimensional view predicts, with a legend entry.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two-dimensional axes of the view.
    lower, upper : ndarray of shape (2,)
        Opposite corners of the predicted box.
    label : str
        Legend text of the outline.

    Returns
    -------
    matplotlib.patches.Rectangle
        The thin grey outline, drawn below the data. It does not change the axes limits.

    Notes
    -----
    A boundary ends where the predicted box ends. Without the outline, an end inside
    larger axes limits looks like an open or cut boundary; with it, the reader sees the
    edge of the prediction range.
    """
    outline = Rectangle(
        (float(lower[0]), float(lower[1])),
        float(upper[0] - lower[0]),
        float(upper[1] - lower[1]),
        facecolor="none",
        edgecolor=_UNPREDICTED_EDGE,
        linewidth=0.8,
        zorder=-1,
        label=label,
    )
    axes.add_artist(outline)
    return outline


def _hidden_behind(axis: Axes3D, triangles: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Return which points lie behind a triangulated surface, as the camera sees them.

    Parameters
    ----------
    axis : mpl_toolkits.mplot3d.axes3d.Axes3D
        Three-dimensional axes with their final limits, box aspect, and camera.
    triangles : ndarray of shape (n_triangles, 3, 3)
        Surface triangles in data coordinates.
    points : ndarray of shape (n_points, 3)
        Marker positions in data coordinates.

    Returns
    -------
    ndarray of bool, shape (n_points,)
        True where a surface triangle covers the projected point and lies nearer to the
        camera than the point.

    Notes
    -----
    The axes projection (:meth:`Axes3D.get_proj`) maps each point to two screen
    coordinates and one depth, where a smaller depth is nearer to the camera. A point is
    hidden when its screen position falls inside a projected triangle (barycentric
    coordinates in ``[0, 1]``) and the depth of the triangle there, interpolated with the
    same barycentric weights, is smaller. A plane triangle keeps a depth that is affine
    in the screen coordinates also after the perspective division, so the interpolation
    is exact. The points are tested in blocks of 64 to bound the memory.
    """
    hidden = np.zeros(points.shape[0], dtype=bool)
    if triangles.shape[0] == 0 or points.shape[0] == 0:
        return hidden
    projection = axis.get_proj()
    corners = np.column_stack(
        proj3d.proj_transform(*triangles.reshape(-1, 3).T, projection)
    ).reshape(-1, 3, 3)
    screen = np.column_stack(proj3d.proj_transform(*points.T, projection))
    origin = corners[:, 0, :2]
    first = corners[:, 1, :2] - origin
    second = corners[:, 2, :2] - origin
    determinant = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    usable = np.abs(determinant) > 1e-14
    determinant = np.where(usable, determinant, 1.0)
    tolerance = 1e-6 * (float(np.ptp(corners[..., 2])) or 1.0)
    for start in range(0, points.shape[0], 64):
        block = screen[start : start + 64]
        offset = block[:, None, :2] - origin[None]
        weight_1 = (offset[..., 0] * second[:, 1] - offset[..., 1] * second[:, 0]) / determinant
        weight_2 = (first[:, 0] * offset[..., 1] - first[:, 1] * offset[..., 0]) / determinant
        inside = usable & (weight_1 >= 0.0) & (weight_2 >= 0.0) & (weight_1 + weight_2 <= 1.0)
        depth = (
            corners[:, 0, 2]
            + weight_1 * (corners[:, 1, 2] - corners[:, 0, 2])
            + weight_2 * (corners[:, 2, 2] - corners[:, 0, 2])
        )
        hidden[start : start + 64] = np.any(
            inside & (depth < block[:, None, 2] - tolerance), axis=1
        )
    return hidden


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
    camera: np.ndarray,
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
    camera : ndarray of shape (3,)
        Direction from the box center to the camera in box units (each coordinate
        divided by the grid extent), as from :func:`_camera_toward` or
        :func:`_camera_direction`.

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
    depth = scaled.mean(axis=1) @ camera
    near = depth >= np.median(depth)
    facing = np.cross(scaled[:, 1] - scaled[:, 0], scaled[:, 2] - scaled[:, 0]) @ camera
    if np.mean(facing[near]) < 0.0:
        array = array[:, ::-1].copy()
    return array


def _camera_direction(elevation: float, azimuth: float) -> np.ndarray:
    """Return the unit vector from the center of three-dimensional axes to the camera.

    The formula holds for the default vertical axis (the third coordinate) and a cube
    box; :func:`_camera_toward` reads the direction of any caller axes.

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


def _camera_toward(axes: Axes3D, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Return the direction from the box center to the camera of caller axes, in box units.

    Parameters
    ----------
    axes : mpl_toolkits.mplot3d.axes3d.Axes3D
        Three-dimensional axes with their final limits.
    lower, upper : ndarray of shape (3,)
        Corners of the plotted box in data coordinates.

    Returns
    -------
    ndarray of shape (3,)
        Unit vector; component ``i`` is per unit of coordinate ``i`` divided by its box
        side.

    Notes
    -----
    The axes projection (:meth:`Axes3D.get_proj`) maps a point to screen coordinates and
    a depth, where a smaller depth is nearer to the camera. The function moves a point
    from the box center by 1 % of each box side and reads the change of depth. The
    negative depth gradient points toward the camera. The projection holds the camera
    angles, the vertical axis (``view_init(vertical_axis=...)``), and the box aspect, so
    the direction is right for every camera setting of the caller.
    """
    side = np.where(upper > lower, upper - lower, 1.0)
    probes = 0.5 * (lower + upper) + np.vstack((np.zeros(3), np.diag(0.01 * side)))
    _, _, depth = proj3d.proj_transform(*probes.T, axes.get_proj())
    toward = -(np.asarray(depth[1:]) - depth[0])
    length = float(np.linalg.norm(toward))
    return toward / length if length > 0.0 else np.array([0.0, 0.0, 1.0])


def _prediction_batch_size(value: object) -> int | None:
    """Validate the ``prediction_batch_size`` option of a grid plot.

    Parameters
    ----------
    value : object
        Candidate option value: a positive integer or None.

    Returns
    -------
    int or None
        The value as a built-in ``int``, in ``[1, +inf)``, or None (one call per grid).

    Raises
    ------
    TypeError
        If ``value`` is not None and not an integer, for example ``True`` or ``2.5``.
    ValueError
        If ``value`` is an integer below one.
    """
    return None if value is None else validate_integer(value, "prediction_batch_size", minimum=1)


def _in_row_batches(
    compute: Callable[[FloatArray], FloatArray], rows: FloatArray, batch_size: int | None
) -> FloatArray:
    """Apply a row-wise computation to consecutive batches of rows and join the results.

    Parameters
    ----------
    compute : callable
        Function of one ``(n_batch, n_columns)`` matrix of rows. It returns one result row
        (or one value) per input row and validates its own output, so an invalid batch
        raises before the next call.
    rows : ndarray of shape (n_rows, n_columns)
        Query rows in their order, for example the nodes of a plot grid. At least one row.
    batch_size : int or None
        Largest number of rows per call, at least one. None calls ``compute`` once with
        all rows.

    Returns
    -------
    ndarray
        The results of all calls, joined along axis 0 in row order: row ``i`` of the
        result belongs to row ``i`` of ``rows``.

    Notes
    -----
    Behavior. The function calls ``compute`` on ``rows[0:b]``, ``rows[b:2b]``, and so on,
    with ``b = batch_size``; the last batch holds the remaining rows. A grid of ``n`` rows
    therefore makes ``ceil(n / b)`` calls. Exceptions of ``compute`` propagate, and no
    later batch is computed.

    Theory. Splitting a grid into batches is batching. It bounds the rows, and so the
    working memory, of each model call; the grid arrays and the joined result keep their
    full size. A model that computes each row independently returns the same values for
    every batch size. A model can group the floating-point arithmetic of different row
    counts differently, so other models can differ in the last digits.
    """
    if batch_size is None or rows.shape[0] <= batch_size:
        return compute(rows)
    starts = range(0, rows.shape[0], batch_size)
    return np.concatenate([compute(rows[start : start + batch_size]) for start in starts], axis=0)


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
    prediction_batch_size: int | None = 10_000,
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
    prediction_batch_size : int or None, default=10000
        Largest number of grid designs per model call, a positive integer. The grid is
        predicted in consecutive batches of at most this many rows, in grid order. None
        predicts the whole grid in one call. The option bounds the working memory of each
        call, not the grid arrays. The results agree with one call up to floating-point
        rounding, because a model can group the arithmetic of different row counts
        differently. With the default, the default grids make one call in one and two free
        coordinates (100 and 100**2 designs) and 100 calls in three (100**3 designs).
    **artist_options : object
        Keyword properties forwarded to :meth:`Axes.plot` in one dimension,
        :meth:`Axes.contour` in two dimensions, or
        :class:`~mpl_toolkits.mplot3d.art3d.Poly3DCollection` in three. They replace the
        defaults: white circles with a blue edge for the crossings, a blue line of 1.8
        points for the contour, and a blue surface, 35 % opaque, shaded by a light from
        the upper left. A caller color also turns off the default shading. The crossings
        default to the legend label ``"predicted crossings of f_k = <level>"``, the contour
        and the surface to ``"predicted f_k = <level>"``, with ``k = measure_index + 1``
        as mathematical text; ``label`` replaces them. A contour
        set has no legend entry in Matplotlib, so the function adds an empty line with
        the label and the look of the contour to the axes (a proxy artist); it draws
        nothing and does not change the limits. The legend key of a surface keeps one
        color, the lit mid-tone (the face color at 75 % brightness, at least 62 %
        opaque), so it does not change with the shading or the camera.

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
        invalid, if ``prediction_batch_size`` is below one, or if the level is not finite
        with three free coordinates. Also if a prediction batch does not hold one finite
        value per design.
    TypeError
        If ``prediction_batch_size`` is not None and not an integer.
    IndexError
        If measure_index is negative or outside the model prediction columns.

    Notes
    -----
    The method modifies ``axes`` in place. Training extrema define the default
    domain; explicit domain_bounds select a larger or smaller plotting box. With two free
    coordinates and a drawn contour, the axes limits become the plotting box widened by
    3 % on each side, so that markers on the box faces stay whole, and a thin grey
    outline with a legend entry marks the plotting box (the prediction range), so a
    contour that ends there does not look cut when the caller widens the limits. With three free
    coordinates, the axes limits become the plotting box, and each axis gets at most
    four round ticks, so that the tick labels of neighbouring axes do not collide. The
    shaded side of the surface faces the camera of the axes, read from their projection,
    so a custom vertical axis (``view_init(vertical_axis=...)``) is respected.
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
    Each prediction batch is checked for its row count and finiteness before the next
    batch is predicted, so an invalid batch stops the plot before later model calls.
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
    batch_size = _prediction_batch_size(prediction_batch_size)

    def predict(rows: FloatArray) -> FloatArray:
        """Return the checked mean of the plotted output for each grid row.

        Parameters
        ----------
        rows : ndarray of shape (n_rows, n_dimensions)
            Grid designs.

        Returns
        -------
        ndarray of shape (n_rows,)
            Finite predicted means of output ``measure_index``, from at most
            ``prediction_batch_size`` rows per model call.
        """
        return _in_row_batches(
            lambda batch: _selected_mean(model, batch, measure_index), rows, batch_size
        )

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
    # The legend names the response and its level, such as "$f_{1} = 0.500$".
    # The measure is mathematical text and the "=" plain text, as in the progress legends.
    level_name = f"$f_{{{measure_index + 1}}}$ = {_number(performance_limit)}"
    if not 1 <= free.size <= 3:
        raise ValueError("one, two, or three design variables must remain free")
    points = interpolation_points
    if free.size == 3 and isosurface_points is not None:
        points = isosurface_points
    intervals = [np.linspace(lower[index], upper[index], points) for index in free]
    if free.size == 1:
        complete = np.tile(fixed, (interpolation_points, 1))
        complete[:, free[0]] = intervals[0]
        prediction = predict(complete)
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
            {**_CROSSING_STYLE, "label": f"predicted crossings of {level_name}"},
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
        prediction = predict(complete).reshape(grids[0].shape)
        triangles = marching_tetrahedra(
            grids[0],
            grids[1],
            grids[2],
            prediction,
            float(performance_limit),
        )
        surface_axes = cast(Any, axes)
        surface_axes.set_xlim(float(intervals[0][0]), float(intervals[0][-1]))
        surface_axes.set_ylim(float(intervals[1][0]), float(intervals[1][-1]))
        surface_axes.set_zlim(float(intervals[2][0]), float(intervals[2][-1]))
        corners = np.array([[interval[0], interval[-1]] for interval in intervals])
        faces = _oriented_triangles(
            triangles,
            grids,
            prediction,
            _camera_toward(surface_axes, corners[:, 0], corners[:, 1]),
        )
        surface_options = _with_defaults(
            {**_SURFACE_STYLE, "label": f"predicted {level_name}"},
            artist_options,
        )
        if len(faces) == 0:
            # Shading needs at least one face; an empty surface has nothing to shade.
            surface_options.pop("shade", None)
        collection = _ShadedSurface(faces, **surface_options)
        surface_axes.add_collection3d(collection)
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
    prediction = predict(complete).reshape(first.shape)
    options = _with_defaults(_CONTOUR_STYLE, artist_options)
    # A contour set cannot carry a legend entry, so the label goes to a proxy line.
    label = str(options.pop("label", f"predicted {level_name}"))
    if not np.min(prediction) <= performance_limit <= np.max(prediction):
        return ()
    contours = axes.contour(first, second, prediction, levels=[performance_limit], **options)
    _contour_legend_line(axes, contours, label)
    _prediction_range_outline(
        axes,
        np.array([intervals[0][0], intervals[1][0]]),
        np.array([intervals[0][-1], intervals[1][-1]]),
        "prediction range" + (" (training extrema)" if domain_bounds is None else ""),
    )
    # The contour sets tight limits; a margin of 3 % keeps markers on the box faces whole.
    for set_limits, interval in ((axes.set_xlim, intervals[0]), (axes.set_ylim, intervals[1])):
        # A constant coordinate gets a margin from its magnitude, so the limits differ.
        margin = 0.03 * float(interval[-1] - interval[0]) or 0.03 * max(
            abs(float(interval[0])), 1.0
        )
        set_limits(float(interval[0]) - margin, float(interval[-1]) + margin)
    return (contours,)
