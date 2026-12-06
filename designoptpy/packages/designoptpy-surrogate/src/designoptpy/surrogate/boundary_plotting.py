# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Plots of a predicted requirement boundary with one, two, or three free design coordinates.

A level set holds the designs at which a predicted response equals a given level, such
as a requirement limit. Its form depends on the count of free coordinates:

- One free coordinate: the level set is a set of points. Linear interpolation between
  neighboring grid nodes with opposite signs of ``prediction - level`` locates them.
- Two: the level set is a curve. A Matplotlib contour draws it.
- Three: the level set is a surface, the isosurface. Marching tetrahedra extracts it:
  the method splits each grid cell into tetrahedra (solids with four corners) and
  interpolates the edges that cross the level.

The plot predicts the model on a regular grid over a box; the other coordinates keep
fixed values. The boundary is accurate only to the grid spacing, and it exists only
inside the box. The model predicts the grid in batches of rows. Batching bounds the
working memory of each model call; the grid arrays and the results keep their full size.

The boundary is a prediction, not a good or bad design, so its default colors never use
the green or red of good and bad designs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import Collection
from matplotlib.colors import LightSource, to_rgba, to_rgba_array
from matplotlib.contour import ContourSet
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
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
# Horizontal distance between the lines of a diagonal hatch, as a fraction of the axes width.
# Every hatched map of the package uses it, so the stripes look alike in a wide plot and in a
# narrow slice panel.
_HATCH_SPACING = 0.025
# Smallest horizontal distance between hatch lines, in inches. In a narrow panel, 2.5 % of the
# width would put the lines so close that the hatch covers markers of the same color.
_MIN_HATCH_DISTANCE = 0.1
# Diagonal hatch lines per inch that Matplotlib draws for each "/" in a hatch pattern.
_HATCH_LINES_PER_INCH = 3.0


def _diagonal_hatch(width_inches: float) -> str:
    """Return the diagonal hatch pattern whose lines lie about 2.5 % of a width apart.

    Matplotlib sets the hatch spacing in inches, by the count of "/" in the pattern. The count
    that comes nearest to :data:`_HATCH_SPACING` times ``width_inches``, but at least
    :data:`_MIN_HATCH_DISTANCE`, is returned.

    Parameters
    ----------
    width_inches : float
        Width of the hatched axes in inches, positive.

    Returns
    -------
    str
        A pattern of one or more "/".
    """
    distance = max(_HATCH_SPACING * width_inches, _MIN_HATCH_DISTANCE)
    count = round(1.0 / (_HATCH_LINES_PER_INCH * distance))
    return "/" * max(1, count)


def _axes_width_inches(axes: Axes) -> float:
    """Return the width of ``axes`` in inches at its current position in the figure."""
    figure = axes.get_figure(root=True)
    width = 1.0 if figure is None else figure.get_figwidth()
    return float(axes.get_position().width * width)


def _fit_hatch_spacing(figure: Figure) -> None:
    """Give every diagonal hatch of ``figure`` the spacing of :func:`_diagonal_hatch`.

    Call it after the layout is final: the spacing follows the width of each axes. Only
    hatches made of "/" change. The legend keys take the pattern of the narrowest axes, so a
    key looks like the hatch of the panels.
    """
    if not figure.axes:
        return
    for axes in figure.axes:
        pattern = _diagonal_hatch(_axes_width_inches(axes))
        artists: list[Collection | Patch] = [*axes.collections, *axes.patches]
        for artist in artists:
            if isinstance(artist, ContourSet):
                hatches = list(artist.hatches)
                if any(hatch and set(hatch) == {"/"} for hatch in hatches):
                    artist.hatches = [
                        pattern if hatch and set(hatch) == {"/"} else hatch for hatch in hatches
                    ]
            else:
                hatch = artist.get_hatch()
                if hatch and set(hatch) == {"/"}:
                    artist.set_hatch(pattern)
    key_pattern = _diagonal_hatch(min(_axes_width_inches(axes) for axes in figure.axes))
    legends = [*figure.legends, *(axes.get_legend() for axes in figure.axes)]
    for legend in legends:
        if legend is None:
            continue
        for key in legend.get_patches():
            hatch = key.get_hatch()
            if hatch and set(hatch) == {"/"}:
                key.set_hatch(key_pattern)


_SURFACE_STYLE: dict[str, object] = {
    "facecolors": item_color(0),
    "edgecolor": "none",
    "alpha": 0.35,
    "shade": True,
    "lightsource": LightSource(azdeg=315.0, altdeg=45.0),
}


def _contour_legend_line(axes: Axes, contour: ContourSet, label: str) -> Line2D:
    """Add an empty line that carries the legend entry of a one-level contour set.

    A Matplotlib legend cannot show a contour set. A line without data (a proxy artist)
    copies the color, width, and dash pattern of the contour; it draws nothing and does not
    change the axes limits.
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

    A legend draws a surface key in the first drawn face color, which the shading makes
    depend on the surface shape and the camera. This collection stores the unshaded face
    color at the surface opacity in ``face_color``, and a fixed key color, the lit
    mid-tone, in ``key_color``. :class:`_FixedColorKey` draws the key in ``key_color``, with
    the outline ``key_edge`` (none by default).

    Parameters
    ----------
    faces : ndarray of shape (n_triangles, 3, 3)
        Triangles of the surface.
    **options : object
        Keyword properties of :class:`~mpl_toolkits.mplot3d.art3d.Poly3DCollection`.
    """

    key_color: tuple[float, float, float, float]
    key_edge: str
    face_color: tuple[float, float, float, float]
    triangles: np.ndarray

    def __init__(self, faces: np.ndarray, **options: object) -> None:
        """Create the surface and record its face and key colors."""
        super().__init__(faces, **cast(dict[str, Any], options))
        # The triangles stay available for the depth test of markers drawn later.
        self.triangles = np.asarray(faces, dtype=float).reshape(-1, 3, 3)
        self.key_edge = "none"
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
        """Return one filled rectangle in the key color of the surface ``orig_handle``."""
        surface = cast(_ShadedSurface, orig_handle)
        key = Rectangle(
            (-xdescent, -ydescent),
            width,
            height,
            facecolor=surface.key_color,
            edgecolor=surface.key_edge,
            linewidth=0.8,
            transform=trans,
        )
        return [key]


# The handler serves only the surfaces of this module, so other legends are unchanged.
Legend.update_default_handler_map({_ShadedSurface: _FixedColorKey()})


def _prediction_range_outline(
    axes: Axes, lower: np.ndarray, upper: np.ndarray, label: str
) -> Rectangle:
    """Outline the box where a two-dimensional view predicts, with a legend entry.

    A boundary ends where the predicted box ends. Without the outline, such an end inside
    wider axes limits looks like a cut boundary.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two-dimensional axes of the view.
    lower, upper : ndarray of shape (2,)
        Opposite corners of the predicted box.
    label : str
        Legend text.

    Returns
    -------
    matplotlib.patches.Rectangle
        Thin grey outline below the data. It does not change the axes limits.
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
        Axes with their final limits, box aspect, and camera.
    triangles : ndarray of shape (n_triangles, 3, 3)
        Surface triangles in data coordinates.
    points : ndarray of shape (n_points, 3)
        Marker positions in data coordinates.

    Returns
    -------
    ndarray of bool, shape (n_points,)
        True where a triangle covers the projected point and is nearer to the camera.

    Notes
    -----
    The axes projection maps a point to two screen coordinates and a depth (smaller is
    nearer). A point is hidden when it falls inside a projected triangle (barycentric
    coordinates in ``[0, 1]``) and the triangle depth there is smaller. The depth of a plane
    triangle stays affine in the screen coordinates after the perspective division, so the
    barycentric interpolation of the depth is exact. Blocks of 64 points bound the memory.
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
    """Return a number as mathematical text with three significant digits.

    Magnitudes from 0.001 to below 10 000, and zero, keep the plain form, such as
    ``"$0.466$"`` or ``"$-12.3$"``. Others use a power of ten, such as
    ``"$2.37 \\times 10^{-5}$"``, because ``"2.37e-05"`` reads poorly in a figure. NaN gives
    ``"unavailable"``, and infinity gives ``"$\\infty$"`` or ``"$-\\infty$"``. The text is
    mathematical text, because the Computer Modern text font has no minus sign.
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

    A caller property removes the defaults of its whole alias group, for example
    ``facecolor`` removes the default ``facecolors``, because Matplotlib rejects a property
    together with its alias, and ``colors`` together with ``cmap``. A caller color
    (``color``, ``colors``, ``cmap``, ``facecolor``, or ``facecolors``) also removes the
    default shading, so the color is drawn as given; ``shade=True`` restores the shading.

    Parameters
    ----------
    defaults : dict
        Default Matplotlib properties of the artist.
    options : dict
        Caller properties.

    Returns
    -------
    dict
        Combined properties.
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
    """Return isosurface triangles with one orientation, the near side facing the camera.

    Parameters
    ----------
    triangles : sequence of ndarray of shape (3, 3)
        Triangles from :func:`~designoptpy.core.plotting.level_sets.marching_tetrahedra`,
        in the coordinates of ``grids``.
    grids : sequence of three ndarray
        Grid coordinate arrays in ``"ij"`` indexing.
    values : ndarray
        Field values on the grid.
    camera : ndarray of shape (3,)
        Direction from the box center to the camera in box units (each coordinate divided
        by the grid extent).

    Returns
    -------
    ndarray of shape (n_triangles, 3, 3)
        The same triangles, some with reversed vertex order. Empty input gives shape
        ``(0, 3, 3)``.

    Notes
    -----
    The extraction does not order the vertices consistently. Shading computes the
    brightness from the face normal, which follows the vertex order, so mixed orders give a
    speckled surface. The function turns each normal toward the field gradient at the grid
    node nearest to the triangle centroid (central differences divided by the grid step; a
    zero step counts as one). The direction of growing values is outward for one field and
    inward for another, so the light would come from above in one case and from below in
    the other. The function therefore reverses all triangles when the near half of the
    surface faces away from the camera. The shading then does not depend on the sign
    convention of the field.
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
    """Return the unit vector from the axes center to the camera.

    The vector is ``(cos e cos a, cos e sin a, sin e)`` for the elevation ``e`` and the
    azimuth ``a``, in degrees as in :meth:`Axes3D.view_init`. The formula holds for the
    default vertical axis and a cube box; :func:`_camera_toward` reads the direction of any
    axes.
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
    """Return the unit direction from the box center to the camera of the axes, in box units.

    The function moves a point from the box center by 1 % of each box side and reads the
    change of projected depth; the negative depth gradient points to the camera. The
    projection holds the camera angles, the vertical axis, and the box aspect, so the
    direction is right for every camera setting.

    Parameters
    ----------
    axes : mpl_toolkits.mplot3d.axes3d.Axes3D
        Axes with their final limits.
    lower, upper : ndarray of shape (3,)
        Corners of the plotted box in data coordinates.

    Returns
    -------
    ndarray of shape (3,)
        Component ``i`` is per unit of coordinate ``i`` divided by its box side.
    """
    side = np.where(upper > lower, upper - lower, 1.0)
    probes = 0.5 * (lower + upper) + np.vstack((np.zeros(3), np.diag(0.01 * side)))
    _, _, depth = proj3d.proj_transform(*probes.T, axes.get_proj())
    toward = -(np.asarray(depth[1:]) - depth[0])
    length = float(np.linalg.norm(toward))
    return toward / length if length > 0.0 else np.array([0.0, 0.0, 1.0])


def _prediction_batch_size(value: object) -> int | None:
    """Return ``prediction_batch_size`` as a positive ``int``, or None.

    Raises
    ------
    TypeError
        If the value is neither None nor an integer, for example ``True`` or ``2.5``.
    ValueError
        If the value is an integer below 1.
    """
    return None if value is None else validate_integer(value, "prediction_batch_size", minimum=1)


def _in_row_batches(
    compute: Callable[[FloatArray], FloatArray], rows: FloatArray, batch_size: int | None
) -> FloatArray:
    """Apply a row-wise computation to consecutive row batches and join the results in order.

    Parameters
    ----------
    compute : callable
        Function of one ``(n_batch, n_columns)`` matrix. It returns one result per row and
        validates it, so an invalid batch raises before the next call.
    rows : ndarray of shape (n_rows, n_columns)
        At least one query row.
    batch_size : int or None
        Largest number of rows per call. None calls ``compute`` once.

    Returns
    -------
    ndarray
        The results joined along axis 0: row ``i`` belongs to row ``i`` of ``rows``.

    Notes
    -----
    A model that computes each row independently gives the same values for every batch
    size. Another model can group its floating-point arithmetic differently for different
    row counts, so its values can differ in the last digits.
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
    """Plot the predicted level set of one output with up to three free design coordinates.

    The module docstring explains the method. The function draws on ``axes`` and never
    closes the figure. It changes no font or axis label.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Target axes. Three free coordinates require three-dimensional axes.
    model : RetainedPredictionModel
        Fitted model. Its training designs set the default box.
    performance_limit : float
        Predicted level to locate. Three free coordinates require a finite level. With one
        or two, a NaN or infinite level finds no crossing and gives the empty result.
    measure_index : int, default=0
        Zero-based prediction column.
    fixed_variables : array_like or None, default=None
        One value per design variable. NaN marks a free coordinate; one, two, or three must
        be free. None frees all coordinates.
    interpolation_points : int, default=100
        Grid nodes per free coordinate for one or two free coordinates, at least 2. The
        model predicts ``interpolation_points ** k`` designs for ``k`` free coordinates.
    isosurface_points : int or None, default=None
        Grid nodes per free coordinate for three free coordinates, at least 2. None uses
        ``interpolation_points``: one million predictions and about
        ``8 * 10**6 * (n_dimensions + 16)`` bytes of grid arrays. Tradeoff: a smaller value
        divides the prediction work by the cube of the resolution ratio and the extraction
        work by about its square, but it places the surface less accurately. The isosurface
        of ``plot_top_down_iteration_progress`` uses 21.
    y_value : float, default=0.0
        Vertical position of the crossing markers for one free coordinate.
    domain_bounds : ndarray of shape (2, n_dimensions) or None, default=None
        Finite ordered box of the grid. None uses the extrema of the training designs.
    prediction_batch_size : int or None, default=10000
        Positive largest number of grid designs per model call. None predicts the whole
        grid in one call. The results agree with one call up to floating-point rounding.
        With the default grids, one and two free coordinates make one call, and three make
        100 calls.
    **artist_options : object
        Properties of :meth:`Axes.plot` (one free coordinate), :meth:`Axes.contour` (two),
        or :class:`~mpl_toolkits.mplot3d.art3d.Poly3DCollection` (three). They replace the
        defaults: white circles with a blue edge, a blue line of 1.8 points, or a blue
        surface at 35 % opacity, lit from the upper left. A caller color also turns off the
        default shading. ``label`` replaces the default legend label, ``"predicted
        crossings of f_k = <level>"`` or ``"predicted f_k = <level>"`` with
        ``k = measure_index + 1``.

    Returns
    -------
    tuple of matplotlib.artist.Artist
        One free coordinate: the marker line, without points when the level is not
        crossed. Two: the contour set, or an empty tuple when the predictions do not reach
        the level. Three: the surface collection, without polygons when the level is not
        crossed.

    Raises
    ------
    RuntimeError
        If the model has no training designs.
    ValueError
        If ``interpolation_points``, ``isosurface_points``, ``fixed_variables``, or
        ``domain_bounds`` is invalid, ``prediction_batch_size`` is below 1, or the level is
        not finite with three free coordinates. If a prediction batch does not hold one
        finite value per design; the plot stops before the next model call.
    TypeError
        If ``prediction_batch_size`` is neither None nor an integer.
    IndexError
        If ``measure_index`` is negative or outside the prediction columns.

    Notes
    -----
    Axes. With one free coordinate, a node exactly on the level is drawn once; a field
    that is constant on the level draws every node. With two free coordinates and a drawn
    contour, the axes limits become the box widened by 3 % per side, so markers on the box
    faces stay whole. A thin grey outline with a legend entry marks the box, and the contour
    gets an empty proxy line for its legend entry. With three free coordinates, the axes
    limits become the box, each axis gets at most four round ticks, and the shaded side of
    the surface faces the camera of the axes, also with a custom vertical axis. The legend
    key of a surface is the face color at 75 % brightness and at least 62 % opacity, so it
    does not change with the shading or the camera.

    Predictions. The grid reads only the mean of the plotted output. A model with
    ``predict_mean(design_samples, measure_index)`` skips its uncertainty and the other
    outputs; a model with ``predict_selected`` computes only the plotted output. Other
    models predict every output.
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
        """Return the checked predicted means of output ``measure_index``, in batches."""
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
