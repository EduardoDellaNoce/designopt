# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Plot convex hulls, circles, ellipses, ellipsoids, and shaded line intervals.

The functions return Matplotlib graphics objects, called artists, attached to the supplied
axes. Resolution controls determine the number of sampled vertices or surface points.
Parametric coordinates and rotation matrices preserve the geometry during plotting.

The functions keep the font and sizes of the caller's axes. Without color options, each
shape takes the next color of the axes color cycle, as a line from ``axes.plot`` does. Under
:func:`designoptpy.core.plotting.style.figure_style`, that cycle holds the item colors, so a
shape does not read as good (green) or bad (red) unless the caller chooses those colors.
Filled regions are translucent and have an opaque outline in the same color. Data behind a
region therefore stays visible, and the boundary stays sharp. A line or outline in an item
color also gets the line style of that color (:data:`ITEM_LINESTYLES`: solid, dashed,
dash-dotted, dotted), so several shapes stay apart without color.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.cbook import normalize_kwargs
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LightSource, to_hex, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.typing import ColorType, LineStyleType
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, IntArray, as_integer_array, as_samples, as_vector
from designoptpy.core.geometry.ellipsoid import ellipsoid_3d
from designoptpy.core.plotting.style import ITEM_COLORS, darker_color, is_light_color
from designoptpy.core.validation import validate_integer

REGION_FACE_ALPHA = 0.25
"""Opacity of the default face of a filled region; its outline stays opaque."""

ELLIPSOID_ALPHA = 0.5
"""Default opacity of an ellipsoid or sphere surface."""

SURFACE_MESH_LIMIT = 60
"""Largest number of drawn rows and columns of an ellipsoid or sphere surface.

Finer drawn facets add no visible detail at figure sizes, but their translucent seams form a
striped (moire) texture.
"""

LIGHT_EDGE_SHADE = 0.75
"""Channel factor of the darker default outline of a light color, such as Tol cyan or yellow.

At 0.75 the darkened cyan stays lighter than Tol blue, so the two remain apart in grayscale.
"""

ITEM_LINESTYLES: tuple[LineStyleType, ...] = ("-", "--", "-.", ":")
"""Line style of each item color, in the order of the item colors of the shared style.

The style is the second cue that tells series apart when color is lost, for example in
grayscale printing or for a color-vision deficiency. Darkened cyan and Tol blue, for example,
are close in grayscale.
"""

_COLOR_OPTION_NAMES = frozenset({"color", "colors"})
"""Option names that set the face and the edge color of an artist together."""


def _next_cycle_color(axes: Axes) -> ColorType:
    """Return the next color of the axes color cycle and advance the cycle by one.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two- or three-dimensional axes whose line color cycle supplies the color.

    Returns
    -------
    matplotlib.typing.ColorType
        Matplotlib color of the next line in ``axes``, as the cycle stores it.

    Notes
    -----
    Matplotlib has no public accessor for the next cycle color of a patch or a collection.
    An empty line takes that color through the public ``axes.plot`` call and is then removed.
    The cycle advances exactly as it does for one plotted line, and the empty line adds no
    data limits.
    """
    (probe,) = axes.plot([], [])
    color: ColorType = probe.get_color()
    probe.remove()
    return color


def _line_color(color: ColorType) -> ColorType:
    """Return a line color that stays visible on white: a light color becomes darker.

    Parameters
    ----------
    color : matplotlib.typing.ColorType
        Series color, usually from the axes color cycle.

    Returns
    -------
    matplotlib.typing.ColorType
        ``color`` itself, or for a light color (see
        :func:`designoptpy.core.plotting.style.is_light_color`) its darker shade with the
        factor :data:`LIGHT_EDGE_SHADE`, which keeps the hue.
    """
    if is_light_color(to_hex(color)):
        return darker_color(to_hex(color), LIGHT_EDGE_SHADE)
    return color


def _item_linestyle(color: ColorType) -> LineStyleType:
    """Return the line style that belongs to an item color.

    Parameters
    ----------
    color : matplotlib.typing.ColorType
        Series color, usually from the axes color cycle.

    Returns
    -------
    str
        The entry of :data:`ITEM_LINESTYLES` at the position of ``color`` in
        :data:`designoptpy.core.plotting.style.ITEM_COLORS`, or ``"-"`` (solid) for any other
        color, such as a color of Matplotlib's default cycle.
    """
    hex_color = to_hex(color).upper()
    for index, item in enumerate(ITEM_COLORS):
        if hex_color == item.upper():
            return ITEM_LINESTYLES[index]
    return "-"


def _region_options(
    axes: Axes,
    options: Mapping[str, object],
    artist: type[Artist],
    *,
    edge_shade: float | None = None,
    edge_alpha: float = 1.0,
    face_alpha: float = REGION_FACE_ALPHA,
    item_linestyle: bool = True,
) -> dict[str, Any]:
    """Return region options with a translucent face and an outline of the same color.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes; its color cycle supplies the default color.
    options : mapping of str to object
        Caller options. Aliases such as ``fc``, ``ec``, and ``lw`` are allowed.
    artist : type of matplotlib.artist.Artist
        Artist class whose aliases normalize the option names.
    edge_shade : float or None, default=None
        Channel factor in ``[0, 1]`` of a darker default outline (see
        :func:`designoptpy.core.plotting.style.darker_color`). None keeps the cycle color,
        except for a light color, which gets the factor :data:`LIGHT_EDGE_SHADE`.
    edge_alpha : float, default=1.0
        Opacity in ``[0, 1]`` of the default outline.
    face_alpha : float, default=REGION_FACE_ALPHA
        Opacity in ``[0, 1]`` of the default face.
    item_linestyle : bool, default=True
        Give the outline the line style of its item color (:func:`_item_linestyle`) unless
        the caller sets ``linestyle``.

    Returns
    -------
    dict[str, Any]
        Options with canonical names. When the caller gives neither ``color`` nor
        ``colors``, a missing ``facecolor`` becomes the cycle color at opacity
        ``face_alpha``, and a missing ``edgecolor`` becomes the default outline.
        A caller ``facecolor`` or ``edgecolor`` replaces only that part.

    Notes
    -----
    A light color, such as Tol cyan or yellow, is hard to see as a thin line on white. Its
    darker shade keeps the outline visible and still reads as the same hue.
    """
    merged: dict[str, Any] = normalize_kwargs(dict(options), artist)
    if _COLOR_OPTION_NAMES & merged.keys() or {"facecolor", "edgecolor"} <= merged.keys():
        return merged
    color = _next_cycle_color(axes)
    edge = _line_color(color) if edge_shade is None else darker_color(to_hex(color), edge_shade)
    merged.setdefault("facecolor", to_rgba(color, face_alpha))
    merged.setdefault("edgecolor", to_rgba(edge, edge_alpha))
    if item_linestyle:
        merged.setdefault("linestyle", _item_linestyle(color))
    return merged


def _indices(value: ArrayLike, dimension: int) -> IntArray:
    """Validate hull indices and return a facet-index matrix of the required width.

    Parameters
    ----------
    value : array_like
        Nonnegative integer point indices. A vector is interpreted as one-column facets.
    dimension : int
        Required number of point indices per facet.

    Returns
    -------
    ndarray of int
        Matrix of shape (n_facets, dimension).

    Raises
    ------
    ValueError
        If entries are not supported integers or the facet matrix has an invalid width.

    Notes
    -----
    Check original values before integer conversion so fractions or complex parts cannot alter
    the selected vertices. Converting a vector to one column preserves one-dimensional endpoints.
    """
    indices = as_integer_array(value, name="hull_indices", minimum=0)
    if indices.ndim == 1:
        indices = indices[:, None]
    if indices.ndim != 2 or indices.shape[1] != dimension:
        raise ValueError("hull indices must have one column per dimension")
    return indices


def plot_convex_hull_1d(
    axes: Axes,
    hull_samples: ArrayLike,
    hull_indices: ArrayLike,
    **line_options: object,
) -> Line2D:
    """Plot the endpoint interval of a one-dimensional convex hull on the supplied axes.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes.
    hull_samples, hull_indices : array_like
        Sample matrix with one column, and hull point indices starting at zero for the first
        point, as a vector or a one-column matrix.
    **line_options : object
        Options forwarded to ``axes.plot``.

    Returns
    -------
    matplotlib.lines.Line2D
        Created line graphics object (Matplotlib artist).

    Raises
    ------
    ValueError
        If samples or integer hull indices are invalid.
    IndexError
        If a hull index is outside the sample rows.

    Notes
    -----
    Place the selected one-dimensional endpoints on y=0. Their x coordinates retain the hull's
    interval. The caller supplies its endpoints; this function does not calculate a convex hull.
    Without ``color``, the line takes the next color of the axes color cycle; a light color
    (Tol cyan or yellow) is darkened so that it stays visible on white. Without ``linestyle``,
    an item color also selects its line style (:data:`ITEM_LINESTYLES`). Each endpoint defaults
    to a vertical bar marker (``"|"``, 14 points tall, edge width 2 points). The bars mark the
    interval bounds also where sample markers lie on the same line.
    """

    samples = as_samples(hull_samples)
    indices = _indices(hull_indices, 1).reshape(-1)
    selected = samples[indices, 0]
    options: dict[str, Any] = {"marker": "|", "markersize": 14.0, "markeredgewidth": 2.0}
    options.update(normalize_kwargs(dict(line_options), Line2D))
    # The plotted line takes its color (and any other cycle property) from one cycle step.
    (line,) = axes.plot(selected, np.zeros(selected.size), **options)
    if "color" not in options:
        if "linestyle" not in options:
            line.set_linestyle(_item_linestyle(line.get_color()))
        line.set_color(_line_color(line.get_color()))
    return line


def plot_convex_hull_2d(
    axes: Axes,
    hull_samples: ArrayLike,
    hull_indices: ArrayLike,
    **collection_options: object,
) -> LineCollection:
    """Plot indexed edges of a two-dimensional convex hull on the supplied axes.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes.
    hull_samples, hull_indices : array_like
        Two-dimensional vertices and two-column edge indices starting at zero for the first
        vertex.
    **collection_options : object
        Line-collection properties.

    Returns
    -------
    matplotlib.collections.LineCollection
        Collection added to ``axes``.

    Raises
    ------
    ValueError
        If samples or integer hull indices are invalid.
    IndexError
        If a hull index is outside the sample rows.

    Notes
    -----
    Gather two vertices per edge and create a line collection. Rendering these supplied facets
    preserves their boundary geometry without recalculating the convex hull. The view limits
    are autoscaled.

    Without ``color``, ``colors``, or ``edgecolor``, the edges take the next color of the axes
    color cycle; a light color (Tol cyan or yellow) is darkened so that it stays visible on
    white, and an item color selects its line style (:data:`ITEM_LINESTYLES`) unless the
    caller sets one. Round caps and joins (``capstyle`` and ``joinstyle``) close the corners where
    two separate edge segments meet.
    """

    samples = as_samples(hull_samples)
    indices = _indices(hull_indices, 2)
    options: dict[str, Any] = {"capstyle": "round", "joinstyle": "round"}
    options.update(normalize_kwargs(dict(collection_options), LineCollection))
    if not (_COLOR_OPTION_NAMES | {"edgecolor"}) & options.keys():
        color = _next_cycle_color(axes)
        options["colors"] = _line_color(color)
        options.setdefault("linestyle", _item_linestyle(color))
    collection = LineCollection(list(samples[indices]), **options)
    axes.add_collection(collection)
    axes.autoscale_view()
    return collection


def plot_convex_hull_3d(
    axes: Axes3D,
    hull_samples: ArrayLike,
    hull_indices: ArrayLike,
    **collection_options: object,
) -> Poly3DCollection:
    """Plot indexed triangular facets of a three-dimensional convex hull on the supplied axes.

    Parameters
    ----------
    axes : Axes3D
        Destination 3-D axes.
    hull_samples, hull_indices : array_like
        Three-dimensional vertices and triangular facet indices starting at zero for the
        first vertex.
    **collection_options : object
        Surface-collection properties.

    Returns
    -------
    Poly3DCollection
        Collection added to ``axes``.

    Raises
    ------
    ValueError
        If samples or integer hull indices are invalid.
    IndexError
        If a hull index is outside the sample rows.

    Notes
    -----
    Gather three vertices per supplied facet. A polygon collection draws those triangles;
    this function does not calculate hull facets from the points. The view limits are
    autoscaled.

    Without ``color`` or ``colors``, the facets take the next color of the axes color cycle at
    opacity 0.15. Front and back facets overlap, so the view shows about twice that opacity;
    points inside the hull stay visible. Thin facet edges (0.3 points) in a
    darker shade of that color, at opacity 0.35, show the shape of the hull. A caller
    ``facecolor`` or ``edgecolor`` replaces only that part.
    """

    samples = as_samples(hull_samples)
    indices = _indices(hull_indices, 3)
    options = _region_options(
        axes,
        collection_options,
        Poly3DCollection,
        edge_shade=0.7,
        edge_alpha=0.35,
        face_alpha=0.15,
        item_linestyle=False,
    )
    options.setdefault("linewidth", 0.3)
    collection = Poly3DCollection(list(samples[indices]), **options)
    axes.add_collection3d(collection)
    axes.auto_scale_xyz(samples[:, 0], samples[:, 1], samples[:, 2])
    return collection


def plot_circle_2d(
    axes: Axes,
    center: ArrayLike,
    radius: float,
    *,
    number_points: int = 1_000,
    **patch_options: object,
) -> Polygon:
    """Plot a circle using the requested number of sampled vertices.

    Equal semi-axis lengths specialize the ellipse parameterization to a circle.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes.
    center : array_like
        Two finite x/y center coordinates.
    radius : float
        Positive finite radius.
    number_points : int, default=1000
        Polygon vertex count, at least three, including the repeated closing point.
    **patch_options : object
        Polygon properties forwarded to :func:`plot_ellipse_2d`, which also states the default
        colors.

    Returns
    -------
    matplotlib.patches.Polygon
        Circle patch added to ``axes``.

    Raises
    ------
    TypeError
        If number_points is not an integer.
    ValueError
        If center, radius, or point count is invalid.
    """

    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")
    options = cast(dict[str, Any], patch_options)
    return plot_ellipse_2d(
        axes,
        center,
        radius,
        0.0,
        number_points=number_points,
        **options,
    )


def plot_ellipse_2d(
    axes: Axes,
    center: ArrayLike,
    semi_axes: ArrayLike,
    theta: float = 0.0,
    *,
    number_points: int = 1_000,
    **patch_options: object,
) -> Polygon:
    """Plot a counterclockwise-rotated ellipse as a polygon on the supplied axes.

    Rotate parametric semi-axis coordinates around the center. The requested point count
    includes the repeated closing endpoint.

    Scaling unit-circle coordinates, rotating them, and adding the center forms an affine
    transformation: a linear map followed by translation. This map creates the ellipse without
    changing the meaning of its semi-axis lengths.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes.
    center : array_like
        Two finite center coordinates.
    semi_axes : float or array_like
        Positive scalar radius or two positive semi-axis lengths.
    theta : float, default=0.0
        Counterclockwise rotation in radians.
    number_points : int, default=1000
        Exact generated vertex count, including coincident first/last points.
    **patch_options : object
        Matplotlib polygon properties.

    Returns
    -------
    matplotlib.patches.Polygon
        Created patch already added to ``axes``.

    Raises
    ------
    TypeError
        If number_points is not an integer.
    ValueError
        If center, semi_axes, theta, or point count is invalid.

    Notes
    -----
    A scalar ``semi_axes`` value creates a circle.

    Without ``color``, the polygon takes the next color of the axes color cycle: a translucent
    face (opacity 0.25) and an opaque outline. A light cycle color, such as Tol cyan or yellow,
    gets a darker outline (:data:`LIGHT_EDGE_SHADE`) that stays visible on white. The
    outline of an item color has the line style of that color (:data:`ITEM_LINESTYLES`)
    unless the caller sets ``linestyle``. A caller ``facecolor`` or ``edgecolor`` replaces only
    that part; ``fill=False`` draws the outline alone.
    """

    center_value = as_vector(center, name="center", size=2)
    raw_axes = np.asarray(semi_axes)
    axes_value = (
        np.full(2, float(raw_axes), dtype=np.float64)
        if raw_axes.ndim == 0
        else as_vector(semi_axes, name="semi_axes", size=2)
    )
    if np.any(~np.isfinite(axes_value)):
        raise ValueError("semi_axes must be finite")
    count = validate_integer(number_points, "number_points", minimum=3)
    if np.any(axes_value <= 0) or not np.isfinite(theta):
        raise ValueError("semi axes must be positive and theta finite")
    angle = np.linspace(0.0, 2.0 * np.pi, count)
    local = np.column_stack((axes_value[0] * np.cos(angle), axes_value[1] * np.sin(angle)))
    cosine, sine = np.cos(theta), np.sin(theta)
    rotation = np.asarray([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    points = local @ rotation.T + center_value
    # The generated endpoints coincide.
    # Use ``closed=False`` to prevent Matplotlib from adding another closing point.
    patch = Polygon(points, closed=False, **_region_options(axes, patch_options, Polygon))
    axes.add_patch(patch)
    axes.autoscale_view()
    return patch


def plot_ellipsoid_3d(
    axes: Axes3D,
    center: ArrayLike,
    semi_axes: ArrayLike,
    angle_x: float = 0.0,
    angle_y: float = 0.0,
    angle_z: float = 0.0,
    *,
    number_points: int = 100,
    **surface_options: object,
) -> Poly3DCollection:
    """Plot a rotated ellipsoid using an ``N``-by-``N`` angular grid.

    Scale spherical coordinates by the semi-axes, then apply the rotation and center
    translation.

    Scaling, rotating, and translating sphere coordinates forms an affine transformation. A
    linear map followed by translation sends the unit sphere to the requested ellipsoid.

    Parameters
    ----------
    axes : mpl_toolkits.mplot3d.axes3d.Axes3D
        Destination 3-D axes.
    center : array_like
        Three finite center coordinates.
    semi_axes : float or array_like
        Positive scalar radius or three positive semi-axis lengths.
    angle_x, angle_y, angle_z : float, default=0.0
        Finite rotation angles in radians about the x, y, and z axes, applied as
        ``Rz @ Ry @ Rx``. They are the ``alpha``, ``beta``, and ``gamma`` of
        :func:`designoptpy.core.geometry.ellipsoid_3d`. The names leave ``alpha`` free for the
        surface opacity, as for every Matplotlib artist.
    number_points : int, default=100
        Exact azimuth and polar grid size, at least two.
    **surface_options : object
        Surface properties forwarded to :meth:`Axes3D.plot_surface`.

    Returns
    -------
    mpl_toolkits.mplot3d.art3d.Poly3DCollection
        Surface graphics object returned by Matplotlib.

    Raises
    ------
    TypeError
        If number_points is not an integer.
    ValueError
        If geometry, angles, or point count is invalid.

    Notes
    -----
    Without ``color``, the surface takes the next color of the axes color cycle, as
    :meth:`Axes3D.plot_surface` chooses it. The surface defaults to opacity
    :data:`ELLIPSOID_ALPHA` (0.5), like the translucent two-dimensional regions, so points or
    shapes inside stay visible. It has no edge lines. The default ``lightsource`` is
    :class:`matplotlib.colors.LightSource` with its own defaults: light from the upper left
    (azimuth 315 degrees) at 45 degrees above the horizon. Facets that face the light are
    brighter and facets that face away are darker; this shading is the main depth cue of a
    surface without edge lines. The light of :meth:`Axes3D.plot_surface` itself is low (19.5
    degrees), so the top and the bottom of a flat ellipsoid get almost the same shade, and
    the ellipsoid looks like a flat disc. The drawn mesh has at most
    :data:`SURFACE_MESH_LIMIT` (60) rows and columns (``rcount`` and ``ccount``), sampled evenly
    from the ``number_points`` grid; a smaller grid is drawn completely. Neighboring translucent
    facets leave thin light seams, and facets smaller than a few pixels turn these seams into a
    striped (moire) texture and dark specks at the poles. A caller
    ``rcount`` and ``ccount``, or ``rstride`` and ``cstride``, replace these counts; for
    example ``rcount=number_points`` draws every grid point. A ``facecolors`` array of one
    color per grid face passes to :meth:`Axes3D.plot_surface` unchanged.
    """

    count = validate_integer(number_points, "number_points", minimum=2)
    raw_axes = np.asarray(semi_axes)
    axes_value = np.full(3, float(raw_axes), dtype=np.float64) if raw_axes.ndim == 0 else semi_axes
    geometry = ellipsoid_3d(center, axes_value, angle_x, angle_y, angle_z)
    azimuth = np.linspace(0.0, 2 * np.pi, count)
    polar = np.linspace(0.0, np.pi, count)
    polar_grid, azimuth_grid = np.meshgrid(polar, azimuth)
    unit = np.stack(
        (
            np.sin(polar_grid) * np.cos(azimuth_grid),
            np.sin(polar_grid) * np.sin(azimuth_grid),
            np.cos(polar_grid),
        ),
        axis=-1,
    )
    points: FloatArray = unit @ np.diag(geometry.semi_axes) @ geometry.rotation.T
    points += geometry.center
    caller = dict(surface_options)
    # plot_surface reads the per-face color array ``facecolors`` itself; collection alias
    # normalization would rename it to the single-color ``facecolor``.
    face_colors = caller.pop("facecolors", None)
    # Light from the upper left at 45 degrees (the LightSource default) shades the top and the
    # bottom of a flat ellipsoid differently, so its thickness shows.
    options: dict[str, Any] = {
        "alpha": ELLIPSOID_ALPHA,
        "linewidth": 0.0,
        "edgecolor": "none",
        "lightsource": LightSource(),
    }
    options.update(normalize_kwargs(caller, Poly3DCollection))
    if face_colors is not None:
        options["facecolors"] = face_colors
    if not {"rstride", "cstride"} & options.keys():
        # Matplotlib accepts either strides or counts. A count below the grid size samples
        # the grid lines evenly and keeps both ends.
        options.setdefault("rcount", min(count, SURFACE_MESH_LIMIT))
        options.setdefault("ccount", min(count, SURFACE_MESH_LIMIT))
    return axes.plot_surface(points[..., 0], points[..., 1], points[..., 2], **options)


def plot_sphere_3d(
    axes: Axes3D,
    center: ArrayLike,
    radius: float,
    *,
    number_points: int = 100,
    **surface_options: object,
) -> Poly3DCollection:
    """Plot a sphere as a Matplotlib three-dimensional surface.

    Equal ellipsoid semi-axes produce a spherical angular grid.

    Parameters
    ----------
    axes : mpl_toolkits.mplot3d.axes3d.Axes3D
        Three-dimensional destination axes modified in place.
    center : array_like
        Finite three-value sphere center.
    radius : float
        Positive finite sphere radius.
    number_points : int, default=100
        Exact azimuth and polar grid size, at least two.
    **surface_options : object
        Options forwarded to :func:`plot_ellipsoid_3d`.

    Returns
    -------
    mpl_toolkits.mplot3d.art3d.Poly3DCollection
        Matplotlib surface graphics object.

    Raises
    ------
    TypeError
        If number_points is not an integer.
    ValueError
        If center, radius, or point count is invalid.

    Notes
    -----
    This convenience wrapper passes three equal semi-axes to :func:`plot_ellipsoid_3d`;
    resolution and surface options are unchanged.
    """

    options = cast(dict[str, Any], surface_options)
    return plot_ellipsoid_3d(
        axes,
        center,
        np.full(3, radius, dtype=np.float64),
        number_points=number_points,
        **options,
    )


def shaded_region_polygon(
    x: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
) -> FloatArray:
    """Build boundary vertices from the lower and upper interval bounds along a line.

    Traverse the lower bound forward and the upper bound backward to form the boundary.

    Parameters
    ----------
    x, lower, upper : array_like
        Equal-length finite vectors.

    Returns
    -------
    numpy.ndarray
        ``(2 * n_points, 2)`` vertices: lower curve forward followed by upper curve in
        reverse.

    Raises
    ------
    ValueError
        If the coordinate and bound vectors differ in length or contain invalid real values.

    Notes
    -----
    Opposite traversal directions connect both bounds around the shaded interval. The returned
    vertices omit a repeated closing endpoint; a Matplotlib polygon closes the final edge.
    """

    x_values = as_vector(x, name="x")
    lower_values = as_vector(lower, name="lower", size=x_values.size)
    upper_values = as_vector(upper, name="upper", size=x_values.size)
    return np.column_stack(
        (
            np.concatenate((x_values, x_values[::-1])),
            np.concatenate((lower_values, upper_values[::-1])),
        )
    )


def plot_line_with_shaded_region(
    axes: Axes,
    x: ArrayLike,
    line: ArrayLike,
    upper_difference: ArrayLike,
    lower_difference: ArrayLike | None = None,
    *,
    line_options: Mapping[str, object] | None = None,
    region_options: Mapping[str, object] | None = None,
) -> tuple[Line2D, PolyCollection]:
    """Plot a line and shade its upper and lower difference bounds.

    The boundary polygon joins forward lower values with reversed upper values.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes.
    x, line, upper_difference, lower_difference : array_like
        Equal-length finite vectors: coordinates, center line, and difference bands.
        ``lower_difference`` defaults to ``upper_difference``.
    line_options, region_options : mapping of str to object, optional
        Properties for the line and filled collection. None uses the default properties.

    Returns
    -------
    line_artist : matplotlib.lines.Line2D
        Center-line graphics object.
    region : matplotlib.collections.PolyCollection
        Shaded-band collection.

    Raises
    ------
    ValueError
        If coordinate, line, or difference vectors have invalid lengths or real values.

    Notes
    -----
    The band spans ``line - lower_difference`` to ``line + upper_difference``. When
    ``lower_difference`` is omitted, the band is symmetric. Unless ``line_options`` sets a
    color, the line and the band take the next color of the axes color cycle; a light line
    color (Tol cyan or yellow) is darkened so that it stays visible on white, and an item color
    selects the line style of the line (:data:`ITEM_LINESTYLES`) unless ``line_options`` sets
    one. Without ``color``
    or ``colors`` in ``region_options``, the band has that color at opacity 0.25, with no
    outline.
    The band lies behind its line. Several calls on one axes therefore give bands that match
    their lines. Both artists are added to ``axes``, and the view limits are autoscaled.
    """

    x_values = as_vector(x, name="x")
    y_values = as_vector(line, name="line", size=x_values.size)
    upper_delta = as_vector(upper_difference, name="upper_difference", size=x_values.size)
    lower_delta = (
        upper_delta
        if lower_difference is None
        else as_vector(lower_difference, name="lower_difference", size=x_values.size)
    )
    polygon = shaded_region_polygon(x_values, y_values - lower_delta, y_values + upper_delta)
    # Matplotlib combines typed plot keywords with open-ended artist properties.
    # Keep its heterogeneous keyword boundary separate from the public mapping type.
    line_properties: dict[str, Any] = normalize_kwargs(dict(line_options or {}), Line2D)
    region_properties: dict[str, Any] = normalize_kwargs(dict(region_options or {}), PolyCollection)
    # Build the band first: Matplotlib checks its options here, before anything is drawn.
    region = PolyCollection([polygon], **region_properties)
    # The plotted line takes its color (and any other cycle property) from one cycle step.
    (line_artist,) = axes.plot(x_values, y_values, **line_properties)
    series_color = line_artist.get_color()
    if "color" not in line_properties:
        if "linestyle" not in line_properties:
            line_artist.set_linestyle(_item_linestyle(series_color))
        line_artist.set_color(_line_color(series_color))
    if not _COLOR_OPTION_NAMES & region_properties.keys():
        if "facecolor" not in region_properties:
            region.set_facecolor(to_rgba(series_color, REGION_FACE_ALPHA))
        if "linewidth" not in region_properties:
            region.set_linewidth(0.0)
    if "zorder" not in region_properties:
        region.set_zorder(line_artist.get_zorder() - 0.5)
    axes.add_collection(region)
    axes.autoscale_view()
    return line_artist, region
