# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Plot convex hulls, circles, ellipses, ellipsoids, and shaded line intervals.

The functions add Matplotlib graphics objects, called artists, to the supplied axes and return
them. They keep the font and sizes of the caller's axes. The hull functions draw the vertices
and facets that the caller supplies; they do not compute a convex hull.

The ellipse and the ellipsoid are images of the unit circle and the unit sphere under an
affine transformation: a scaling by the semi-axis lengths and a rotation (a linear map),
followed by a translation to the center. The sampled parametric points therefore lie exactly
on the requested shape, and the resolution options set only the number of sampled points.

Default colors. Without color options, each shape takes the next color of the axes color
cycle, as a line from ``axes.plot`` does. Under
:func:`designoptpy.core.plotting.style.figure_style`, that cycle holds the item colors, so a
shape does not read as good (green) or bad (red) unless the caller chooses those colors.

- Filled regions are translucent and have an opaque outline in the same color. Data behind a
  region therefore stays visible, and the boundary stays sharp.
- A light cycle color, such as Tol cyan or yellow, is hard to see as a thin line on white. Its
  lines and outlines get a darker shade (:data:`LIGHT_EDGE_SHADE`) that keeps the hue.
- A line or outline in an item color also gets the line style of that color
  (:data:`~designoptpy.core.plotting.style.ITEM_LINESTYLES`: solid, dashed, dash-dotted,
  dotted), so several shapes stay apart without color. A caller ``linestyle`` wins.
- A caller ``facecolor`` or ``edgecolor`` replaces only that part of a region. A caller
  ``color`` (or ``colors`` for a collection) turns off these defaults.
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
from designoptpy.core.plotting.style import (
    ITEM_COLORS,
    ITEM_LINESTYLES,
    darker_color,
    is_light_color,
)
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

_COLOR_OPTION_NAMES = frozenset({"color", "colors"})
"""Option names that set the face and the edge color of an artist together."""


def _next_cycle_color(axes: Axes) -> ColorType:
    """Return the next color of the axes line color cycle and advance the cycle by one.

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
    """Return ``color``, or its :data:`LIGHT_EDGE_SHADE` shade when it is a light color.

    Light means :func:`designoptpy.core.plotting.style.is_light_color` is true.
    """
    if is_light_color(to_hex(color)):
        return darker_color(to_hex(color), LIGHT_EDGE_SHADE)
    return color


def _item_linestyle(color: ColorType) -> LineStyleType:
    """Return the line style of an item color, or ``"-"`` (solid) for any other color.

    The style is the entry of :data:`~designoptpy.core.plotting.style.ITEM_LINESTYLES` at the
    position of ``color`` in :data:`~designoptpy.core.plotting.style.ITEM_COLORS`.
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
    """Return region options with the default colors of the module docstring.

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
        ``face_alpha``, and a missing ``edgecolor`` becomes the default outline. The cycle
        advances only when at least one of the two is missing.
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
        If entries are not nonnegative integers or the facet matrix has another width. A
        fraction or a complex part raises instead of selecting a truncated index.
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
    """Plot the endpoint interval of a one-dimensional convex hull on the line y = 0.

    Each endpoint has a vertical bar marker by default, so the interval bounds stay visible
    where sample markers lie on the same line.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes.
    hull_samples, hull_indices : array_like
        Sample matrix with one column, and hull point indices starting at zero for the first
        point, as a vector or a one-column matrix.
    **line_options : object
        Options forwarded to ``axes.plot``. The defaults are ``marker="|"``,
        ``markersize=14``, ``markeredgewidth=2``, and the default colors of the module
        docstring.

    Returns
    -------
    matplotlib.lines.Line2D
        Created line.

    Raises
    ------
    ValueError
        If samples or integer hull indices are invalid.
    IndexError
        If a hull index is outside the sample rows.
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
        Line-collection properties. Without ``color``, ``colors``, or ``edgecolor``, the
        edges take the default colors of the module docstring. Round ``capstyle`` and
        ``joinstyle`` are the defaults, so that the corners close where two separate edge
        segments meet.

    Returns
    -------
    matplotlib.collections.LineCollection
        Collection added to ``axes``. The view limits are autoscaled.

    Raises
    ------
    ValueError
        If samples or integer hull indices are invalid.
    IndexError
        If a hull index is outside the sample rows.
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
        Collection added to ``axes``. The view limits are autoscaled.

    Raises
    ------
    ValueError
        If samples or integer hull indices are invalid.
    IndexError
        If a hull index is outside the sample rows.

    Notes
    -----
    The default faces are lighter than other regions: opacity 0.15 instead of
    :data:`REGION_FACE_ALPHA`. Front and back facets overlap, so the view shows about twice
    that opacity, and points inside the hull stay visible. Thin facet edges (0.3 points) in a
    darker shade of the cycle color (factor 0.7), at opacity 0.35, show the shape of the hull.
    The edges are solid by default, for every color.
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
    """Plot a circle as a polygon, through :func:`plot_ellipse_2d` with equal semi-axes.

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
        Polygon properties forwarded to :func:`plot_ellipse_2d`.

    Returns
    -------
    matplotlib.patches.Polygon
        Circle patch added to ``axes``.

    Raises
    ------
    TypeError
        If ``number_points`` is not an integer.
    ValueError
        If ``center``, ``radius``, or ``number_points`` is invalid.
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

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes.
    center : array_like
        Two finite center coordinates.
    semi_axes : float or array_like
        Two positive finite semi-axis lengths, along x and y before the rotation. A scalar
        gives a circle of that radius.
    theta : float, default=0.0
        Finite counterclockwise rotation in radians.
    number_points : int, default=1000
        Exact vertex count, at least three, including the coincident first and last points.
    **patch_options : object
        Matplotlib polygon properties. The default colors are those of the module docstring,
        with face opacity :data:`REGION_FACE_ALPHA`. ``fill=False`` draws the outline alone.

    Returns
    -------
    matplotlib.patches.Polygon
        Patch added to ``axes``. The view limits are autoscaled.

    Raises
    ------
    TypeError
        If ``number_points`` is not an integer.
    ValueError
        If ``center``, ``semi_axes``, ``theta``, or ``number_points`` is invalid.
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
    """Plot a rotated ellipsoid as a surface on an N-by-N azimuth and polar angle grid.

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
        Surface properties forwarded to :meth:`Axes3D.plot_surface`. The defaults are opacity
        :data:`ELLIPSOID_ALPHA`, no edge lines, a default
        :class:`matplotlib.colors.LightSource`, and at most :data:`SURFACE_MESH_LIMIT` drawn
        rows and columns (``rcount`` and ``ccount``), sampled evenly from the grid. A caller
        ``rcount`` and ``ccount``, or ``rstride`` and ``cstride``, replace these counts; for
        example ``rcount=number_points`` draws every grid point. A ``facecolors`` array of
        one color per grid face passes to :meth:`Axes3D.plot_surface` unchanged.

    Returns
    -------
    mpl_toolkits.mplot3d.art3d.Poly3DCollection
        Surface returned by Matplotlib.

    Raises
    ------
    TypeError
        If ``number_points`` is not an integer.
    ValueError
        If the geometry, the angles, or ``number_points`` is invalid.

    Notes
    -----
    Without ``color``, :meth:`Axes3D.plot_surface` takes the next color of the axes color
    cycle. The surface is translucent, so points or shapes inside stay visible.

    Without edge lines, shading is the main depth cue: facets that face the light are brighter.
    The default :class:`~matplotlib.colors.LightSource` lights from the upper left at 45
    degrees above the horizon. The built-in light of :meth:`Axes3D.plot_surface` is low (19.5
    degrees), so the top and the bottom of a flat ellipsoid would get almost the same shade,
    and the ellipsoid would look like a flat disc.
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
    """Plot a sphere as a surface, through :func:`plot_ellipsoid_3d` with equal semi-axes.

    Parameters
    ----------
    axes : mpl_toolkits.mplot3d.axes3d.Axes3D
        Destination 3-D axes.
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
        If ``number_points`` is not an integer.
    ValueError
        If ``center``, ``radius``, or ``number_points`` is invalid.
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
    """Build the boundary polygon of the band between a lower and an upper curve.

    Parameters
    ----------
    x, lower, upper : array_like
        Equal-length finite vectors.

    Returns
    -------
    numpy.ndarray of shape (2 * n_points, 2)
        The lower curve forward, then the upper curve in reverse, so that the vertices go
        once around the band. There is no repeated closing vertex; a Matplotlib polygon
        closes the last edge.

    Raises
    ------
    ValueError
        If the coordinate and bound vectors differ in length or contain invalid real values.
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
    """Plot a line and shade a band around it.

    The band spans ``line - lower_difference`` to ``line + upper_difference``.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes.
    x, line, upper_difference, lower_difference : array_like
        Equal-length finite vectors: coordinates, center line, and band widths.
        ``lower_difference=None`` (the default) uses ``upper_difference``, so the band is
        symmetric.
    line_options, region_options : mapping of str to object or None, default=None
        Properties of the line and of the band. None uses the default properties.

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
    The line takes the default colors of the module docstring, unless ``line_options`` sets
    ``color``. Without ``color`` or ``colors`` in ``region_options``, the band takes the
    undarkened line color at opacity :data:`REGION_FACE_ALPHA`, with no outline. The band
    lies behind its line, so several calls on one axes give bands that match their lines.
    Both artists are added to ``axes``, and the view limits are autoscaled.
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
