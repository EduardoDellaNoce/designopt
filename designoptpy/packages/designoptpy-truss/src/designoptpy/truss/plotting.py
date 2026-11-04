# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Plot truss geometry, deformation, and element responses with Matplotlib.

The functions create element line collections and optional endpoint markers on supplied
axes. They map areas to line widths and scalar responses to colors. Each function validates
its inputs and builds its line collections before it adds anything to the axes. An invalid
input therefore leaves the caller's axes unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.markers import MarkerStyle
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, IntArray, as_float_array, as_samples
from designoptpy.truss.analysis import _validate_connectivity

type ArtistOptions = Mapping[str, object]
type TrussLineCollection = LineCollection | Line3DCollection
type MarkerPlan = tuple[IntArray, dict[str, Any]] | None

_TOL_BLUE = (68.0 / 255.0, 119.0 / 255.0, 170.0 / 255.0)
# Line-style aliases accepted for familiarity with Matplotlib's plot(), mapped to the
# collection and marker option names that these functions use.
_OPTION_ALIASES = {
    "color": "colors",
    "linewidth": "linewidths",
    "lw": "linewidths",
    "linestyle": "linestyles",
    "ls": "linestyles",
    "ms": "markersize",
    "mfc": "markerfacecolor",
    "mec": "markeredgecolor",
    "mew": "markeredgewidth",
}
_MARKER_OPTION_NAMES = frozenset(
    {"marker", "markersize", "markerfacecolor", "markeredgecolor", "markeredgewidth", "markevery"}
)


def plot_truss_deformation(
    axes: Axes,
    node_positions: ArrayLike,
    connectivity: ArrayLike,
    *,
    node_displacements: ArrayLike | None = None,
    cross_section_areas: ArrayLike = 1.0,
    deformation_scale: float = 1.0,
    minimum_linewidth: float | None = None,
    maximum_linewidth: float = 1.0,
    truss_options: ArtistOptions | None = None,
    undeformed_options: ArtistOptions | None = None,
    deformed_options: ArtistOptions | None = None,
    show_bar_numbers: bool = False,
    bar_number_options: ArtistOptions | None = None,
) -> tuple[TrussLineCollection, TrussLineCollection | None]:
    """Plot an undeformed truss and its optionally scaled deformed geometry.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two- or three-dimensional destination matching the node coordinates.
    node_positions : array_like of shape (n_nodes, 2 or 3)
        Undeformed finite node coordinates.
    connectivity : array_like of shape (n_elements, 2)
        Node pairs using indices starting at zero for the first node.
    node_displacements : array_like, optional
        Displacements matching ``node_positions``. Omission plots no deformed copy.
    cross_section_areas : array_like, default=1.0
        Finite nonnegative scalar or one value per element used for linewidth scaling.
    deformation_scale : float, default=1.0
        Finite multiplier applied to displacements.
    minimum_linewidth : float or None, default=None
        Finite nonnegative width, in points, of the smallest area. None or NaN maps zero area
        to zero width.
    maximum_linewidth : float, default=1.0
        Finite nonnegative width, in points, of the largest area.
    truss_options, undeformed_options, deformed_options : mapping, optional
        Shared and geometry-specific collection/marker options.
    show_bar_numbers : bool, default=False
        Label one-based element indices at undeformed midpoints.
    bar_number_options : mapping, optional
        Keyword arguments forwarded to ``axes.text``.

    Returns
    -------
    undeformed : LineCollection or Line3DCollection
        Undeformed element collection.
    deformed : LineCollection, Line3DCollection, or None
        Deformed collection when displacements were supplied.

    Raises
    ------
    ValueError
        If geometry, display options, or scaled displaced coordinates are invalid or not
        finite. These checks run before anything is added to ``axes``.

    Notes
    -----
    Deformed coordinates are the undeformed coordinates plus scaled nodal displacements.
    Display scaling magnifies motion for inspection; it does not change the solved response.

    ``cross_section_areas`` may be scalar or contain one value per element. With no
    ``minimum_linewidth``, widths are scaled from an area/width origin of zero to the largest
    area and ``maximum_linewidth``. Supplying a minimum instead maps the smallest element area
    to that width. Equal areas always use ``maximum_linewidth``.

    ``truss_options`` contains shared Matplotlib collection properties; undeformed and deformed
    options override them independently. Line-style aliases such as ``color``, ``lw``, and
    ``ls`` are accepted. Marker properties (``marker``, ``markersize``, ``markevery``, and
    their aliases) draw endpoint markers as companion scatter objects; ``markevery`` accepts a
    positive stride, an endpoint mask, or endpoint indices. The returned objects are the line
    collections.
    """
    scale = float(deformation_scale)
    if not np.isfinite(scale):
        raise ValueError("deformation_scale must be finite")
    positions, indices = _geometry(node_positions, connectivity)
    _validate_axes_dimension(axes, positions.shape[1])
    linewidths = _line_widths(
        cross_section_areas,
        len(indices),
        minimum_linewidth=minimum_linewidth,
        maximum_linewidth=maximum_linewidth,
    )
    shapes = [(positions, "-", undeformed_options)]
    if node_displacements is not None:
        displacement = as_samples(node_displacements, name="node_displacements")
        if displacement.shape != positions.shape:
            raise ValueError("node_displacements must match node_positions")
        with np.errstate(over="ignore", invalid="ignore"):
            displaced = positions + scale * displacement
        if not np.all(np.isfinite(displaced)):
            raise ValueError("deformation_scale and node_displacements exceed the display range")
        shapes.append((displaced, ":", deformed_options))

    shared = _merge_options({"colors": _TOL_BLUE, "marker": "o"}, truss_options)
    layers = []
    for coordinates, linestyle, specific_options in shapes:
        options = _merge_options(shared, {"linestyles": linestyle}, specific_options)
        options.setdefault("linewidths", linewidths)
        segments = coordinates[indices]
        layers.append((segments, *_build_layer(segments, options)))

    for segments, collection, markers in layers:
        _draw_layer(axes, segments, collection, markers)
    if show_bar_numbers:
        _add_bar_numbers(axes, layers[0][0], bar_number_options)
    _autoscale(axes, np.vstack([coordinates for coordinates, _, _ in shapes]))
    return layers[0][1], layers[1][1] if len(layers) > 1 else None


def plot_truss_element_response(
    axes: Axes,
    node_positions: ArrayLike,
    connectivity: ArrayLike,
    element_response: ArrayLike,
    *,
    cross_section_areas: ArrayLike = 1.0,
    minimum_linewidth: float | None = None,
    maximum_linewidth: float = 1.0,
    plot_options: ArtistOptions | None = None,
    show_colorbar: bool = True,
    **collection_options: object,
) -> TrussLineCollection:
    """Color two- or three-dimensional truss elements by scalar response.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two- or three-dimensional destination.
    node_positions, connectivity : array_like
        Finite node coordinates and element node pairs starting at index zero for the first
        node.
    element_response : array_like
        One finite scalar per element used for mapping values onto a color scale.
    cross_section_areas : array_like, default=1.0
        Finite nonnegative scalar or per-element values used for linewidths.
    minimum_linewidth : float or None, default=None
        Finite nonnegative width, in points, of the smallest area. None or NaN maps zero area
        to zero width.
    maximum_linewidth : float, default=1.0
        Finite nonnegative width, in points, of the largest area.
    plot_options : mapping, optional
        Dictionary-like Matplotlib line-group and marker options.
    show_colorbar : bool, default=True
        Add a colorbar for the response scale.
    **collection_options : object
        Direct options taking precedence over ``plot_options``.

    Returns
    -------
    LineCollection or Line3DCollection
        Response-colored collection added to ``axes``.

    Raises
    ------
    ValueError
        If geometry, responses, axes dimension, or display-option values are invalid. These
        checks run before anything is added to ``axes``.

    Notes
    -----
    By default, scale response values between the observed minimum and maximum to choose colors.
    Equal responses use a narrow color range around that value to avoid a zero-width scale.
    Endpoint markers use the same response scale as their elements.

    ``plot_options`` and direct keyword options accept the same names and aliases as
    :func:`plot_truss_deformation`; direct options take precedence. A linewidth option
    overrides area scaling.
    """
    positions, indices = _geometry(node_positions, connectivity)
    _validate_axes_dimension(axes, positions.shape[1])
    response = as_float_array(element_response, name="element_response").reshape(-1)
    if response.size != len(indices) or np.any(~np.isfinite(response)):
        raise ValueError("element_response must be finite with one value per element")
    linewidths = _line_widths(
        cross_section_areas,
        len(indices),
        minimum_linewidth=minimum_linewidth,
        maximum_linewidth=maximum_linewidth,
    )
    options = _merge_options({"marker": "o"}, plot_options, collection_options)
    options.setdefault("linewidths", linewidths)
    lower, upper = float(np.min(response)), float(np.max(response))
    if lower == upper:
        delta = np.finfo(np.float64).eps * max(1.0, abs(lower))
        lower, upper = lower - delta, upper + delta
    options.setdefault("norm", Normalize(lower, upper))
    segments = positions[indices]
    collection, markers = _build_layer(segments, options, scalar_values=response)

    _draw_layer(axes, segments, collection, markers)
    _autoscale(axes, positions)
    if show_colorbar:
        axes.figure.colorbar(collection, ax=axes)
    return collection


def _geometry(node_positions: ArrayLike, connectivity: ArrayLike) -> tuple[FloatArray, IntArray]:
    """Validate 2-D or 3-D node coordinates and nonempty connectivity starting at index zero.

    Parameters
    ----------
    node_positions : array_like of shape (n_nodes, 2 or 3)
        Finite node coordinates.
    connectivity : array_like of shape (n_elements, 2)
        Node index pairs. Index zero is the first node. An element can join a node to itself.

    Returns
    -------
    positions : ndarray of shape (n_nodes, 2 or 3)
        Validated ``float64`` coordinates.
    indices : ndarray of int64, shape (n_elements, 2)
        Validated node indices, with at least one element.

    Raises
    ------
    ValueError
        If the coordinates are not finite or do not have two or three columns, or the
        connectivity is invalid or empty.
    """
    positions = as_samples(node_positions, name="node_positions")
    if positions.shape[1] not in (2, 3):
        raise ValueError("node_positions must have two or three columns")
    indices = _validate_connectivity(connectivity, len(positions), require_distinct_nodes=False)
    if not len(indices):
        raise ValueError("connectivity must contain at least one element")
    return positions, indices


def _validate_axes_dimension(axes: Axes, dimension: int) -> None:
    """Require ordinary axes for 2-D coordinates and ``Axes3D`` for 3-D coordinates.

    ``axes`` is the destination and ``dimension`` is the number of coordinate columns, two or
    three. The function raises ValueError when the axes type does not match the dimension.

    Returns
    -------
    None
        No return value.
    """
    if dimension == 3 and not isinstance(axes, Axes3D):
        raise ValueError("three-dimensional node_positions require three-dimensional axes")
    if dimension == 2 and isinstance(axes, Axes3D):
        raise ValueError("two-dimensional node_positions require two-dimensional axes")


def _line_widths(
    cross_section_areas: ArrayLike,
    number_elements: int,
    *,
    minimum_linewidth: float | None,
    maximum_linewidth: float,
) -> FloatArray:
    """Map scalar or per-element nonnegative areas linearly to display line widths.

    Parameters
    ----------
    cross_section_areas : float or array_like
        Finite nonnegative scalar, or one value per element.
    number_elements : int
        Number of elements.
    minimum_linewidth : float or None
        Finite nonnegative width of the smallest area. None or NaN selects a map through
        zero area at zero width.
    maximum_linewidth : float
        Finite nonnegative width of the largest area.

    Returns
    -------
    ndarray of shape (number_elements,)
        Line widths in points.

    Raises
    ------
    ValueError
        If an area or ``maximum_linewidth`` is not finite or is negative. Also if a supplied
        ``minimum_linewidth`` is infinite or negative. Also if the area count is neither one
        nor ``number_elements``.

    Notes
    -----
    With ``minimum_linewidth`` None or NaN, the map passes through zero area at zero width and
    the largest area at ``maximum_linewidth``. An explicit minimum maps the smallest area to
    that width instead. Equal areas use ``maximum_linewidth``, which avoids a division by a
    zero area range.
    """
    areas = as_float_array(cross_section_areas, name="cross_section_areas").reshape(-1)
    if areas.size == 1:
        areas = np.full(number_elements, areas[0])
    if areas.size != number_elements or np.any(~np.isfinite(areas)) or np.any(areas < 0.0):
        raise ValueError(
            "cross_section_areas must be scalar or one finite nonnegative value per element"
        )
    maximum = float(maximum_linewidth)
    if not np.isfinite(maximum) or maximum < 0.0:
        raise ValueError("maximum_linewidth must be finite and nonnegative")
    if minimum_linewidth is None or np.isnan(minimum_linewidth):
        minimum, minimum_area = 0.0, 0.0
    else:
        minimum = float(minimum_linewidth)
        if not np.isfinite(minimum) or minimum < 0.0:
            raise ValueError("minimum_linewidth must be finite and nonnegative, None, or NaN")
        minimum_area = float(np.min(areas))
    area_range = float(np.max(areas)) - minimum_area
    if area_range == 0.0:
        return np.full(number_elements, maximum)
    return minimum + (maximum - minimum) * (areas - minimum_area) / area_range


def _merge_options(*option_groups: ArtistOptions | None) -> dict[str, object]:
    """Merge option mappings in increasing precedence and replace aliases by canonical names.

    Later mappings override earlier ones; None entries are skipped. The function returns a new
    dictionary keyed by canonical option names, such as ``linewidths`` for ``lw``.

    Parameters
    ----------
    *option_groups : Mapping[str, object] or None
        Artist keywords in increasing precedence. None contributes no keywords.

    Returns
    -------
    dict[str, object]
        New dictionary with canonical option names. Later mappings override earlier
        aliases and canonical names consistently; inputs remain unchanged.
    """
    merged: dict[str, object] = {}
    for options in option_groups:
        for name, value in (options or {}).items():
            merged[_OPTION_ALIASES.get(name, name)] = value
    return merged


def _build_layer(
    segments: FloatArray,
    options: dict[str, object],
    *,
    scalar_values: FloatArray | None = None,
) -> tuple[TrussLineCollection, MarkerPlan]:
    """Create one element line collection and its endpoint-marker plan without drawing them.

    Parameters
    ----------
    segments : ndarray of shape (n_elements, 2, dimension)
        Start and end coordinates of each element, with ``dimension`` two or three.
    options : dict[str, object]
        Canonical collection and marker options from :func:`_merge_options`.
    scalar_values : ndarray of shape (n_elements,), optional
        Finite response of each element. When supplied, element colors follow the
        collection's colormap and norm.

    Returns
    -------
    collection : LineCollection or Line3DCollection
        Element collection, not yet added to any axes.
    markers : tuple[ndarray, dict[str, Any]] or None
        Selected endpoint indices and scatter options, or None when no visible marker is
        requested.

    Raises
    ------
    ValueError
        If ``markersize`` is not finite or is negative, or ``markevery`` is invalid.
        Matplotlib also validates the collection options at construction.

    Notes
    -----
    Without an explicit marker face color, each endpoint marker repeats its element's color:
    the response color with ``scalar_values``, otherwise the collection edge color.
    """
    collection_options = {
        name: value for name, value in options.items() if name not in _MARKER_OPTION_NAMES
    }
    collection_type = LineCollection if segments.shape[2] == 2 else Line3DCollection
    collection = collection_type(list(segments), **cast(dict[str, Any], collection_options))
    if scalar_values is not None:
        collection.set_array(scalar_values)

    marker = options.get("marker")
    if marker is None or not np.asarray(MarkerStyle(cast(Any, marker)).get_path().vertices).size:
        return collection, None
    endpoint_indices = _marker_indices(2 * len(segments), options.get("markevery"))
    scatter_options: dict[str, Any] = {"marker": marker, "label": "_nolegend_"}
    if options.get("markersize") is not None:
        size = float(cast(float, options["markersize"]))
        if not np.isfinite(size) or size < 0.0:
            raise ValueError("markersize must be finite and nonnegative")
        scatter_options["s"] = size**2
    for name, scatter_name in (
        ("markerfacecolor", "facecolors"),
        ("markeredgecolor", "edgecolors"),
        ("markeredgewidth", "linewidths"),
        ("alpha", "alpha"),
        ("zorder", "zorder"),
    ):
        if options.get(name) is not None:
            scatter_options[scatter_name] = options[name]
    if "facecolors" not in scatter_options:
        # Without an explicit face color, each endpoint repeats its element's color.
        if scalar_values is not None:
            scatter_options["c"] = np.repeat(scalar_values, 2)[endpoint_indices]
            scatter_options["cmap"] = collection.get_cmap()
            scatter_options["norm"] = collection.norm
        else:
            colors = np.asarray(collection.get_edgecolor())
            element_colors = colors[np.arange(len(segments)) % len(colors)]
            scatter_options["c"] = np.repeat(element_colors, 2, axis=0)[endpoint_indices]
    return collection, (endpoint_indices, scatter_options)


def _marker_indices(number_endpoints: int, markevery: object) -> IntArray:
    """Resolve a Matplotlib-style ``markevery`` value to endpoint indices.

    Parameters
    ----------
    number_endpoints : int
        Number of element endpoints, ``2 * n_elements``. Endpoints are ordered element by
        element, start node first.
    markevery : None, int, or array_like
        None selects every endpoint. A positive integer is a stride. A Boolean array is a
        mask with one value per endpoint. Other arrays hold whole-number endpoint indices.

    Returns
    -------
    ndarray of int64
        Selected endpoint indices in ``[0, number_endpoints)``.

    Raises
    ------
    ValueError
        If the stride is not positive, the mask has the wrong size, or an index is not a
        whole number inside the endpoint range.
    """
    if markevery is None:
        return np.arange(number_endpoints, dtype=np.int64)
    if isinstance(markevery, (int, np.integer)) and not isinstance(markevery, (bool, np.bool_)):
        if markevery <= 0:
            raise ValueError("markevery must be a positive integer or an index sequence")
        return np.arange(0, number_endpoints, int(markevery), dtype=np.int64)
    selection = np.asarray(markevery)
    if selection.dtype == np.bool_:
        if selection.size != number_endpoints:
            raise ValueError("a boolean markevery mask must have one value per endpoint")
        return np.flatnonzero(selection.reshape(-1)).astype(np.int64)
    indices = as_float_array(selection, name="markevery").reshape(-1)
    if (
        np.any(~np.isfinite(indices))
        or np.any(indices != np.trunc(indices))
        or np.any(indices < 0)
        or np.any(indices >= number_endpoints)
    ):
        raise ValueError("markevery indices must be integers that reference element endpoints")
    return indices.astype(np.int64)


def _draw_layer(
    axes: Axes, segments: FloatArray, collection: TrussLineCollection, markers: MarkerPlan
) -> None:
    """Add a built line collection and its planned endpoint markers to ``axes``.

    ``segments`` are the element coordinates of the collection, and ``markers`` is the plan
    from :func:`_build_layer`. A None plan draws no markers.

    Returns
    -------
    None
        No return value.
    """
    if isinstance(collection, Line3DCollection):
        cast(Axes3D, axes).add_collection3d(collection)
    else:
        axes.add_collection(collection)
    if markers is not None:
        endpoint_indices, scatter_options = markers
        endpoints = segments.reshape(-1, segments.shape[2])[endpoint_indices]
        cast(Any, axes).scatter(*endpoints.T, **scatter_options)


def _add_bar_numbers(axes: Axes, segments: FloatArray, options: ArtistOptions | None) -> None:
    """Label one-based element numbers at segment midpoints; text is centered by default.

    ``segments`` has shape ``(n_elements, 2, dimension)``. ``options`` holds keyword arguments
    for ``axes.text`` and overrides the centered alignment.

    Returns
    -------
    None
        No return value.
    """
    text_options = cast(dict[str, Any], {"horizontalalignment": "center", **(options or {})})
    for element_number, midpoint in enumerate(np.mean(segments, axis=1), start=1):
        cast(Any, axes).text(*midpoint, str(element_number), **text_options)


def _autoscale(axes: Axes, positions: FloatArray) -> None:
    """Extend 2-D or 3-D axes limits to include every supplied position.

    ``positions`` has shape ``(n_points, 2 or 3)`` and matches the axes dimension.

    Returns
    -------
    None
        No return value.
    """
    if positions.shape[1] == 2:
        axes.update_datalim(positions)
        axes.autoscale_view()
    else:
        cast(Axes3D, axes).auto_scale_xyz(*positions.T)
