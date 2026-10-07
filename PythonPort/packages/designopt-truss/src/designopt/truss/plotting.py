"""Plot truss geometry, deformation, and element responses with Matplotlib.

Create element line collections and optional endpoint markers on supplied axes. Map areas to
line widths and scalar responses to colors. If plotting fails, remove new objects and restore
the caller's axes view.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from typing import Any, cast

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, to_rgba_array
from matplotlib.markers import MarkerStyle
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D

from designopt.core.arrays import FloatArray, IntArray, as_float_array, as_samples

type ArtistOptions = Mapping[str, object]
type TrussLineCollection = LineCollection | Line3DCollection

_TOL_BLUE = (68.0 / 255.0, 119.0 / 255.0, 170.0 / 255.0)
_MARKER_OPTION_NAMES = frozenset(
    {
        "marker",
        "markersize",
        "markerfacecolor",
        "markeredgecolor",
        "markeredgewidth",
        "markevery",
    }
)


@contextmanager
def _artist_transaction(axes: Axes) -> Iterator[None]:
    """Remove this operation's graphics objects and restore the caller's axes view after a failure.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Caller-owned destination whose existing graphics and view must survive a plotting failure.

    Yields
    ------
    None
        Execute the plotting body while recording its added objects.

    Raises
    ------
    Exception
        Re-raise the plotting failure after removing new objects and restoring the saved view.

    Notes
    -----
    Record existing axes objects and limits before plotting. On an exception, remove only newly
    created objects and restore saved limits, scaling flags, and position.
    """
    children = set(axes.get_children())
    figure_axes = set(axes.figure.axes)
    bounds = axes.dataLim.frozen()
    limits = (axes.get_xlim(), axes.get_ylim())
    autoscale = (axes.get_autoscalex_on(), axes.get_autoscaley_on())
    position = axes.get_position().frozen()
    if isinstance(axes, Axes3D):
        z_limits = axes.get_zlim()
        z_autoscale = axes.get_autoscalez_on()
        xy_bounds, z_bounds = axes.xy_dataLim.frozen(), axes.zz_dataLim.frozen()
    try:
        yield
    except Exception:
        for artist in set(axes.get_children()) - children:
            with suppress(NotImplementedError, ValueError):
                artist.remove()
        for added_axes in set(axes.figure.axes) - figure_axes:
            axes.figure.delaxes(added_axes)
        axes.dataLim.set(bounds)
        axes.set_xlim(limits[0], auto=autoscale[0])
        axes.set_ylim(limits[1], auto=autoscale[1])
        axes.set_position(position)
        if isinstance(axes, Axes3D):
            axes.set_zlim(z_limits, auto=z_autoscale)
            axes.xy_dataLim.set(xy_bounds)
            axes.zz_dataLim.set(z_bounds)
        raise


def _geometry(
    node_positions: object,
    connectivity: object,
) -> tuple[FloatArray, IntArray, FloatArray]:
    """Validate two-dimensional or three-dimensional nodes and connectivity and return element
    segments.

    Parameters
    ----------
    node_positions : array_like of shape (n_nodes, 2 or 3)
        Finite Cartesian coordinates in consistent length units.
    connectivity : array_like of shape (n_elements, 2)
        Nonempty endpoint pairs using indices starting at zero.

    Returns
    -------
    positions : ndarray of shape (n_nodes, 2 or 3)
        Validated coordinate matrix.
    indices : ndarray of int64, shape (n_elements, 2)
        Validated integer endpoint pairs.
    segments : ndarray of shape (n_elements, 2, 2 or 3)
        Both endpoint coordinates for each plotted bar.

    Raises
    ------
    ValueError
        If positions or connectivity are invalid or have unsupported dimensions.

    Notes
    -----
    Check node dimension and exact in-range integer endpoint pairs before indexing coordinates.
    Return one two-endpoint segment per element.
    """
    positions = as_samples(node_positions, name="node_positions")
    if positions.shape[1] not in (2, 3):
        raise ValueError("node_positions must have two or three columns")

    raw_indices = as_float_array(connectivity, name="connectivity")
    if np.iscomplexobj(raw_indices):
        raise ValueError("connectivity must contain valid zero-based node pairs")
    try:
        numeric_indices = np.asarray(raw_indices, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("connectivity must contain valid zero-based node pairs") from error
    if (
        numeric_indices.ndim != 2
        or numeric_indices.shape[1] != 2
        or numeric_indices.shape[0] == 0
        or np.any(~np.isfinite(numeric_indices))
        or np.any(numeric_indices != np.floor(numeric_indices))
    ):
        raise ValueError("connectivity must contain valid zero-based node pairs")
    indices = np.asarray(numeric_indices, dtype=np.int64)
    if np.any(indices < 0) or np.any(indices >= positions.shape[0]):
        raise ValueError("connectivity must contain valid zero-based node pairs")
    return positions, indices, np.asarray(positions[indices], dtype=np.float64)


def _validate_axes_dimension(axes: Axes, dimension: int) -> None:
    """Require ordinary axes for two-dimensional geometry and ``Axes3D`` for three-dimensional
    geometry.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination for plotted truss objects.
    dimension : int
        Validated coordinate dimension, either two or three.

    Raises
    ------
    ValueError
        If axes and coordinate dimensions differ.

    Notes
    -----
    Require the destination axes to match the number of coordinate columns. Three-dimensional
    coordinates need Axes3D.
    """
    if dimension == 3 and not isinstance(axes, Axes3D):
        raise ValueError("three-dimensional node_positions require three-dimensional axes")
    if dimension == 2 and isinstance(axes, Axes3D):
        raise ValueError("two-dimensional node_positions require two-dimensional axes")


def _line_widths(
    cross_section_areas: object,
    number_elements: int,
    *,
    minimum_linewidth: float | None,
    maximum_linewidth: float,
) -> FloatArray:
    """Map scalar or per-element areas linearly to display widths.

    ``None`` or NaN minimum width anchors scaling at zero area and zero width; an explicit
    minimum maps the smallest observed area to that width. Equal areas always use
    ``maximum_linewidth``.

    Parameters
    ----------
    cross_section_areas : array_like
        Nonnegative finite scalar or one area per element, in consistent area units.
    number_elements : int
        Required element count.
    minimum_linewidth : float or None
        Nonnegative minimum display width; None or NaN uses a zero-area, zero-width origin.
    maximum_linewidth : float
        Nonnegative finite maximum display width.

    Returns
    -------
    ndarray of shape (number_elements,)
        Element line widths in Matplotlib display units.

    Raises
    ------
    ValueError
        If areas or width bounds violate their domains, or the area count differs.

    Notes
    -----
    For unequal areas, multiplying by a scale and adding an offset maps area to width. This is
    an affine transformation. The equal-area branch avoids dividing by a zero area range and
    returns the maximum width directly.
    """
    raw_areas = as_float_array(cross_section_areas, name="cross_section_areas")
    if np.iscomplexobj(raw_areas):
        raise ValueError("cross_section_areas must contain finite nonnegative values")
    try:
        area_array = np.asarray(raw_areas, dtype=np.float64)
    except (TypeError, ValueError) as error:
        message = "cross_section_areas must be scalar or have one value per element"
        raise ValueError(message) from error
    if area_array.ndim == 0 or area_array.size == 1:
        areas = np.full(number_elements, float(area_array.reshape(-1)[0]), dtype=np.float64)
    elif area_array.ndim <= 2 and area_array.size == number_elements:
        areas = np.asarray(area_array.reshape(-1), dtype=np.float64)
    else:
        raise ValueError("cross_section_areas must be scalar or have one value per element")
    if np.any(~np.isfinite(areas)) or np.any(areas < 0.0):
        raise ValueError("cross_section_areas must contain finite nonnegative values")

    maximum = float(maximum_linewidth)
    if not np.isfinite(maximum) or maximum < 0.0:
        raise ValueError("maximum_linewidth must be finite and nonnegative")
    if minimum_linewidth is None or np.isnan(minimum_linewidth):
        minimum_area = 0.0
        minimum = 0.0
    else:
        minimum = float(minimum_linewidth)
        if not np.isfinite(minimum) or minimum < 0.0:
            raise ValueError("minimum_linewidth must be finite and nonnegative, None, or NaN")
        minimum_area = float(np.min(areas))

    maximum_area = float(np.max(areas))
    area_range = maximum_area - minimum_area
    if area_range == 0.0:
        return np.full(number_elements, maximum, dtype=np.float64)
    return minimum + (maximum - minimum) * (areas - minimum_area) / area_range


def _merge_options(*option_groups: ArtistOptions | None) -> dict[str, object]:
    """Merge dictionaries of graphics-object options while normalizing common line-option aliases.

    Parameters
    ----------
    *option_groups : mapping or None
        Graphics-object options in increasing precedence order. None contributes no options.

    Returns
    -------
    dict[str, object]
        New merged mapping with common aliases converted to collection or marker names.

    Notes
    -----
    Convert supported aliases to standard collection option names. Later option groups replace
    earlier values for the same key.
    """
    merged: dict[str, object] = {}
    for options in option_groups:
        if options is not None:
            for name, value in options.items():
                canonical_name = {
                    "color": "colors",
                    "linewidth": "linewidths",
                    "lw": "linewidths",
                    "linestyle": "linestyles",
                    "ls": "linestyles",
                    "ms": "markersize",
                    "mfc": "markerfacecolor",
                    "mec": "markeredgecolor",
                    "mew": "markeredgewidth",
                }.get(name, name)
                merged[canonical_name] = value
    return merged


def _split_marker_options(options: dict[str, object]) -> tuple[dict[str, Any], dict[str, object]]:
    """Separate scatter-marker properties from collection properties.

    Parameters
    ----------
    options : dict[str, object]
        Combined line-collection and endpoint-marker properties.

    Returns
    -------
    collection_options, marker_options : dict
        Independent mappings for line collections and scatter markers.

    Notes
    -----
    Line collections and scatter markers accept different properties. Split the option mapping
    so each object receives its supported values.
    """
    collection_options = {
        key: value for key, value in options.items() if key not in _MARKER_OPTION_NAMES
    }
    marker_options = {key: value for key, value in options.items() if key in _MARKER_OPTION_NAMES}
    return cast(dict[str, Any], collection_options), marker_options


def _make_collection(
    axes: Axes,
    segments: FloatArray,
    options: dict[str, object],
) -> tuple[TrussLineCollection, dict[str, object]]:
    """Create and add a two-dimensional or three-dimensional line collection for element segments.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination matching the segment dimension.
    segments : ndarray of shape (n_elements, 2, 2 or 3)
        Validated element endpoints in plotting length units.
    options : dict[str, object]
        Line-collection and optional marker properties.

    Returns
    -------
    collection : LineCollection or Line3DCollection
        Element line collection added to the supplied axes.
    marker_options : dict[str, object]
        Separated endpoint-marker properties for later rendering.

    Raises
    ------
    TypeError or ValueError
        If Matplotlib rejects a supplied collection property or value.

    Notes
    -----
    Choose LineCollection for two coordinates or Line3DCollection for three coordinates, then
    attach it to the supplied axes.
    """
    collection_options, marker_options = _split_marker_options(options)
    if segments.shape[2] == 2:
        collection: TrussLineCollection = LineCollection(list(segments), **collection_options)
        axes.add_collection(collection)
    else:
        assert isinstance(axes, Axes3D)
        collection = Line3DCollection(list(segments), **collection_options)
        axes.add_collection3d(collection)
    return collection, marker_options


def _marker_indices(number_endpoints: int, markevery: object) -> np.ndarray:
    """Resolve Matplotlib-style marker selection to endpoint indices.

    Parameters
    ----------
    number_endpoints : int
        Number of available endpoints after flattening element segments.
    markevery : object
        None, a positive stride, an endpoint-sized Boolean mask, or integer endpoint indices.

    Returns
    -------
    ndarray of int64
        Indices of the endpoints that receive markers.

    Raises
    ------
    ValueError
        If selection is invalid, mask width differs, or indices are outside endpoint bounds.

    Notes
    -----
    Interpret None as all endpoints, a positive integer as a stride (use every specified number
    of endpoints), and a Boolean mask or integer sequence as explicit endpoint selection.
    """
    if markevery is None:
        return np.arange(number_endpoints, dtype=np.int64)
    if isinstance(markevery, (int, np.integer)) and not isinstance(markevery, (bool, np.bool_)):
        step = int(markevery)
        if step <= 0:
            raise ValueError("markevery must be a positive integer or an index sequence")
        return np.arange(0, number_endpoints, step, dtype=np.int64)
    raw_indices = np.asarray(markevery)
    if raw_indices.dtype == np.bool_:
        flattened = raw_indices.reshape(-1)
        if flattened.size != number_endpoints:
            raise ValueError("a boolean markevery mask must have one value per endpoint")
        return np.flatnonzero(flattened).astype(np.int64, copy=False)
    try:
        numeric = np.asarray(raw_indices, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as error:
        raise ValueError("markevery must be a positive integer or an index sequence") from error
    if np.any(~np.isfinite(numeric)) or np.any(numeric != np.floor(numeric)):
        raise ValueError("markevery must be a positive integer or an index sequence")
    indices = np.asarray(numeric, dtype=np.int64)
    if np.any(indices < 0) or np.any(indices >= number_endpoints):
        raise ValueError("markevery indices must reference element endpoints")
    return indices


def _add_markers(
    axes: Axes,
    segments: FloatArray,
    marker_options: Mapping[str, object],
    collection_options: Mapping[str, object],
    *,
    scalar_values: FloatArray | None = None,
    norm: Normalize | None = None,
) -> None:
    """Render optional endpoint markers matching collection colors or values.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination matching the segment dimension.
    segments : ndarray of shape (n_elements, 2, 2 or 3)
        Element endpoints in plotting length units.
    marker_options, collection_options : mapping
        Endpoint-marker settings and element styles. An absent marker creates no scatter object.
    scalar_values : ndarray of shape (n_elements,), optional
        Per-element responses repeated to endpoints when marker face color is not explicit.
    norm : matplotlib.colors.Normalize, optional
        Response-to-color scaling shared with the line collection.

    Raises
    ------
    ValueError
        If marker size or endpoint selection is invalid, or Matplotlib rejects an option value.

    Notes
    -----
    Add selected endpoint markers to the supplied axes; return no separate plotting object.

    Flatten segment endpoints and apply marker selection. Repeat element colors or scalar
    response values for both endpoints before drawing scatter markers.
    """
    marker = marker_options.get("marker")
    if marker is None:
        return
    marker_style = MarkerStyle(cast(Any, marker))
    if np.asarray(marker_style.get_path().vertices).size == 0:
        return

    endpoints = segments.reshape(-1, segments.shape[2])
    endpoint_indices = _marker_indices(endpoints.shape[0], marker_options.get("markevery"))
    endpoints = endpoints[endpoint_indices]
    scatter_options: dict[str, Any] = {
        "marker": marker,
        "label": "_nolegend_",
    }
    marker_size = marker_options.get("markersize")
    if marker_size is not None:
        size = float(cast(float, marker_size))
        if not np.isfinite(size) or size < 0.0:
            raise ValueError("markersize must be finite and nonnegative")
        scatter_options["s"] = size**2
    face_color = marker_options.get("markerfacecolor")
    edge_color = marker_options.get("markeredgecolor")
    edge_width = marker_options.get("markeredgewidth")
    if face_color is not None:
        scatter_options["facecolors"] = face_color
    if edge_color is not None:
        scatter_options["edgecolors"] = edge_color
    if edge_width is not None:
        scatter_options["linewidths"] = edge_width
    for name in ("alpha", "zorder"):
        if name in collection_options:
            scatter_options[name] = collection_options[name]

    if scalar_values is not None and face_color is None:
        repeated_values = np.repeat(scalar_values, 2)[endpoint_indices]
        scatter_options["c"] = repeated_values
        scatter_options["norm"] = norm
        if "cmap" in collection_options:
            scatter_options["cmap"] = collection_options["cmap"]
    elif face_color is None:
        color = collection_options.get("colors", collection_options.get("color"))
        if color is not None:
            colors = to_rgba_array(cast(Any, color))
            if colors.shape[0]:
                element_colors = colors[np.arange(segments.shape[0]) % colors.shape[0]]
                scatter_options["c"] = np.repeat(element_colors, 2, axis=0)[endpoint_indices]

    if segments.shape[2] == 2:
        axes.scatter(endpoints[:, 0], endpoints[:, 1], **scatter_options)
    else:
        assert isinstance(axes, Axes3D)
        axes.scatter(endpoints[:, 0], endpoints[:, 1], endpoints[:, 2], **scatter_options)


def _autoscale(axes: Axes, positions: FloatArray) -> None:
    """Adjust plotting limits automatically for two-dimensional or three-dimensional axes to
    include all supplied positions.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination matching the position dimension.
    positions : ndarray of shape (n_nodes, 2 or 3)
        Coordinates that must fit within the view, in plotting length units.

    Notes
    -----
    Update data limits from every supplied position using the axes method for its spatial
    dimension.
    """
    if positions.shape[1] == 2:
        axes.update_datalim(positions)
        axes.autoscale_view()
    else:
        assert isinstance(axes, Axes3D)
        axes.auto_scale_xyz(positions[:, 0], positions[:, 1], positions[:, 2])


def _add_bar_numbers(
    axes: Axes,
    segments: FloatArray,
    options: ArtistOptions | None,
) -> None:
    """Label one-based element numbers at segment midpoints.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination matching the segment dimension.
    segments : ndarray of shape (n_elements, 2, 2 or 3)
        Element endpoints in plotting length units.
    options : mapping or None
        Caller-supplied text properties; None uses centered horizontal alignment.

    Raises
    ------
    TypeError or ValueError
        If Matplotlib rejects a text property or value.

    Notes
    -----
    Average each pair of endpoints to obtain the label location. Start displayed element numbers
    at one.
    """
    text_options = cast(dict[str, Any], {"horizontalalignment": "center", **(options or {})})
    midpoints = np.mean(segments, axis=1)
    for element_index, midpoint in enumerate(midpoints, start=1):
        if midpoint.size == 2:
            axes.text(midpoint[0], midpoint[1], str(element_index), **text_options)
        else:
            assert isinstance(axes, Axes3D)
            axes.text(midpoint[0], midpoint[1], midpoint[2], str(element_index), **text_options)


def plot_truss_deformation(
    axes: Axes,
    node_positions: object,
    connectivity: object,
    *,
    node_displacements: object | None = None,
    cross_section_areas: object = 1.0,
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
        Nonnegative scalar or one value per element used for linewidth scaling.
    deformation_scale : float, default=1.0
        Finite multiplier applied to displacements.
    minimum_linewidth, maximum_linewidth : float, optional
        Nonnegative linewidth mapping bounds.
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
        If geometry, display options, scaled displacements, or calculated coordinates
        are invalid or outside the finite floating-point range.

    Notes
    -----
    Deformed coordinates are the undeformed coordinates plus scaled nodal displacements.
    Display scaling magnifies motion for inspection; it does not change the solved response.

    ``cross_section_areas`` may be scalar or contain one value per element. With no
    ``minimum_linewidth``, widths are scaled from an area/width origin of zero to the largest
    area and ``maximum_linewidth``.  Supplying a minimum instead maps the smallest element area
    to that width.  Equal areas always use ``maximum_linewidth``.

    ``truss_options`` contains shared Matplotlib collection properties; undeformed and deformed
    options override them independently.  Common line marker properties are accepted and
    rendered as companion scatter graphics objects (Matplotlib artists). The returned objects
    remain line collections as the public plotting result.
    """

    scale = float(deformation_scale)
    if not np.isfinite(scale):
        raise ValueError("deformation_scale must be finite")
    positions, indices, segments = _geometry(node_positions, connectivity)
    displaced = None
    if node_displacements is not None:
        displacement = as_samples(node_displacements, name="node_displacements")
        if displacement.shape != positions.shape:
            raise ValueError("node_displacements must match node_positions")
        with np.errstate(over="ignore", invalid="ignore"):
            scaled_displacement = scale * displacement
            displaced = positions + scaled_displacement
        if np.any(~np.isfinite(scaled_displacement)) or np.any(~np.isfinite(displaced)):
            raise ValueError("deformation_scale and node_displacements exceed the display range")
    _validate_axes_dimension(axes, positions.shape[1])
    linewidths = _line_widths(
        cross_section_areas,
        segments.shape[0],
        minimum_linewidth=minimum_linewidth,
        maximum_linewidth=maximum_linewidth,
    )

    with _artist_transaction(axes):
        shared = _merge_options({"colors": _TOL_BLUE, "marker": "o"}, truss_options)
        undeformed_plot_options = _merge_options(
            shared,
            {"linestyles": "-"},
            undeformed_options,
        )
        undeformed_plot_options.setdefault("linewidths", linewidths)
        undeformed, marker_options = _make_collection(axes, segments, undeformed_plot_options)
        _add_markers(axes, segments, marker_options, undeformed_plot_options)

        deformed: TrussLineCollection | None = None
        all_positions = positions
        if displaced is not None:
            displaced_segments = np.asarray(displaced[indices], dtype=np.float64)
            deformed_plot_options = _merge_options(
                shared,
                {"linestyles": ":"},
                deformed_options,
            )
            deformed_plot_options.setdefault("linewidths", linewidths)
            deformed, marker_options = _make_collection(
                axes, displaced_segments, deformed_plot_options
            )
            _add_markers(axes, displaced_segments, marker_options, deformed_plot_options)
            all_positions = np.vstack((positions, displaced))

        if show_bar_numbers:
            _add_bar_numbers(axes, segments, bar_number_options)
        _autoscale(axes, all_positions)
        return undeformed, deformed


def plot_truss_element_response(
    axes: Axes,
    node_positions: object,
    connectivity: object,
    element_response: object,
    *,
    cross_section_areas: object = 1.0,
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
        Scalar or per-element values used for linewidths.
    minimum_linewidth, maximum_linewidth : float, optional
        Nonnegative linewidth scaling bounds.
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
        If geometry, responses, axes dimension, or display-option values are invalid.

    Notes
    -----
    By default, scale response values between the observed minimum and maximum to choose colors.
    Equal responses use a narrow color range around that value to avoid a zero-width scale.
    Endpoint markers use the same response scale as their elements.

    ``plot_options`` is the dictionary-like mapping form of the Matplotlib collection options.
    Direct keyword options from the original Python API remain supported and take precedence.
    Linewidth options supplied in either map override area scaling, mirroring the underlying
    plotting API.
    """

    positions, _, segments = _geometry(node_positions, connectivity)
    _validate_axes_dimension(axes, positions.shape[1])
    response_array = as_float_array(element_response, name="element_response")
    if np.iscomplexobj(response_array):
        raise ValueError("element_response must be finite with one value per element")
    try:
        response = np.asarray(response_array, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as error:
        raise ValueError("element_response must be finite with one value per element") from error
    if response.size != segments.shape[0] or np.any(~np.isfinite(response)):
        raise ValueError("element_response must be finite with one value per element")
    linewidths = _line_widths(
        cross_section_areas,
        segments.shape[0],
        minimum_linewidth=minimum_linewidth,
        maximum_linewidth=maximum_linewidth,
    )

    with _artist_transaction(axes):
        options = _merge_options({"marker": "o"}, plot_options, collection_options)
        options.setdefault("linewidths", linewidths)
        minimum_response = float(np.min(response))
        maximum_response = float(np.max(response))
        if minimum_response == maximum_response:
            color_scale = max(1.0, abs(minimum_response))
            color_delta = np.finfo(np.float64).eps * color_scale
            norm = Normalize(minimum_response - color_delta, maximum_response + color_delta)
        else:
            norm = Normalize(minimum_response, maximum_response)
        options.setdefault("norm", norm)

        collection, marker_options = _make_collection(axes, segments, options)
        collection.set_array(response)
        _add_markers(
            axes,
            segments,
            marker_options,
            options,
            scalar_values=response,
            norm=cast(Normalize, collection.norm),
        )
        _autoscale(axes, positions)
        if show_colorbar:
            axes.figure.colorbar(collection, ax=axes)
        return collection
