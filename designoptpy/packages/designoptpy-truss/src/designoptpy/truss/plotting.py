# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Plot truss geometry, deformation, and element responses with Matplotlib.

The functions create element line collections and optional endpoint markers on supplied
axes. They map areas to line widths and scalar responses to colors. Each function validates
its inputs and builds its line collections before it adds anything to the axes. An invalid
input therefore leaves the caller's axes unchanged.

The functions keep the font and sizes of the caller's axes and use the color roles of
:mod:`designoptpy.core.plotting.style`: Tol blue for the main geometry, light grey for a
reference geometry, and colormaps without green or red, because green and red
mean good and bad designs in every DesignOptPy figure.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from math import floor, log10
from typing import Any, cast

import numpy as np
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex
from matplotlib.markers import MarkerStyle
from matplotlib.typing import LineStyleType
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, IntArray, as_float_array, as_samples
from designoptpy.core.plotting.style import NEUTRAL_COLOR, PHASE_COLOR, TOL_BRIGHT, darker_color
from designoptpy.truss.analysis import _validate_connectivity

type ArtistOptions = Mapping[str, object]
type TrussLineCollection = LineCollection | Line3DCollection
type MarkerPlan = tuple[IntArray, dict[str, Any]] | None

DENSE_ELEMENT_COUNT = 60
"""Element count above which endpoint markers are off by default, so dense trusses stay legible."""

DEFAULT_MARKER_SIZE = 4.0
"""Default endpoint-marker size in points (marker width, as ``markersize`` of a line)."""

SIGN_CUE_FRACTION = 0.1
"""Share of the largest response magnitude from which a negative element gets its line style."""

REFERENCE_ZORDER = 1.5
"""Drawing order of the undeformed reference layer: behind the deformed lines (order 2)."""

BAR_NUMBER_ZORDER = 1.8
"""Drawing order of bar numbers over a deformed truss: above the reference, below the result."""

REFERENCE_WIDTH_FACTOR = 0.5
"""Line-width factor of the undeformed reference geometry when a deformed geometry is drawn."""

SIGNED_RESPONSE_CMAP = LinearSegmentedColormap.from_list(
    "designoptpy_signed_response",
    [
        to_hex(darker_color(TOL_BRIGHT["blue"], 0.6)),
        TOL_BRIGHT["blue"],
        PHASE_COLOR,
        TOL_BRIGHT["purple"],
        to_hex(darker_color(TOL_BRIGHT["purple"], 0.6)),
    ],
)
"""Diverging colormap for responses of both signs: blue below zero, grey at zero, purple above.

The center is light grey, not white, so elements with a response near zero stay visible on a
white background. The map contains no green or red.
"""

SINGLE_SIGN_RESPONSE_CMAP = LinearSegmentedColormap.from_list(
    "designoptpy_single_sign_response",
    ["#BBCCEE", TOL_BRIGHT["blue"], to_hex(darker_color(TOL_BRIGHT["blue"], 0.5))],
)
"""Sequential colormap for responses of one sign: light blue (low) to dark blue (high).

The light end is Paul Tol's pale blue, so the lowest response stays visible on white.
"""
# Colorbar keywords that place the colorbar; the inset default would ignore them.
_COLORBAR_PLACEMENT_OPTIONS = frozenset(
    {
        "location",
        "orientation",
        "cax",
        "ax",
        "shrink",
        "pad",
        "fraction",
        "aspect",
        "anchor",
        "panchor",
    }
)
# Every keyword that Figure.colorbar accepts besides the mappable: the placement keywords,
# ``use_gridspec``, and the keywords of matplotlib.colorbar.Colorbar.
_COLORBAR_KEYWORDS = _COLORBAR_PLACEMENT_OPTIONS | frozenset(
    {
        "use_gridspec",
        "alpha",
        "boundaries",
        "cmap",
        "drawedges",
        "extend",
        "extendfrac",
        "extendrect",
        "format",
        "label",
        "norm",
        "spacing",
        "ticklocation",
        "ticks",
        "values",
    }
)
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

    Default look: without displacements, the elements are solid Tol blue lines. With
    displacements, the deformed geometry is the solid Tol blue result. The undeformed geometry
    becomes a light grey (``PHASE_COLOR``) reference at ``REFERENCE_WIDTH_FACTOR`` (0.5) times
    the area-scaled widths, dashed for at most ``DENSE_ELEMENT_COUNT`` (60) elements and solid
    for denser trusses, where short dashes would break up into speckle. Color, lightness, width,
    and line style tell the two apart, also in grayscale. Endpoint markers are opaque circles of
    ``DEFAULT_MARKER_SIZE`` (4 points) for at most ``DENSE_ELEMENT_COUNT`` elements; denser
    trusses have no default markers. Bar numbers are small neutral grey text with a white
    outline (halo) that keeps them legible over the lines. They label the undeformed
    geometry. On two-dimensional axes with a deformed geometry, they are drawn above the
    reference (``zorder`` ``REFERENCE_ZORDER`` = 1.5) and below the deformed lines (Matplotlib
    line-collection ``zorder`` 2), so their halos never cut the result.

    The function keeps the aspect ratio of ``axes``. Call ``axes.set_aspect("equal")`` to show
    the true proportions of the truss, also on three-dimensional axes.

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
    main_style: dict[str, object] = {"colors": TOL_BRIGHT["blue"], "linestyles": "-"}
    reference_style: dict[str, object] = {
        "colors": PHASE_COLOR,
        "linestyles": "-" if len(indices) > DENSE_ELEMENT_COUNT else "--",
        "linewidths": REFERENCE_WIDTH_FACTOR * linewidths,
        "zorder": REFERENCE_ZORDER,
    }
    undeformed_style = main_style if node_displacements is None else reference_style
    shapes = [(positions, undeformed_style, undeformed_options)]
    if node_displacements is not None:
        displacement = as_samples(node_displacements, name="node_displacements")
        if displacement.shape != positions.shape:
            raise ValueError("node_displacements must match node_positions")
        with np.errstate(over="ignore", invalid="ignore"):
            displaced = positions + scale * displacement
        if not np.all(np.isfinite(displaced)):
            raise ValueError("deformation_scale and node_displacements exceed the display range")
        shapes.append((displaced, main_style, deformed_options))

    shared = _merge_options(_default_marker(len(indices)), truss_options)
    layers = []
    for coordinates, style, specific_options in shapes:
        options = _merge_options(style, shared, specific_options)
        options.setdefault("linewidths", linewidths)
        segments = coordinates[indices]
        layers.append((segments, *_build_layer(segments, options)))

    with _undo_on_failure(axes):
        for segments, collection, markers in layers:
            _draw_layer(axes, segments, collection, markers)
        if show_bar_numbers:
            numbers = [str(number) for number in range(1, len(indices) + 1)]
            number_options = dict(bar_number_options or {})
            if len(layers) > 1 and not isinstance(axes, Axes3D):
                # Numbers label the reference: keep them above it but below the result, so
                # their halos never cut the deformed lines.
                number_options.setdefault("zorder", BAR_NUMBER_ZORDER)
            _add_midpoint_labels(axes, layers[0][0], numbers, number_options)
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
    colorbar_options: ArtistOptions | None = None,
    negative_linestyle: LineStyleType | None = "--",
    include_zero: bool = True,
    show_values: bool = False,
    value_options: ArtistOptions | None = None,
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
    colorbar_options : mapping, optional
        Keyword arguments for :meth:`matplotlib.figure.Figure.colorbar`, such as ``label``,
        ``location``, ``shrink``, ``pad``, or ``cax``. See Notes for the defaults.
    negative_linestyle : str or tuple or None, default="--"
        Matplotlib line style of the elements with a negative response when the responses
        have both signs; for axial forces with tension positive, compression is dashed. Only
        elements with at least ``SIGN_CUE_FRACTION`` (10 %) of the largest magnitude get the
        style; nearly unloaded elements are neutral grey and stay solid. The other elements
        stay solid. The style is a second cue for the sign, because both ends of
        the diverging colormap are dark and look alike in grayscale. None draws every element
        solid. A ``linestyles`` option replaces this choice.
    include_zero : bool, default=True
        For responses of one sign, extend the color scale to zero, so the color of each
        element is proportional to its magnitude. False uses the observed minimum and maximum,
        for quantities with a meaningful offset.
    show_values : bool, default=False
        Write each signed response value at its element midpoint. The text gives a second cue
        for the sign that survives grayscale printing. Use it for small trusses.
    value_options : mapping, optional
        Keyword arguments for ``axes.text`` that override the defaults of the value labels.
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
    TypeError
        If ``colorbar_options`` holds a keyword that
        :meth:`matplotlib.figure.Figure.colorbar` does not accept. This check also runs
        before anything is added to ``axes``.

    Notes
    -----
    Default color scale: when the responses have both signs, the scale is symmetric about zero,
    from ``-max(|response|)`` to ``+max(|response|)``, and uses the diverging
    :data:`SIGNED_RESPONSE_CMAP`. Zero then has the same neutral grey in every plot, and equal
    magnitudes of opposite sign have equally strong colors. Otherwise, the responses have one
    sign and use the sequential :data:`SINGLE_SIGN_RESPONSE_CMAP`. The scale runs from zero to
    the extreme response (``include_zero=True``), so a pale element carries a small response.
    For responses that are all zero or negative, the colormap is reversed, so the pale end is
    again the small magnitude next to zero. With ``include_zero=False``, the scale runs from
    the observed minimum to the observed maximum, and pale is the smallest value.
    A scale of zero width, for all-zero responses or equal responses without zero, is widened
    by a few rounding units around that value. A ``cmap`` or ``norm`` option replaces the
    default.

    Endpoint markers default to neutral dark grey joints (``NEUTRAL_COLOR``), so a node that
    joins elements of different response has one defined color. They are circles of
    ``DEFAULT_MARKER_SIZE`` (4 points) for at most ``DENSE_ELEMENT_COUNT`` (60) elements;
    denser trusses have no default markers. Pass ``markerfacecolor=None`` to color each
    endpoint marker by the response of its element instead.

    Colorbar: on two-dimensional axes, the default colorbar is a thin bar to the right of the
    axes box with the same height as the box, also when an equal aspect ratio makes the box
    flat. On three-dimensional axes, the defaults are ``shrink=0.7`` and ``pad=0.1``, which keep
    the colorbar clear of the z-axis label. On two-dimensional axes, a placement entry in
    ``colorbar_options`` (``location``, ``orientation``, ``cax``, ``ax``, ``shrink``, ``pad``,
    ``fraction``, ``aspect``, ``anchor``, or ``panchor``) selects Matplotlib's own placement
    instead, so that the entry takes effect.

    Value labels have a sign and one shared number of decimals, which gives the largest
    magnitude three significant digits. They are mathematical text, centered on
    the element midpoints in small neutral grey text on a rounded white box (opacity 0.85).
    The box covers the bar under the text, also where the bar is wider than a text outline.

    ``plot_options`` and direct keyword options accept the same names and aliases as
    :func:`plot_truss_deformation`; direct options take precedence. A linewidth option
    overrides area scaling.
    """
    positions, indices = _geometry(node_positions, connectivity)
    _validate_axes_dimension(axes, positions.shape[1])
    response = as_float_array(element_response, name="element_response").reshape(-1)
    if response.size != len(indices) or np.any(~np.isfinite(response)):
        raise ValueError("element_response must be finite with one value per element")
    unknown = sorted(set(colorbar_options or {}) - _COLORBAR_KEYWORDS)
    if show_colorbar and unknown:
        raise TypeError(f"unsupported colorbar_options keywords: {unknown}")
    linewidths = _line_widths(
        cross_section_areas,
        len(indices),
        minimum_linewidth=minimum_linewidth,
        maximum_linewidth=maximum_linewidth,
    )
    options = _merge_options(
        _default_marker(len(indices)),
        {"markerfacecolor": NEUTRAL_COLOR},
        plot_options,
        collection_options,
    )
    options.setdefault("linewidths", linewidths)
    lower, upper = float(np.min(response)), float(np.max(response))
    signed = lower < 0.0 < upper
    if signed and negative_linestyle is not None:
        # Nearly unloaded elements are neutral grey; a dash pattern there adds only texture.
        cue_limit = SIGN_CUE_FRACTION * float(np.max(np.abs(response)))
        options.setdefault(
            "linestyles",
            [negative_linestyle if value <= -cue_limit else "-" for value in response],
        )
    if signed:
        # Symmetric limits put zero at the neutral center of the diverging colormap.
        bound = max(-lower, upper)
        lower, upper = -bound, bound
    elif include_zero:
        lower, upper = min(lower, 0.0), max(upper, 0.0)
    if lower == upper:
        delta = np.finfo(np.float64).eps * max(1.0, abs(lower))
        lower, upper = lower - delta, upper + delta
    if signed:
        default_cmap = SIGNED_RESPONSE_CMAP
    elif include_zero and upper <= 0.0:
        # Negative magnitudes grow toward the lower limit: pale must stay next to zero.
        default_cmap = SINGLE_SIGN_RESPONSE_CMAP.reversed()
    else:
        default_cmap = SINGLE_SIGN_RESPONSE_CMAP
    options.setdefault("cmap", default_cmap)
    options.setdefault("norm", Normalize(lower, upper))
    segments = positions[indices]
    collection, markers = _build_layer(segments, options, scalar_values=response)

    with _undo_on_failure(axes):
        _draw_response(
            axes,
            segments,
            collection,
            markers,
            positions,
            response,
            show_values,
            value_options,
            show_colorbar,
            colorbar_options,
        )
    return collection


def _draw_response(
    axes: Axes,
    segments: FloatArray,
    collection: TrussLineCollection,
    markers: MarkerPlan,
    positions: FloatArray,
    response: FloatArray,
    show_values: bool,
    value_options: ArtistOptions | None,
    show_colorbar: bool,
    colorbar_options: ArtistOptions | None,
) -> None:
    """Add a built response layer, its optional value labels, and its optional colorbar.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two- or three-dimensional destination.
    segments : ndarray of shape (n_elements, 2, dimension)
        Element coordinates of ``collection``.
    collection : LineCollection or Line3DCollection
        Built response collection, not yet added to ``axes``.
    markers : tuple or None
        Endpoint-marker plan from :func:`_build_layer`.
    positions : ndarray of shape (n_nodes, dimension)
        Node coordinates used to extend the axes limits.
    response : ndarray of shape (n_elements,)
        Element responses, used for the value labels.
    show_values, show_colorbar : bool
        Whether to add the value labels and the colorbar.
    value_options, colorbar_options : mapping or None
        Caller options of the value labels and of the colorbar.

    Returns
    -------
    None
        The artists are added to ``axes`` and, for the colorbar, to its figure.
    """
    _draw_layer(axes, segments, collection, markers)
    _autoscale(axes, positions)
    if show_values:
        labels = _format_signed(response)
        boxed = {
            "path_effects": None,
            "bbox": {
                "boxstyle": "round,pad=0.15",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
            },
        }
        _add_midpoint_labels(axes, segments, labels, {**boxed, **(value_options or {})})
    if show_colorbar:
        _add_colorbar(axes, collection, colorbar_options)


@contextmanager
def _undo_on_failure(axes: Axes) -> Iterator[None]:
    """Remove added artists and restore the limits of ``axes`` when the managed block fails.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two- or three-dimensional axes that the block draws into.

    Yields
    ------
    None
        Control to the drawing block.

    Notes
    -----
    Some caller options, such as text keywords, are checked by Matplotlib only when the
    artist is created, after the elements are already drawn. On a failure this manager
    removes every artist and every figure axes that the block added, restores the data limits
    (including the smallest positive values that logarithmic scales use) and the view limits,
    and raises the error again. The caller's axes then look as before the call.

    Limitation: a colorbar placed with ``ax=`` changes the layout of the parent axes. The
    callers reject unknown colorbar keywords before drawing (see
    :data:`_COLORBAR_KEYWORDS`), but an invalid colorbar keyword value that Matplotlib
    rejects after placement can leave that layout change.
    """
    children = {id(child) for child in axes.get_children()}
    figure_axes = list(axes.figure.axes)
    three_d = isinstance(axes, Axes3D)
    data_limits = (
        [cast(Axes3D, axes).xy_dataLim.frozen(), cast(Axes3D, axes).zz_dataLim.frozen()]
        if three_d
        else [axes.dataLim.frozen()]
    )
    view_limits = [axes.get_xlim(), axes.get_ylim()]
    if three_d:
        view_limits.append(cast(Axes3D, axes).get_zlim())
    try:
        yield
    except BaseException:
        for child in axes.get_children():
            if id(child) not in children:
                child.remove()
        for extra in axes.figure.axes:
            if extra not in figure_axes:
                extra.remove()
        # The frozen copies keep ``minpos``; assigning them restores it too (Bbox.set does not).
        if three_d:
            cast(Axes3D, axes).xy_dataLim = data_limits[0]
            cast(Axes3D, axes).zz_dataLim = data_limits[1]
            cast(Axes3D, axes).set_zlim(view_limits[2], auto=None)
        else:
            axes.dataLim = data_limits[0]
        axes.set_xlim(view_limits[0], auto=None)
        axes.set_ylim(view_limits[1], auto=None)
        raise


def _add_colorbar(
    axes: Axes, collection: TrussLineCollection, options: ArtistOptions | None
) -> None:
    """Add a colorbar for a response collection, sized to the axes box by default.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two- or three-dimensional axes that hold ``collection``.
    collection : LineCollection or Line3DCollection
        Response-colored collection.
    options : mapping or None
        Keyword arguments for :meth:`matplotlib.figure.Figure.colorbar`.

    Returns
    -------
    None
        The colorbar is attached to ``collection`` (``collection.colorbar``).

    Notes
    -----
    A colorbar made with ``ax=axes`` spans the layout cell of the axes. When an equal aspect
    ratio makes the axes box flatter than its cell, that colorbar is several times taller
    than the drawing. An inset axes (``axes.inset_axes``) in axes coordinates follows the
    final box instead, and constrained layout reserves room for it.
    """
    caller = dict(options or {})
    figure = axes.figure
    if isinstance(axes, Axes3D):
        defaults: dict[str, object] = {"ax": axes, "shrink": 0.7, "pad": 0.1}
        figure.colorbar(collection, **cast(dict[str, Any], {**defaults, **caller}))
    elif _COLORBAR_PLACEMENT_OPTIONS & caller.keys():
        figure.colorbar(collection, **cast(dict[str, Any], {"ax": axes, **caller}))
    else:
        cax = axes.inset_axes((1.03, 0.0, 0.035, 1.0))
        figure.colorbar(collection, cax=cax, **cast(dict[str, Any], caller))


def _format_signed(values: FloatArray) -> list[str]:
    """Format values with one shared precision and an explicit sign as mathematical text.

    Parameters
    ----------
    values : ndarray of shape (n_values,)
        Finite values, such as the responses of all elements in one plot.

    Returns
    -------
    list of str
        One mathematical text per value, such as ``"$+1.25$"`` or ``"$-0.56$"``. The largest
        magnitude, rounded to three significant digits, sets one shared rounding position for
        all values: decimals, or tens and hundreds for magnitudes from 1000. When that rounded
        magnitude has a decimal exponent outside -3 to 4, every value is written as a multiple
        of its power of ten, such as ``"$-3.10 \\times 10^{5}$"``. A value that rounds to zero
        has no sign, such as ``"$0.00$"``. All-zero values give ``"$0$"``.

    Notes
    -----
    One shared number of decimals makes the labels of one plot comparable: a column of
    ``-1.50``, ``-0.56``, and ``+0.75`` reads as one precision. Mathematical text draws the
    minus sign from the math font, which Computer Modern text (``cmr10``) lacks, and it avoids
    Python's ``e`` notation in figures.
    """
    largest = float(np.max(np.abs(values)))
    if largest == 0.0:
        return ["$0$"] * len(values)
    # Round first: 9.999 becomes 10.0, so the exponent carries to the next power of ten.
    exponent = floor(log10(float(f"{largest:.2e}")))
    if -3 <= exponent <= 4:
        position = 2 - exponent
        rounded, decimals, suffix = np.round(values, position), max(position, 0), ""
    else:
        rounded, decimals = np.round(values / 10.0**exponent, 2), 2
        suffix = f" \\times 10^{{{exponent}}}"
    # A value that rounds to zero gets no sign, also when it was negative (no "-0.00").
    signs = ["+" if value > 0.0 else "-" if value < 0.0 else "" for value in rounded]
    return [
        f"${sign}{abs(value):.{decimals}f}{suffix}$"
        for sign, value in zip(signs, rounded, strict=True)
    ]


def _default_marker(number_elements: int) -> dict[str, object]:
    """Return the default endpoint-marker options for a truss of a given size.

    Parameters
    ----------
    number_elements : int
        Number of truss elements.

    Returns
    -------
    dict[str, object]
        Circle markers of ``DEFAULT_MARKER_SIZE`` points for at most ``DENSE_ELEMENT_COUNT``
        elements; otherwise ``{"marker": None}``, which draws no markers. Caller options
        override these values.
    """
    if number_elements > DENSE_ELEMENT_COUNT:
        return {"marker": None}
    return {"marker": "o", "markersize": DEFAULT_MARKER_SIZE}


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


def _add_midpoint_labels(
    axes: Axes, segments: FloatArray, labels: list[str], options: ArtistOptions | None
) -> None:
    """Write one label per element at its segment midpoint with legible default text.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two- or three-dimensional destination of the labels.
    segments : ndarray of shape (n_elements, 2, dimension)
        Start and end coordinates of each element; the label sits at the midpoint.
    labels : list of str
        One text per element, such as bar numbers or response values.
    options : mapping or None
        Keyword arguments for ``axes.text`` that override the defaults: centered,
        ``"small"`` neutral grey text with a white outline (halo) of 2.5 points, drawn above
        the lines.

    Returns
    -------
    None
        The labels are added to ``axes``.
    """
    defaults: dict[str, object] = {
        "horizontalalignment": "center",
        "verticalalignment": "center",
        "fontsize": "small",
        "color": NEUTRAL_COLOR,
        "zorder": 3,
        "path_effects": [patheffects.withStroke(linewidth=2.5, foreground="white")],
    }
    text_options = cast(dict[str, Any], {**defaults, **(options or {})})
    for label, midpoint in zip(labels, np.mean(segments, axis=1), strict=True):
        cast(Any, axes).text(*midpoint, label, **text_options)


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
