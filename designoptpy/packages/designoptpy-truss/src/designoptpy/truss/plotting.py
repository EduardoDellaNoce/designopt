# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Plot truss geometry, deformation, element responses, supports, and loads with Matplotlib.

The functions create element line collections and optional endpoint markers on supplied
axes. They map areas to line widths and scalar responses to colors. A third function marks
the supports and draws the nodal loads as arrows, and a fourth ranks the element responses
as a sorted bar chart with the same colors. Each function validates
its inputs and builds its line collections before it adds anything to the axes. An invalid
input therefore leaves the caller's axes unchanged.

The structure figure (:func:`plot_truss_structure`) combines these parts for a truss
definition with movable nodes: an initial truss, an optimized truss, many sampled trusses
(:func:`plot_truss_samples`), their magnified deformed copies, a support wall
(:func:`plot_truss_wall`), the applied loads, and a legend.

The functions keep the font and sizes of the caller's axes and use the color roles of
:mod:`designoptpy.core.plotting.style`: Tol blue for the main geometry, light grey for a
reference geometry, and colormaps without green or red, because green and red
mean good and bad designs in every DesignOptPy figure.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from math import floor, isfinite, log10, trunc
from typing import Any, Literal, TypedDict, cast

import numpy as np
from matplotlib import patheffects
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backend_bases import RendererBase
from matplotlib.cbook import normalize_kwargs
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import Colormap, Normalize, is_color_like, to_hex, to_rgba
from matplotlib.container import BarContainer
from matplotlib.font_manager import FontProperties
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.path import Path
from matplotlib.transforms import Bbox
from matplotlib.typing import ColorType, LineStyleType
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    IntArray,
    as_float_array,
    as_samples,
)
from designoptpy.core.choices import parse_choice
from designoptpy.core.plotting.style import (
    ITEM_COLORS,
    MAGNITUDE_COLORMAP,
    NEUTRAL_COLOR,
    PHASE_COLOR,
    SIGNED_COLORMAP,
    TOL_BRIGHT,
    is_light_color,
)
from designoptpy.core.validation import validate_integer
from designoptpy.truss.analysis import _validate_connectivity
from designoptpy.truss.models import TrussApplicationDefinition, movable_node_positions

type ArtistOptions = Mapping[str, object]
type TrussLineCollection = LineCollection | Line3DCollection
type MarkerPlan = tuple[IntArray, dict[str, Any]] | None
type TrussLayers = tuple[TrussLineCollection, TrussLineCollection | None]

DENSE_ELEMENT_COUNT = 60
"""Element count above which endpoint markers are off by default, so dense trusses stay legible."""

DEFAULT_MARKER_SIZE = 4.0
"""Default endpoint-marker size in points (marker width, as ``markersize`` of a line)."""

ZERO_RESPONSE_TOLERANCE = 1e-6
"""Share of the largest response magnitude up to which a response counts as zero.

A response within this tolerance is rounding noise of a zero-force member, so it gets no
sign cue (no dashes).
"""

REFERENCE_ZORDER = 1.5
"""Drawing order of the undeformed reference layer: behind the deformed lines (order 2)."""

REFERENCE_WIDTH_FACTOR = 0.5
"""Line-width factor of the undeformed reference geometry when a deformed geometry is drawn."""

REFERENCE_MARKER_FACTOR = 0.7
"""Endpoint-marker size factor of the undeformed reference geometry, so its joints stay small."""

FRAME_MARGIN_FRACTION = 0.03
"""Share of the largest coordinate span added around a two-dimensional truss in each direction.

The same length in both directions keeps thick bars and markers at the outer nodes clear of
the axes frame, also in the short direction of a flat truss.
"""

SUPPORT_MARKER_SIZE = 11.0
"""Support-triangle size in points (marker width, as ``markersize`` of a line)."""

SUPPORT_ZORDER = 1.6
"""Drawing order of supports and load arrows: above the undeformed reference (order 1.5) and
below the drawn result lines (order 2), so they never hide a result bar and the light reference
lines do not cross the arrowheads."""

LOAD_BAR_ANGLE = 15.0
"""Angle, in degrees, under which a load arrow counts as lying along a bar of its node."""

LOAD_LENGTH_FRACTION_3D = 0.16
"""Default arrow length of the largest load in 3-D, as a share of the largest coordinate span.

Perspective foreshortens arrows that point toward the viewer, and a node marker can cover a
short arrowhead, so 3-D arrows default to twice the 2-D length.
"""

LABEL_LIST_LIMIT = 6
"""Most element numbers in the one label of an end of a dense ranking.

More tied numbers are counted ("and 94 more") instead of listed, so the label stays inside
the axes.
"""

LABEL_FIT_FACTOR = 1.5
"""Smallest ratio of bar width to text height at which a ranking writes numbers inside bars."""

LABEL_HEADROOM = 0.1
"""Share of the response range added beyond labeled bar ends in a response ranking."""

LOAD_TIP_GAP_3D = 0.1
"""Share of its length by which a 3-D load arrow stops short of its node, so the node marker
does not cover the arrowhead."""

LOAD_LENGTH_FRACTION = 0.08
"""Default arrow length of the largest load, as a share of the largest coordinate span."""

FLAT_TRUSS_RATIO = 0.35
"""Height-to-width ratio of the node coordinates below which a 2-D truss counts as flat.

A flat truss gets its default colorbar above the drawing, horizontal, instead of at its side.
"""

COLORBAR_MINIMUM_LENGTH = 1.6
"""Smallest length, in inches, of the default two-dimensional response colorbar."""

COLORBAR_WIDTH = 0.14
"""Width, in inches, of the default two-dimensional response colorbar."""

COLORBAR_GAP = 0.12
"""Gap, in inches, between the axes box and the default two-dimensional response colorbar."""

STRUCTURE_DEFORMATION_SCALE = 25.0
"""Default displacement magnification of the structure figure and of sampled trusses.

Truss displacements are often a small fraction of the bar lengths. A magnification of 25
makes them visible without hiding the undeformed shape.
"""

STRUCTURE_MAXIMUM_LINEWIDTH = 3.0
"""Default width, in points, of the largest area in the structure figure."""

WALL_MARGIN_FRACTION = 0.1
"""Two-dimensional wall margin beyond the covered nodes, as a share of their coordinate range."""

WALL_MARGIN_FRACTION_3D = 0.5
"""Three-dimensional wall margin beyond the covered nodes, as a share of each coordinate range.

A three-dimensional wall needs a wider margin than a two-dimensional one, so it reads as a
plane and not as a patch behind the supports in a perspective view.
"""

WALL_LINEWIDTH = 8.0
"""Width, in points, of the two-dimensional wall line."""

WALL_FACE_ALPHA = 0.4
"""Opacity of the face of the three-dimensional wall, so the trusses behind it stay visible."""

WALL_ZORDER = 0.9
"""Drawing order of the two-dimensional wall: below every truss artist (order 1.5 and above)."""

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
# Opaque rounded white box behind value labels and bar numbers. The padding of 0.25 times the
# font size keeps dash ends away from a minus sign; opacity keeps no tinted bar behind the text.
_LABEL_BOX: dict[str, object] = {
    "path_effects": None,
    "bbox": {"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "none"},
}
_NUMBER_BOX: dict[str, object] = {
    "path_effects": None,
    "bbox": {"boxstyle": "round,pad=0.1", "facecolor": "white", "edgecolor": "none"},
}
_MARKER_OPTION_NAMES = frozenset(
    {"marker", "markersize", "markerfacecolor", "markeredgecolor", "markeredgewidth", "markevery"}
)


class TrussDeformationOptions(TypedDict, total=False):
    """Keyword arguments of plot_truss_deformation for one truss of a structure figure.

    Every key is optional and has the meaning, the domain, and the default of the keyword of
    the same name of :func:`plot_truss_deformation`. :func:`plot_truss_structure` and
    :func:`plot_truss_samples` merge a caller mapping over their own defaults (see Notes). A
    mapping with another key raises ``TypeError`` before anything is drawn.

    Attributes
    ----------
    deformation_scale : float
        Finite magnification of the displacements.
    minimum_linewidth : float or None
        Finite nonnegative width, in points, of the smallest area; None maps zero area to zero
        width.
    maximum_linewidth : float
        Finite nonnegative width, in points, of the largest area.
    truss_options, undeformed_options, deformed_options : mapping or None
        Shared and layer-specific Matplotlib collection and marker options.
    show_bar_numbers : bool
        Write the one-based element numbers at the midpoints of the drawn result.
    bar_number_options : mapping or None
        Keyword arguments for ``axes.text`` of the bar numbers.

    Notes
    -----
    Merging a caller mapping over the defaults: a top-level key replaces its default. For
    ``truss_options``, the caller mapping is merged over the default mapping, so the other
    default keys stay. A caller key wins also through an alias, for example ``color`` over a
    default ``colors``, because aliases are resolved in order, defaults first.
    """

    deformation_scale: float
    minimum_linewidth: float | None
    maximum_linewidth: float
    truss_options: ArtistOptions | None
    undeformed_options: ArtistOptions | None
    deformed_options: ArtistOptions | None
    show_bar_numbers: bool
    bar_number_options: ArtistOptions | None


_DEFORMATION_OPTION_NAMES = TrussDeformationOptions.__optional_keys__
# Defaults of the optimized and sampled trusses of a structure figure.
_STRUCTURE_OPTIONS: TrussDeformationOptions = {
    "deformation_scale": STRUCTURE_DEFORMATION_SCALE,
    "maximum_linewidth": STRUCTURE_MAXIMUM_LINEWIDTH,
}
# The initial truss is the light grey reference of the structure figure.
_INITIAL_OPTIONS: TrussDeformationOptions = {
    **_STRUCTURE_OPTIONS,
    "truss_options": {"colors": PHASE_COLOR},
}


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
        Label one-based element indices at the midpoints of the drawn result: the deformed
        geometry when displacements are supplied, otherwise the undeformed geometry.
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
    the area-scaled widths, with joints of ``REFERENCE_MARKER_FACTOR`` (0.7) times the marker
    size, dashed for at most ``DENSE_ELEMENT_COUNT`` (60) elements and solid
    for denser trusses, where short dashes would break up into speckle. Color, lightness, width,
    and line style tell the two apart, also in grayscale. Endpoint markers are opaque circles of
    ``DEFAULT_MARKER_SIZE`` (4 points) for at most ``DENSE_ELEMENT_COUNT`` elements; denser
    trusses have no default markers. Bar numbers are small neutral grey text on a tight, opaque
    rounded white box (padding 0.1 times the font size), which hides the bar under a number of
    any width and leaves short gaps in the bars.
    With displacements, they sit at the midpoints of the deformed bars, above all lines, so
    no deformed line crosses a number; the bar order is the same in both geometries.

    The function keeps the aspect ratio of ``axes``. Call ``axes.set_aspect("equal")`` to show
    the true proportions of the truss, also on three-dimensional axes. On two-dimensional axes,
    the data limits include a frame margin of ``FRAME_MARGIN_FRACTION`` (3 %) of the largest
    coordinate span on every side, so thick bars at the outer nodes stay clear of the frame.
    Mark supports and loads with :func:`plot_truss_supports_and_loads`.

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
        "markersize": REFERENCE_MARKER_FACTOR * DEFAULT_MARKER_SIZE,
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

    layers = []
    for coordinates, style, specific_options in shapes:
        # Defaults first, then the layer style, then the caller's shared and layer options.
        options = _merge_options(
            _default_marker(len(indices)), style, truss_options, specific_options
        )
        options.setdefault("linewidths", linewidths)
        segments = coordinates[indices]
        layers.append((segments, *_build_layer(segments, options)))

    with _undo_on_failure(axes):
        for segments, collection, markers in layers:
            _draw_layer(axes, segments, collection, markers)
        if show_bar_numbers:
            numbers = [str(number) for number in range(1, len(indices) + 1)]
            # An opaque box hides the bar under a number of any width. Bar numbers have no minus
            # sign, so their box is tighter than the box of the value labels.
            number_options = {**_NUMBER_BOX, **(bar_number_options or {})}
            # The numbers sit on the result (the last layer), so no result line crosses them.
            _add_midpoint_labels(axes, layers[-1][0], numbers, number_options)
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
    signed_scale: bool | None = None,
    show_values: bool = False,
    value_options: ArtistOptions | None = None,
    value_orientation: Literal["horizontal", "along"] = "horizontal",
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
        Matplotlib line style of the elements with a negative response; for axial forces with
        tension positive, compression is dashed. A response within ``ZERO_RESPONSE_TOLERANCE``
        (``1e-6``) times the largest magnitude counts as zero and stays solid, so rounding
        noise of a zero-force member gets no sign. All other elements stay solid. The style is
        a second cue for the sign, because both ends of the diverging colormap are dark and
        look alike in grayscale. None draws every element solid. A ``linestyles`` option
        replaces this choice.
    include_zero : bool, default=True
        For a sequential (one-sign) scale, extend the color scale to zero, so the color of
        each element is proportional to its magnitude. False uses the observed minimum and
        maximum, for quantities with a meaningful offset.
    signed_scale : bool or None, default=None
        Whether the color scale is the diverging scale of a signed quantity, symmetric about
        zero. None selects it when the responses have both signs. True selects it always, for
        a signed quantity such as an axial force whose values happen to have one sign: zero
        stays neutral grey and compression stays blue, as in plots with both signs. False
        selects the sequential scale always.
    show_values : bool, default=False
        Write each signed response value at its element midpoint. The text gives a second cue
        for the sign that survives grayscale printing. Use it for small trusses.
    value_options : mapping, optional
        Keyword arguments for ``axes.text`` that override the defaults of the value labels.
    value_orientation : {"horizontal", "along"}, default="horizontal"
        Direction of the value labels on two-dimensional axes. ``"horizontal"`` is fastest to
        read. ``"along"`` turns each label to the direction of its bar (kept upright), so
        labels of neighboring inclined bars do not collide in a narrow figure, such as one
        column of a paper. A ``rotation`` entry in ``value_options`` replaces this choice.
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
    Default color scale: when the responses have both signs (or ``signed_scale=True``), the
    scale is symmetric about zero, from ``-max(|response|)`` to ``+max(|response|)``, and uses
    the diverging :data:`~designoptpy.core.plotting.style.SIGNED_COLORMAP`. Zero then has the
    same neutral grey in every plot, and equal magnitudes of opposite sign have equally strong
    colors. Otherwise, the
    responses have one sign (or ``signed_scale=False``) and use the sequential
    :data:`~designoptpy.core.plotting.style.MAGNITUDE_COLORMAP`. The scale runs from zero to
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
    axes box with the same height as the box, but at least ``COLORBAR_MINIMUM_LENGTH`` (1.6
    inches); a longer bar is centered on the box. A tall truss therefore gets no colorbar
    taller than its drawing. A flat truss, with a height below ``FLAT_TRUSS_RATIO`` (0.35)
    times its width, gets a horizontal colorbar above the axes instead (Matplotlib placement
    ``location="top"``, ``shrink=0.6``, ``aspect=30``): an equal-aspect flat truss leaves
    little height for a vertical scale but free width above it. With constrained layout and
    ``axes.set_aspect("equal")``, give the figure a height that suits the truss; otherwise the
    aspect ratio shrinks the box inside its layout cell and leaves empty bands. On
    three-dimensional axes, the defaults are ``shrink=0.7`` and ``pad=0.1``, which keep
    the colorbar clear of the z-axis label. On two-dimensional axes, a placement entry in
    ``colorbar_options`` (``location``, ``orientation``, ``cax``, ``ax``, ``shrink``, ``pad``,
    ``fraction``, ``aspect``, ``anchor``, or ``panchor``) selects Matplotlib's own placement
    instead, so that the entry takes effect.

    Value labels have a sign and one shared number of decimals, which gives the largest
    magnitude three significant digits. They are mathematical text, centered on
    the element midpoints in small neutral grey text on an opaque rounded white box.
    The box covers the bar under the text, also where the bar is wider than a text outline.
    The box padding of 0.25 times the font size keeps the end of a dash away from a minus
    sign. See ``value_orientation`` for the direction of the labels.

    ``plot_options`` and direct keyword options accept the same names and aliases as
    :func:`plot_truss_deformation`; direct options take precedence. A linewidth option
    overrides area scaling. The data limits get the same frame margin as in
    :func:`plot_truss_deformation`.
    """
    positions, indices = _geometry(node_positions, connectivity)
    _validate_axes_dimension(axes, positions.shape[1])
    response = as_float_array(element_response, name="element_response").reshape(-1)
    if response.size != len(indices) or np.any(~np.isfinite(response)):
        raise ValueError("element_response must be finite with one value per element")
    value_orientation = parse_choice(
        value_orientation, ("horizontal", "along"), name="value_orientation"
    )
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
    signed = lower < 0.0 < upper if signed_scale is None else signed_scale
    if lower < 0.0 and negative_linestyle is not None:
        # A response within the tolerance is rounding noise of a zero-force member.
        zero_limit = ZERO_RESPONSE_TOLERANCE * float(np.max(np.abs(response)))
        options.setdefault(
            "linestyles",
            [negative_linestyle if value < -zero_limit else "-" for value in response],
        )
    default_cmap, default_norm = _response_color_scale(
        response, signed=signed, include_zero=include_zero
    )
    options.setdefault("cmap", default_cmap)
    options.setdefault("norm", default_norm)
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
            value_orientation,
            show_colorbar,
            colorbar_options,
        )
    return collection


def plot_truss_response_ranking(
    axes: Axes,
    element_response: ArrayLike,
    *,
    limit: float | None = None,
    signed_scale: bool | None = None,
    include_zero: bool = True,
    label_extremes: int = 3,
    bar_options: ArtistOptions | None = None,
) -> BarContainer:
    """Plot the element responses sorted from smallest to largest, one bar per element.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two-dimensional destination.
    element_response : array_like of shape (n_elements,)
        Finite scalar response of each element, such as the axial force.
    limit : float, optional
        Positive finite limit drawn as a dashed reference line at ``+limit`` and, for a
        diverging (signed) scale, also at ``-limit``, above the bars with a thin white casing.
        None draws no limit line.
    signed_scale, include_zero : bool or None, and bool
        Color-scale choices, the same as in :func:`plot_truss_element_response`, so a bar has
        the color of its element in a response plot of the same data.
    label_extremes : int, default=3
        Number of extreme bars that get their one-based element number written at the bar
        end: at both ends of the ranking for a diverging (signed) scale, and at the end of
        the largest magnitude for a sequential scale. Zero writes no numbers. For at most
        ``DENSE_ELEMENT_COUNT`` bars, when a bar is at least ``LABEL_FIT_FACTOR`` (1.5) times
        as wide as the text height, each number is written inside its bar, along the bar, in
        white (dark grey on a light bar): the labeled bars are the longest, and numbers of
        neighboring bars cannot merge. Otherwise the numbers sit above the bar ends,
        neighbors alternate between two heights, and the data limits extend by
        ``LABEL_HEADROOM`` (10 %) of the response range, so the numbers stay inside the axes.
        In a dense ranking (more than ``DENSE_ELEMENT_COUNT`` bars), a bar is narrower than
        one digit, so each end gets one label that lists its numbers in rank order, left to
        right like the bars, for example ``"108, 109, 110"``, aligned inward at the extreme
        bar. Ties are included: a bar within ``ZERO_RESPONSE_TOLERANCE`` (1e-6) times the
        largest magnitude of the last labeled response of an end is named too, so an end can
        name more than ``label_extremes`` bars; a dense label lists at most
        ``LABEL_LIST_LIMIT`` (6) numbers and counts the rest ("and 94 more"). When the two
        ends overlap (few bars), each element is named once. A number goes inside its bar
        only when the bar is at least half as long as the longest bar; otherwise it sits
        outside, in dark grey.
    bar_options : mapping, optional
        Keyword arguments for :meth:`matplotlib.axes.Axes.bar` that override the defaults.

    Returns
    -------
    matplotlib.container.BarContainer
        The bars, in rank order; bar ``k`` shows the ``k``-th smallest response.

    Raises
    ------
    ValueError
        If the responses are empty or not finite, ``limit`` is not positive and finite, or
        ``label_extremes`` is negative. These checks run before anything is added to
        ``axes``.

    Notes
    -----
    A response plot of a dense truss shows the spatial pattern but not the distribution: how
    many bars are in tension, how many in compression, and how many exceed a limit. The
    ranking shows that distribution independently of the drawing density. The sign reads from
    the bar direction (below or above the zero line), so it needs no color; the colors repeat
    the color scale of the response plot. The bars are 0.8 ranks wide for at most
    ``DENSE_ELEMENT_COUNT`` (60) elements and touch each other (width 1) for more, which keeps
    a dense ranking a continuous profile. The zero line is thin dark grey, and the element
    numbers of the extremes connect the ranking to the bar numbers of
    :func:`plot_truss_deformation`. The function sets no axis labels; a typical x label is
    "bar rank (sorted by response)".
    """
    response = as_float_array(element_response, name="element_response").reshape(-1)
    if response.size == 0 or np.any(~np.isfinite(response)):
        raise ValueError("element_response must be nonempty and finite")
    if limit is not None and (not np.isfinite(limit) or limit <= 0.0):
        raise ValueError("limit must be positive and finite")
    count = validate_integer(label_extremes, "label_extremes", minimum=0)
    lower, upper = float(np.min(response)), float(np.max(response))
    signed = lower < 0.0 < upper if signed_scale is None else signed_scale
    cmap, norm = _response_color_scale(response, signed=signed, include_zero=include_zero)
    order = np.argsort(response, kind="stable")
    ranked = response[order]
    ranks = np.arange(1, response.size + 1)
    dense = response.size > DENSE_ELEMENT_COUNT
    defaults: dict[str, object] = {
        "width": 1.0 if dense else 0.8,
        "color": cmap(norm(ranked)),
        "linewidth": 0.0,
        "label": "_nolegend_",
    }
    options = cast(dict[str, Any], {**defaults, **normalize_kwargs(dict(bar_options or {}), Patch)})
    with _undo_on_failure(axes):
        bars = axes.bar(ranks, ranked, **options)
        axes.axhline(0.0, color=NEUTRAL_COLOR, linewidth=0.8, zorder=2.5)
        if limit is not None:
            for level in (limit, -limit) if signed else (limit,):
                # Above the bars: the line must stay visible where bars exceed it.
                # A thin white casing keeps the dashes visible over dark bars.
                axes.axhline(
                    level,
                    color=NEUTRAL_COLOR,
                    linewidth=1.0,
                    linestyle="--",
                    zorder=2.6,
                    path_effects=[patheffects.withStroke(linewidth=2.6, foreground="white")],
                )
        # Signed scale: both ends are extremes (compression and tension). Sequential scale:
        # only the end with the largest magnitude is.
        large_end = range(max(response.size - count, 0), response.size)
        small_end = range(min(count, response.size))
        if not signed and abs(lower) > abs(upper):
            large_end, small_end = small_end, range(0)
        elif not signed:
            small_end = range(0)
        # Ties: a bar whose response is within ZERO_RESPONSE_TOLERANCE times the largest
        # magnitude of the last labeled response of an end is named too. Equal responses, for
        # example of symmetric bars, then get their numbers together, and rounding noise does
        # not pick one of them.
        tie = ZERO_RESPONSE_TOLERANCE * float(np.max(np.abs(response)))
        ends = []
        for end in (small_end, large_end):
            if len(end) and end.start == 0:
                stop = end.stop
                while stop < response.size and ranked[stop] <= ranked[end.stop - 1] + tie:
                    stop += 1
                end = range(0, stop)
            elif len(end):
                start = end.start
                while start > 0 and ranked[start - 1] >= ranked[end.start] - tie:
                    start -= 1
                end = range(start, response.size)
            ends.append(end)
        small_end, large_end = ends
        if len(small_end) and len(large_end):
            # Few bars: the two ends can overlap; each element is named once.
            large_end = range(max(large_end.start, small_end.stop), large_end.stop)
        # Numbers go inside the bars only when a bar is clearly wider than the text height.
        # 4. The narrowest drawn bar decides, so a caller width per bar works too.
        narrowest = min(abs(float(bar.get_width())) for bar in bars)
        inside = not dense and _bars_hold_labels(axes, response.size, narrowest)
        # 5. A number inside a bar needs a long bar: it is written along the bar, in white on
        # a dark bar. Shorter bars (for example zero responses) get their number outside.
        long_bar = 0.5 * float(np.max(np.abs(response)))
        outside = not inside  # becomes True when any number is placed outside its bar
        for end in (small_end, large_end):
            if dense and len(end):
                # Dense bars are narrower than one digit, so separate numbers would overlap.
                # One label per end lists the numbers in rank order, left to right like the
                # bars, so the number nearest the extreme bar names it. The label is aligned
                # inward at the extreme bar so it stays inside the axes.
                outer = 0 if 0 in end else response.size - 1
                value = float(ranked[outer])
                numbers = [str(int(order[position]) + 1) for position in end]
                extra = len(numbers) - LABEL_LIST_LIMIT
                if extra > 0 and outer == 0:
                    numbers = [*numbers[:LABEL_LIST_LIMIT], f"and {extra} more"]
                elif extra > 0:
                    numbers = [f"{extra} more", *numbers[-LABEL_LIST_LIMIT:]]
                axes.annotate(
                    ", ".join(numbers),
                    (float(ranks[outer]), value),
                    xytext=(2.0 if outer == 0 else -2.0, 3.0 if value >= 0.0 else -3.0),
                    textcoords="offset points",
                    ha="left" if outer == 0 else "right",
                    va="bottom" if value >= 0.0 else "top",
                    fontsize="small",
                    color=NEUTRAL_COLOR,
                )
                continue
            for step, position in enumerate(end):
                value = float(ranked[position])
                if inside and abs(value) >= long_bar > 0.0:
                    # A separate bar has room for its number inside, written along the bar: the
                    # labeled bars are the longest, and numbers of neighbors cannot merge.
                    face = to_hex(bars[position].get_facecolor())
                    axes.annotate(
                        str(int(order[position]) + 1),
                        (float(ranks[position]), value),
                        xytext=(0.0, -3.0 if value >= 0.0 else 3.0),
                        textcoords="offset points",
                        ha="center",
                        va="top" if value >= 0.0 else "bottom",
                        rotation=90.0,
                        fontsize="x-small",
                        color=NEUTRAL_COLOR if is_light_color(face) else "white",
                    )
                    continue
                # Narrow or short bars: neighboring numbers above the bars alternate between
                # two heights.
                outside = True
                offset = 3.0 + 9.0 * (step % 2)
                axes.annotate(
                    str(int(order[position]) + 1),
                    (float(ranks[position]), value),
                    xytext=(0.0, offset if value >= 0.0 else -offset),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if value >= 0.0 else "top",
                    fontsize="small",
                    color=NEUTRAL_COLOR,
                )
        axes.set_xlim(0.5 - 0.5 * float(dense), response.size + 0.5 + 0.5 * float(dense))
        if count and outside:
            # Headroom beyond the labeled ends keeps the element numbers inside the axes.
            span = max(upper - min(lower, 0.0), max(upper, 0.0) - lower, abs(upper), abs(lower))
            reach = [max(upper, 0.0) + LABEL_HEADROOM * span]
            if lower < 0.0:
                reach.append(lower - LABEL_HEADROOM * span)
            axes.update_datalim([(1.0, value) for value in reach])
            axes.autoscale_view(scalex=False)
    return bars


def plot_truss_supports_and_loads(
    axes: Axes,
    node_positions: ArrayLike,
    prescribed_displacements: ArrayLike | None = None,
    node_forces: ArrayLike | None = None,
    *,
    connectivity: ArrayLike | None = None,
    load_length: float | None = None,
    support_options: ArtistOptions | None = None,
    load_options: ArtistOptions | None = None,
) -> tuple[list[PathCollection], list[Artist]]:
    """Mark the supported nodes and draw the applied nodal loads as arrows.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two- or three-dimensional destination matching the node coordinates.
    node_positions : array_like of shape (n_nodes, 2 or 3)
        Undeformed finite node coordinates.
    prescribed_displacements : array_like of shape (n_nodes, 2 or 3), optional
        Supports in the convention of :class:`designoptpy.truss.TrussModel`: Boolean True, or
        a finite number, marks a prescribed coordinate; False or NaN marks a free one.
        Infinite values raise ``ValueError``. None draws no supports.
    node_forces : array_like of shape (n_nodes, 2 or 3), optional
        Finite applied nodal loads. None or all-zero loads draw no arrows.
    connectivity : array_like of shape (n_elements, 2), optional
        Element node pairs, starting at index zero for the first node. With connectivity, an
        arrow that would lie along a bar of its node starts at the node instead (see Notes).
    load_length : float, optional
        Positive finite length, in coordinate units, of the arrow of the largest load. None
        uses ``LOAD_LENGTH_FRACTION`` (0.08) times the largest coordinate span, or
        ``LOAD_LENGTH_FRACTION_3D`` (0.16) on three-dimensional axes, where an arrow stops
        ``LOAD_TIP_GAP_3D`` (10 %) of its length short of the node, so the node marker does
        not cover the arrowhead.
    support_options : mapping, optional
        Keyword arguments for ``axes.scatter`` that override the support-marker defaults, for
        both support kinds.
    load_options : mapping, optional
        Keyword arguments that override the arrow defaults: for
        :class:`matplotlib.patches.FancyArrowPatch` on two-dimensional axes and for
        :meth:`mpl_toolkits.mplot3d.axes3d.Axes3D.quiver` on three-dimensional axes.

    Returns
    -------
    supports : list of matplotlib.collections.PathCollection
        Zero, one, or two marker collections: fully supported nodes, then partly supported
        nodes. Empty kinds are omitted.
    loads : list of matplotlib.artist.Artist
        One arrow patch per loaded node on two-dimensional axes, or one line collection of
        all arrows on three-dimensional axes. Empty without loads.

    Raises
    ------
    ValueError
        If the coordinates, supports, loads, or ``load_length`` are invalid, or the axes type
        does not match the coordinates. These checks run before anything is added to ``axes``.

    Notes
    -----
    Supports: a node with every coordinate prescribed (a pinned support) gets a filled dark
    grey (``NEUTRAL_COLOR``) triangle; a node with only some coordinates prescribed (a roller
    support) gets an open triangle with a dark grey outline. The fill tells the two kinds
    apart also in grayscale. The apex of each triangle touches the node and the triangle
    hangs below it, so the node and its bars stay visible. The default labels are
    ``"pinned support"`` and ``"roller support"``, so ``axes.legend()`` lists them.

    Loads: each arrow ends at its node and points in the load direction (the arrow pushes on
    the node). The arrow lengths are proportional to the load magnitudes; the largest load has
    length ``load_length``. With ``connectivity``, an arrow whose shaft would lie along a bar
    that meets the node (within ``LOAD_BAR_ANGLE``, 15 degrees) starts at the node and points
    away from it (the arrow pulls on the node), so the bar does not hide it. Both forms show
    the same force direction.
    The arrows are dark grey, because a load is an input of the analysis, not a result. A
    caller states the load magnitudes, for example in a legend entry or a note.

    The supports and arrows lie below the result lines (``zorder`` 1.6, below 2), so they never
    hide a result bar, and above the light undeformed reference (1.5), so its lines do not
    cross the arrowheads. The data limits grow to include the arrow tails (on two-dimensional
    axes with the same frame margin as the truss plots).
    """
    positions = as_samples(node_positions, name="node_positions")
    if positions.shape[1] not in (2, 3):
        raise ValueError("node_positions must have two or three columns")
    _validate_axes_dimension(axes, positions.shape[1])
    supported = np.zeros(positions.shape, dtype=bool)
    if prescribed_displacements is not None:
        values = np.asarray(prescribed_displacements)
        if values.shape != positions.shape:
            raise ValueError("prescribed_displacements must match node_positions")
        if values.dtype == np.bool_:
            supported = values
        else:
            numbers = as_float_array(values, name="prescribed_displacements")
            if np.any(np.isinf(numbers)):
                raise ValueError("prescribed_displacements must be finite or NaN (free)")
            supported = np.isfinite(numbers)
    forces = np.zeros_like(positions)
    if node_forces is not None:
        forces = as_samples(node_forces, name="node_forces")
        if forces.shape != positions.shape:
            raise ValueError("node_forces must match node_positions")
    indices = (
        None
        if connectivity is None
        else _validate_connectivity(connectivity, len(positions), require_distinct_nodes=False)
    )
    three_d = isinstance(axes, Axes3D)
    loaded, starts, ends, pulls = _load_arrows(positions, forces, indices, load_length, three_d)
    vectors = ends - starts

    marker = MarkerStyle(Path([(0.0, 0.0), (-0.6, -1.0), (0.6, -1.0), (0.0, 0.0)], closed=True))
    support_defaults: dict[str, object] = {
        "marker": marker,
        "s": SUPPORT_MARKER_SIZE**2,
        "edgecolors": NEUTRAL_COLOR,
        "linewidths": 1.0,
        "zorder": SUPPORT_ZORDER,
    }
    full = np.all(supported, axis=1)
    kinds = [
        (full, {"facecolors": NEUTRAL_COLOR, "label": "pinned support"}),
        (np.any(supported, axis=1) & ~full, {"facecolors": "white", "label": "roller support"}),
    ]
    supports: list[PathCollection] = []
    loads: list[Artist] = []
    with _undo_on_failure(axes):
        for mask, kind in kinds:
            if np.any(mask):
                options = normalize_kwargs({**support_defaults, **kind}, PathCollection)
                caller = normalize_kwargs(dict(support_options or {}), PathCollection)
                if "color" in caller:
                    options.pop("facecolor", None)
                    options.pop("edgecolor", None)
                options = cast(dict[str, Any], {**options, **caller})
                if three_d:
                    options.setdefault("depthshade", False)
                supports.append(cast(Any, axes).scatter(*positions[mask].T, **options))
        if loaded.size and three_d:
            arrows = {
                "color": NEUTRAL_COLOR,
                "linewidth": 1.2,
                "arrow_length_ratio": 0.25,
                "zorder": SUPPORT_ZORDER,
                **(load_options or {}),
            }
            # A 3-D arrow cannot stop at the edge of the node marker in display units, so it
            # stops short of the node by a share of its length; the head stays visible.
            tip_gap = LOAD_TIP_GAP_3D * vectors
            tails = np.where(pulls[:, None], starts + tip_gap, starts)
            loads.append(
                cast(Axes3D, axes).quiver(*tails.T, *(vectors - tip_gap).T, **cast(Any, arrows))
            )
        elif loaded.size:
            arrows = {
                "arrowstyle": "-|>",
                "mutation_scale": 10.0,
                "color": NEUTRAL_COLOR,
                "linewidth": 1.2,
                "zorder": SUPPORT_ZORDER,
            }
            for start, end, pull in zip(starts, ends, pulls, strict=True):
                # The arrow stops at the edge of the node marker, not at its center.
                gap = {"shrinkA": 0.0, "shrinkB": 0.0}
                gap["shrinkA" if pull else "shrinkB"] = 0.5 * DEFAULT_MARKER_SIZE
                options = cast(Any, {**arrows, **gap, **(load_options or {})})
                arrow = FancyArrowPatch(tuple(start), tuple(end), **options)
                axes.add_patch(arrow)
                loads.append(arrow)
        _autoscale(axes, np.vstack([positions, starts, ends]))
    return supports, loads


def plot_truss_wall(
    axes: Axes,
    node_positions: ArrayLike,
    *,
    supported: ArrayLike | None = None,
    position: float = 0.0,
    margin_fraction: float | None = None,
    wall_options: ArtistOptions | None = None,
) -> Line2D | Poly3DCollection:
    """Draw an illustrative support wall in the plane ``x = position``.

    The wall marks where a structure is supported, for example a truss fixed to a building.
    It is an illustration: it does not model support constraints. On two-dimensional axes the
    wall is a thick line; on three-dimensional axes it is a translucent rectangle.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two- or three-dimensional destination matching the node coordinates.
    node_positions : array_like of shape (n_nodes, 2 or 3)
        Finite truss node coordinates, at least one node.
    supported : array_like of bool, shape (n_nodes,), optional
        Mask of the nodes that the wall must cover. None, or a mask without True, covers all
        nodes.
    position : float, default=0.0
        Finite x coordinate of the wall plane.
    margin_fraction : float or None, default=None
        Finite nonnegative margin beyond the covered nodes, as a share of their coordinate
        range. None uses ``WALL_MARGIN_FRACTION`` (0.1) in 2-D and ``WALL_MARGIN_FRACTION_3D``
        (0.5) in 3-D.
    wall_options : mapping, optional
        Keyword arguments that override the defaults: of
        :class:`matplotlib.lines.Line2D` in 2-D and of
        :class:`mpl_toolkits.mplot3d.art3d.Poly3DCollection` in 3-D. Matplotlib aliases such
        as ``lw`` and ``fc`` are accepted.

    Returns
    -------
    matplotlib.lines.Line2D or mpl_toolkits.mplot3d.art3d.Poly3DCollection
        The wall line (2-D) or the wall rectangle (3-D), with the label ``"support wall"``.

    Raises
    ------
    ValueError
        If the coordinates are not finite or do not have two or three columns, ``supported``
        is not a Boolean mask with one value per node, ``position`` is not finite,
        ``margin_fraction`` is negative or not finite, the axes type does not match the
        coordinates, or the wall extent leaves the floating-point range. These checks run
        before anything is added to ``axes``.

    Notes
    -----
    Extent: for each axis parallel to the wall (y in 2-D; y and z in 3-D), let ``lo`` and
    ``hi`` be the smallest and largest coordinates of the covered nodes and ``r = hi - lo``.
    If ``r`` is zero, ``r`` is the largest coordinate span of all nodes, or one when all nodes
    coincide. The wall spans ``[lo - f r, hi + f r]`` with the margin fraction ``f``. A truss
    supported at y and z in [0, 1] gets the wall [-0.1, 1.1] in 2-D and [-0.5, 1.5] squared in
    3-D. The rule scales with the size of the truss, so the wall fits trusses of any unit.

    Default look: 2-D, a dark grey (``NEUTRAL_COLOR``) line of ``WALL_LINEWIDTH`` (8 points)
    with butt caps at ``WALL_ZORDER`` (0.9), below every truss artist. 3-D, a light grey
    (``PHASE_COLOR``) face of opacity ``WALL_FACE_ALPHA`` (0.4) with a dark grey edge of
    1 point; a white face would be invisible on a white background. The data limits include
    the wall, in 2-D with the frame margin of the truss plots.
    """
    positions = as_samples(node_positions, name="node_positions")
    if not len(positions) or positions.shape[1] not in (2, 3):
        raise ValueError("node_positions must hold at least one node with two or three columns")
    mask = None
    if supported is not None:
        mask = np.asarray(supported)
        if mask.dtype != np.bool_ or mask.shape != (len(positions),):
            raise ValueError("supported must be a Boolean mask with one value per node")
    wall = float(position)
    if not isfinite(wall):
        raise ValueError("position must be finite")
    if margin_fraction is not None and not (isfinite(margin_fraction) and margin_fraction >= 0.0):
        raise ValueError("margin_fraction must be finite and nonnegative")
    _validate_axes_dimension(axes, positions.shape[1])
    extent = _wall_extent(positions, mask, margin_fraction)
    if positions.shape[1] == 2:
        ((lower, upper),) = extent
        line_defaults: dict[str, object] = {
            "color": NEUTRAL_COLOR,
            "linewidth": WALL_LINEWIDTH,
            "solid_capstyle": "butt",
            "zorder": WALL_ZORDER,
            "label": "support wall",
        }
        style = {**line_defaults, **normalize_kwargs(dict(wall_options or {}), Line2D)}
        line = Line2D([wall, wall], [lower, upper], **style)
        with _undo_on_failure(axes):
            axes.add_line(line)
            _autoscale(axes, np.array([[wall, lower], [wall, upper]]))
        return line
    (y0, y1), (z0, z1) = extent
    corners = np.array([[wall, y0, z0], [wall, y1, z0], [wall, y1, z1], [wall, y0, z1]])
    face_defaults: dict[str, object] = {
        "facecolor": to_rgba(PHASE_COLOR, WALL_FACE_ALPHA),
        "edgecolor": NEUTRAL_COLOR,
        "linewidth": 1.0,
        "label": "support wall",
    }
    style = {**face_defaults, **normalize_kwargs(dict(wall_options or {}), Poly3DCollection)}
    surface = Poly3DCollection([corners], **style)
    with _undo_on_failure(axes):
        cast(Axes3D, axes).add_collection3d(surface)
        _autoscale(axes, corners)
    return surface


def plot_truss_samples(
    axes: Axes,
    definition: TrussApplicationDefinition,
    designs: ArrayLike,
    *,
    node_displacements: ArrayLike | None = None,
    colors: Sequence[ColorType] | None = None,
    cross_section_areas: ArrayLike = 1.0,
    options: TrussDeformationOptions | None = None,
) -> list[TrussLayers]:
    """Draw one truss per movable-node design, for example the samples of a solution space.

    Each design row fills the movable coordinates of ``definition`` with
    :func:`~designoptpy.truss.models.movable_node_positions`. The function draws the filled
    geometry, and its magnified deformed copy when displacements are given, with
    :func:`plot_truss_deformation`. Many overlaid samples show how much the designs of a
    solution space vary.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two- or three-dimensional destination matching the node coordinates.
    definition : TrussApplicationDefinition
        Base geometry with NaN at the movable coordinates, and the connectivity.
    designs : array_like of shape (n_samples, n_movable_coordinates)
        Finite design rows. Zero rows draw nothing.
    node_displacements : array_like of shape (n_samples, n_nodes, n_dimensions), optional
        Finite displacements of each sample. A flattened row ``[ux1, uy1, ux2, ...]`` becomes
        one sample with ``row.reshape(n_nodes, n_dimensions)``. None draws no deformed copies.
    colors : sequence of Matplotlib colors, optional
        One color per sample. See Notes for the default.
    cross_section_areas : array_like, default=1.0
        Finite nonnegative scalar or one value per element, as in
        :func:`plot_truss_deformation`.
    options : TrussDeformationOptions, optional
        Options of every sample, merged over the defaults ``deformation_scale``
        ``STRUCTURE_DEFORMATION_SCALE`` (25) and ``maximum_linewidth``
        ``STRUCTURE_MAXIMUM_LINEWIDTH`` (3 points).

    Returns
    -------
    list of tuple
        One ``(undeformed, deformed)`` pair of line collections per sample, in sample order.
        ``deformed`` is None without displacements. An empty list for zero designs.

    Raises
    ------
    TypeError
        If ``definition`` is not a :class:`~designoptpy.truss.TrussApplicationDefinition`, or
        ``options`` holds an unknown key.
    ValueError
        If the designs, displacements, or colors do not have the documented shapes and
        domains, or the axes type does not match the coordinates. These checks run before
        anything is drawn. A display value inside ``options`` is checked by
        :func:`plot_truss_deformation`; when one fails, every artist that this call added is
        removed and the axes limits are restored.

    Notes
    -----
    Color of sample ``i``: ``colors[i]`` when ``colors`` is given; else the color of
    ``options["truss_options"]`` (its ``color`` or ``colors`` key) for every sample; else the
    cycle cyan, yellow, purple (``ITEM_COLORS[1 + i % 3]``). The cycle leaves out blue, the
    color of the optimized truss, and contains no red or green, which mean bad and good
    designs. The sample color replaces only the color of the shared ``truss_options``; the
    other caller styles stay. Layer options (``undeformed_options``, ``deformed_options``)
    still override it.
    """
    _require_definition(definition)
    _validate_axes_dimension(axes, definition.node_positions.shape[1])
    geometries = _design_geometries(designs, definition, "designs")
    displacements = (
        None
        if node_displacements is None
        else _displacement_stack(node_displacements, geometries.shape, "node_displacements")
    )
    sample_colors = _sample_colors(colors, len(geometries), "colors")
    merged = _deformation_options(_STRUCTURE_OPTIONS, options)
    return _draw_samples(
        axes,
        definition.connectivity,
        geometries,
        displacements,
        sample_colors,
        cross_section_areas,
        merged,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class TrussStructureArtists:
    """Store the artists of one structure figure, grouped by meaning.

    :func:`plot_truss_structure` returns this record. A group that was not drawn is None or
    an empty tuple.

    Attributes
    ----------
    initial, optimized : tuple or None
        ``(undeformed, deformed)`` line collections of the initial and the optimized truss.
        ``deformed`` is None without displacements. None when the truss was not drawn.
    samples : tuple of tuple
        One ``(undeformed, deformed)`` pair per sampled truss, in sample order.
    wall : Line2D, Poly3DCollection, or None
        Support wall, or None with ``show_wall=False``.
    supports : tuple of PathCollection
        Support markers: pinned supports, then roller supports; empty kinds are omitted.
    loads : tuple of Artist
        Load arrows: one patch per loaded node in 2-D, one line collection in 3-D.
    legend : matplotlib.legend.Legend or None
        Legend, or None with ``show_legend=False``.
    """

    initial: TrussLayers | None
    optimized: TrussLayers | None
    samples: tuple[TrussLayers, ...]
    wall: Line2D | Poly3DCollection | None
    supports: tuple[PathCollection, ...]
    loads: tuple[Artist, ...]
    legend: Legend | None


def plot_truss_structure(
    axes: Axes,
    definition: TrussApplicationDefinition,
    *,
    initial_design: ArrayLike | None = None,
    initial_displacements: ArrayLike | None = None,
    optimized_design: ArrayLike | None = None,
    optimized_displacements: ArrayLike | None = None,
    sample_designs: ArrayLike | None = None,
    sample_displacements: ArrayLike | None = None,
    sample_colors: Sequence[ColorType] | None = None,
    cross_section_areas: ArrayLike = 1.0,
    initial_options: TrussDeformationOptions | None = None,
    optimized_options: TrussDeformationOptions | None = None,
    sample_options: TrussDeformationOptions | None = None,
    show_wall: bool = True,
    wall_position: float = 0.0,
    wall_margin_fraction: float | None = None,
    wall_options: ArtistOptions | None = None,
    show_loads: bool = True,
    load_length: float | None = None,
    load_options: ArtistOptions | None = None,
    show_supports: bool = False,
    support_options: ArtistOptions | None = None,
    show_axes: bool = False,
    show_legend: bool = False,
    legend_options: ArtistOptions | None = None,
) -> TrussStructureArtists:
    """Draw the structure figure: initial, optimized, and sampled trusses with wall and loads.

    The figure shows a truss with movable nodes as a reader of a design study needs it: the
    initial structure, the optimized structure, how a load deforms them (magnified), where
    the structure is supported, where the load acts, and how much sampled designs vary.

    Layers, in drawing order:

    1. Sampled trusses, one per row of ``sample_designs`` (:func:`plot_truss_samples`).
    2. The initial truss, light grey. It is drawn when ``initial_design`` is given, or when
       the base geometry has no movable coordinate (then the base is the initial truss).
    3. The optimized truss, Tol blue, drawn only when ``optimized_design`` is given.
    4. The support wall (``show_wall``), with :func:`plot_truss_wall`.
    5. Support markers (``show_supports``) and load arrows (``show_loads``), with
       :func:`plot_truss_supports_and_loads`.
    6. The legend (``show_legend``).

    Each truss gets a dashed reference and its deformed copy when its displacements are
    given. Afterwards the axes get an equal aspect ratio, and their axis lines, ticks, and
    labels are hidden unless ``show_axes``.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two-dimensional axes for two-column node coordinates, ``Axes3D`` for three columns.
    definition : TrussApplicationDefinition
        Base geometry with NaN at the movable coordinates, connectivity, supports
        (``prescribed_displacements``), and loads (``node_forces``).
    initial_design, optimized_design : array_like, optional
        One design of ``n_movable_coordinates`` finite values, shape ``(n,)`` or ``(1, n)``,
        in the order of :func:`~designoptpy.truss.models.movable_node_positions`.
    initial_displacements, optimized_displacements : array_like, optional
        Finite ``(n_nodes, n_dimensions)`` displacements of the drawn initial or optimized
        truss. Plotting solves nothing; displacements are inputs, for example from
        :func:`~designoptpy.truss.analysis.analyze_truss`.
    sample_designs : array_like of shape (n_samples, n_movable_coordinates), optional
        Finite designs of the sampled trusses.
    sample_displacements : array_like of shape (n_samples, n_nodes, n_dimensions), optional
        Finite displacements of the sampled trusses.
    sample_colors : sequence of Matplotlib colors, optional
        One color per sample, as in :func:`plot_truss_samples`.
    cross_section_areas : array_like, default=1.0
        Finite nonnegative scalar or one value per element; it sets the line widths of every
        truss.
    initial_options, optimized_options, sample_options : TrussDeformationOptions, optional
        Options of each truss, merged over the defaults: ``deformation_scale`` 25 and
        ``maximum_linewidth`` 3 points for all three, and ``truss_options``
        ``{"colors": PHASE_COLOR}`` for the initial truss.
    show_wall : bool, default=True
        Draw the support wall.
    wall_position : float, default=0.0
        Finite x coordinate of the wall plane.
    wall_margin_fraction : float or None, default=None
        Finite nonnegative wall margin, as in :func:`plot_truss_wall`.
    wall_options : mapping, optional
        Wall artist options, as in :func:`plot_truss_wall`.
    show_loads : bool, default=True
        Draw the nonzero loads of ``definition.node_forces`` as arrows.
    load_length : float or None, default=None
        Positive finite arrow length of the largest load, as in
        :func:`plot_truss_supports_and_loads`.
    load_options : mapping, optional
        Arrow options, as in :func:`plot_truss_supports_and_loads`.
    show_supports : bool, default=False
        Draw the support triangles of :func:`plot_truss_supports_and_loads`.
    support_options : mapping, optional
        Support-marker options, as in :func:`plot_truss_supports_and_loads`.
    show_axes : bool, default=False
        Keep the axis lines, ticks, and labels.
    show_legend : bool, default=False
        Add a legend of the drawn groups.
    legend_options : mapping, optional
        Keyword arguments of ``axes.legend``, merged over ``{"loc": "center left"}``.

    Returns
    -------
    TrussStructureArtists
        The artists of each drawn group.

    Raises
    ------
    TypeError
        If ``definition`` is not a :class:`~designoptpy.truss.TrussApplicationDefinition`, or
        an options mapping holds an unknown key.
    ValueError
        If a design does not supply one finite value per movable coordinate, displacements
        have the wrong shape, are not finite, or belong to a truss that is not drawn, the
        sample colors do not match the samples, nothing is to be drawn, ``wall_position`` is
        not finite, ``wall_margin_fraction`` is negative or not finite, ``load_length`` is not
        positive and finite, or the axes type does not match the coordinates. These checks
        run before anything is drawn. A later failure, for example of a display value inside
        an options mapping, removes every artist that this call added and restores the axes
        limits.

    Notes
    -----
    Reference geometry: the wall, the supports, and the loads sit at the optimized geometry,
    else at the initial geometry, else at the first sampled geometry (undeformed). A node is
    supported when any entry of its ``prescribed_displacements`` row is True (Boolean mask) or
    finite (numeric). The wall covers the supported nodes, or all nodes when none is.

    Display magnification: a deformed copy shows ``geometry + s * displacement`` with the
    deformation scale ``s`` of its truss. The magnification makes small displacements
    visible; it does not change the solved response.

    Loads: the arrow lengths are proportional to the load magnitudes; one common scale gives
    the largest load the length ``load_length``, so the arrows keep the force ratios. An arrow
    pushes on its node, or pulls when it would lie along a bar of the node. Zero loads draw
    nothing. The arrows are dark grey, because a load is an input of the analysis.

    Legend: only drawn groups, in this order, each with the first artist of its group as
    handle: ``"initial truss"``, ``"initial truss, deformed, displacement $\\times$ s"``,
    ``"optimized truss"``, ``"optimized truss, deformed, displacement $\\times$ s"``,
    ``"sampled trusses (n)"``, ``"sampled trusses, deformed, displacement $\\times$ s"``, the
    wall label (``"support wall"``), the support labels (``"pinned support"``,
    ``"roller support"``), and ``"applied load"``. ``s`` is the deformation scale of that
    truss and ``n`` the number of samples. Mathematical text writes the times sign and a minus
    sign, which the Computer Modern text font lacks. On three-dimensional axes the legend is
    drawn above every other artist, because Matplotlib gives the depth-sorted 3-D artists
    drawing orders above the default legend order at each draw.

    Numeric domain: finite coordinates, displacements, and designs. At least one truss must
    be drawn: an initial, optimized, or sampled truss. The function draws supplied data; it
    runs no analysis.
    """
    _require_definition(definition)
    base = definition.node_positions
    dimension = base.shape[1]
    _validate_axes_dimension(axes, dimension)
    # Geometries of the three truss kinds; None (or no rows) when the kind is not drawn.
    # Without an initial design, a base without movable coordinates is the initial truss.
    initial: FloatArray | None = None
    if initial_design is not None:
        initial = _design_geometries(initial_design, definition, "initial_design", single=True)
    elif not np.any(np.isnan(base)):
        initial = base.copy()
    optimized = (
        None
        if optimized_design is None
        else _design_geometries(optimized_design, definition, "optimized_design", single=True)
    )
    samples = (
        np.empty((0, *base.shape))
        if sample_designs is None
        else _design_geometries(sample_designs, definition, "sample_designs")
    )
    initial_motion = _truss_displacements(
        initial_displacements, initial, base.shape, "initial_displacements", "initial truss"
    )
    optimized_motion = _truss_displacements(
        optimized_displacements,
        optimized,
        base.shape,
        "optimized_displacements",
        "optimized truss",
    )
    sample_motion = None
    if sample_displacements is not None:
        if not len(samples):
            raise ValueError("sample_displacements need drawn sampled trusses")
        sample_motion = _displacement_stack(
            sample_displacements, samples.shape, "sample_displacements"
        )
    colors = _sample_colors(sample_colors, len(samples), "sample_colors")
    initial_style = _deformation_options(_INITIAL_OPTIONS, initial_options)
    optimized_style = _deformation_options(_STRUCTURE_OPTIONS, optimized_options)
    sample_style = _deformation_options(_STRUCTURE_OPTIONS, sample_options)
    if initial is None and optimized is None and not len(samples):
        raise ValueError(
            "nothing to draw: supply initial_design, optimized_design, or sample_designs, "
            "or a base geometry without movable coordinates"
        )
    if not isfinite(wall_position):
        raise ValueError("wall_position must be finite")
    if wall_margin_fraction is not None and not (
        isfinite(wall_margin_fraction) and wall_margin_fraction >= 0.0
    ):
        raise ValueError("wall_margin_fraction must be finite and nonnegative")
    if load_length is not None and not (isfinite(load_length) and load_length > 0.0):
        raise ValueError("load_length must be positive and finite")
    # Reference geometry G of the wall, the supports, and the loads: the optimized truss, else
    # the initial truss, else the first sampled truss.
    if optimized is not None:
        reference = optimized
    elif initial is not None:
        reference = initial
    else:
        reference = samples[0]
    prescribed = np.asarray(definition.prescribed_displacements)
    supported = (
        np.any(prescribed, axis=1)
        if prescribed.dtype == np.bool_
        else np.any(np.isfinite(prescribed), axis=1)
    )

    initial_layers = optimized_layers = None
    wall = legend = None
    supports: list[PathCollection] = []
    loads: list[Artist] = []
    with _undo_on_failure(axes):
        sample_layers = _draw_samples(
            axes,
            definition.connectivity,
            samples,
            sample_motion,
            colors,
            cross_section_areas,
            sample_style,
        )
        if initial is not None:
            initial_layers = plot_truss_deformation(
                axes,
                initial,
                definition.connectivity,
                node_displacements=initial_motion,
                cross_section_areas=cross_section_areas,
                **initial_style,
            )
        if optimized is not None:
            optimized_layers = plot_truss_deformation(
                axes,
                optimized,
                definition.connectivity,
                node_displacements=optimized_motion,
                cross_section_areas=cross_section_areas,
                **optimized_style,
            )
        if show_wall:
            wall = plot_truss_wall(
                axes,
                reference,
                supported=supported,
                position=wall_position,
                margin_fraction=wall_margin_fraction,
                wall_options=wall_options,
            )
        if show_supports or show_loads:
            supports, loads = plot_truss_supports_and_loads(
                axes,
                reference,
                definition.prescribed_displacements if show_supports else None,
                definition.node_forces if show_loads else None,
                connectivity=definition.connectivity,
                load_length=load_length,
                support_options=support_options,
                load_options=load_options,
            )
        if show_legend:
            trusses = [
                ("initial truss", "initial truss", initial_layers, initial_style),
                ("optimized truss", "optimized truss", optimized_layers, optimized_style),
            ]
            if sample_layers:
                label = f"sampled trusses ({len(sample_layers)})"
                trusses.append((label, "sampled trusses", sample_layers[0], sample_style))
            handles, labels = _structure_legend_entries(trusses, wall, supports, loads)
            legend_style = {"loc": "center left", **(legend_options or {})}
            legend = axes.legend(handles, labels, **cast(dict[str, Any], legend_style))
            if isinstance(axes, Axes3D):
                # At each draw, Axes3D gives its collections depth-sorted drawing orders above
                # the default legend order (5), so the translucent wall would cover the legend.
                legend.set_zorder(np.inf)
    axes.set_aspect("equal")
    if not show_axes:
        axes.set_axis_off()
    return TrussStructureArtists(
        initial=initial_layers,
        optimized=optimized_layers,
        samples=tuple(sample_layers),
        wall=wall,
        supports=tuple(supports),
        loads=tuple(loads),
        legend=legend,
    )


def _require_definition(definition: object) -> None:
    """Raise TypeError unless ``definition`` is a truss application definition.

    Parameters
    ----------
    definition : object
        Candidate :class:`~designoptpy.truss.TrussApplicationDefinition`.

    Returns
    -------
    None
        No return value.
    """
    if not isinstance(definition, TrussApplicationDefinition):
        raise TypeError("definition must be a TrussApplicationDefinition")


def _design_geometries(
    designs: ArrayLike,
    definition: TrussApplicationDefinition,
    name: str,
    *,
    single: bool = False,
) -> FloatArray:
    """Validate movable-node designs and return their complete node coordinates.

    Parameters
    ----------
    designs : array_like
        Design rows of shape ``(n_samples, n_movable_coordinates)``, or with ``single`` one
        design of shape ``(n_movable_coordinates,)`` or ``(1, n_movable_coordinates)``.
    definition : TrussApplicationDefinition
        Base geometry with NaN at the movable coordinates.
    name : str
        Argument name used in error messages.
    single : bool, default=False
        Whether ``designs`` holds exactly one design.

    Returns
    -------
    ndarray
        Shape ``(n_samples, n_nodes, n_dimensions)``, or ``(n_nodes, n_dimensions)`` with
        ``single``, filled by :func:`~designoptpy.truss.models.movable_node_positions`.

    Raises
    ------
    ValueError
        If the designs are not finite real values with one value per movable coordinate.
    """
    count = int(np.count_nonzero(np.isnan(definition.node_positions)))
    message = f"{name} must supply one finite value per movable node coordinate"
    if single:
        values = as_float_array(designs, name=name)
        if (
            values.ndim not in (1, 2)
            or (values.ndim == 2 and len(values) != 1)
            or values.size != count
            or not np.all(np.isfinite(values))
        ):
            raise ValueError(message)
        geometry: FloatArray = movable_node_positions(values.reshape(1, count), definition)[0]
        return geometry
    rows = as_samples(designs, name=name)
    if rows.shape[1] != count:
        raise ValueError(message)
    return movable_node_positions(rows, definition)


def _truss_displacements(
    displacements: ArrayLike | None,
    geometry: FloatArray | None,
    shape: tuple[int, ...],
    name: str,
    truss: str,
) -> FloatArray | None:
    """Validate the displacements of the initial or the optimized truss.

    Parameters
    ----------
    displacements : array_like or None
        Candidate ``(n_nodes, n_dimensions)`` displacements; None means none.
    geometry : ndarray or None
        Geometry of the truss, or None when the truss is not drawn.
    shape : tuple of int
        Shape ``(n_nodes, n_dimensions)`` of the base geometry.
    name, truss : str
        Argument name and truss name used in error messages.

    Returns
    -------
    ndarray or None
        Validated displacements, or None.

    Raises
    ------
    ValueError
        If displacements are given for a truss that is not drawn, or they are not finite with
        the shape of the base geometry.
    """
    if displacements is None:
        return None
    if geometry is None:
        raise ValueError(f"{name} need a drawn {truss}")
    values = as_samples(displacements, name=name)
    if values.shape != shape:
        raise ValueError(f"{name} must have shape (n_nodes, n_dimensions)")
    return values


def _displacement_stack(displacements: ArrayLike, shape: tuple[int, ...], name: str) -> FloatArray:
    """Validate the displacements of the sampled trusses.

    Parameters
    ----------
    displacements : array_like
        Candidate ``(n_samples, n_nodes, n_dimensions)`` displacements.
    shape : tuple of int
        Shape of the sampled geometries.
    name : str
        Argument name used in error messages.

    Returns
    -------
    ndarray of shape (n_samples, n_nodes, n_dimensions)
        Validated finite displacements.

    Raises
    ------
    ValueError
        If the shape differs from ``shape`` or a value is not finite.
    """
    values = as_float_array(displacements, name=name)
    if values.shape != shape:
        raise ValueError(f"{name} must have shape (n_samples, n_nodes, n_dimensions)")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values")
    return values


def _sample_colors(
    colors: Sequence[ColorType] | None, count: int, name: str
) -> list[ColorType] | None:
    """Validate one Matplotlib color per sampled truss.

    Parameters
    ----------
    colors : sequence of colors or None
        Candidate colors; None selects the default colors.
    count : int
        Number of samples.
    name : str
        Argument name used in error messages.

    Returns
    -------
    list or None
        The colors, or None.

    Raises
    ------
    ValueError
        If the length differs from ``count`` or an entry is not a Matplotlib color.
    """
    if colors is None:
        return None
    values = list(colors)
    if len(values) != count or not all(is_color_like(color) for color in values):
        raise ValueError(f"{name} must hold one Matplotlib color per sample")
    return values


def _deformation_options(
    defaults: TrussDeformationOptions, options: TrussDeformationOptions | None
) -> TrussDeformationOptions:
    """Merge the caller options of one structure-figure truss over its defaults.

    Parameters
    ----------
    defaults : TrussDeformationOptions
        Defaults of the truss kind.
    options : TrussDeformationOptions or None
        Caller options; None keeps the defaults.

    Returns
    -------
    TrussDeformationOptions
        New mapping: caller keys replace default keys, and the caller ``truss_options`` is
        merged over the default ``truss_options`` with :func:`_merge_options`.

    Raises
    ------
    TypeError
        If ``options`` holds a key that is not a :class:`TrussDeformationOptions` key.
    """
    caller = dict(options or {})
    unknown = sorted(set(caller) - _DEFORMATION_OPTION_NAMES)
    if unknown:
        raise TypeError(f"unknown truss deformation option: {unknown[0]}")
    merged = cast(TrussDeformationOptions, {**defaults, **caller})
    merged["truss_options"] = _merge_options(
        defaults.get("truss_options"), cast(ArtistOptions | None, caller.get("truss_options"))
    )
    return merged


def _draw_samples(
    axes: Axes,
    connectivity: IntArray,
    geometries: FloatArray,
    displacements: FloatArray | None,
    colors: list[ColorType] | None,
    cross_section_areas: ArrayLike,
    options: TrussDeformationOptions,
) -> list[TrussLayers]:
    """Draw validated sampled trusses, one color per sample.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination matching the geometry dimension.
    connectivity : ndarray of int64, shape (n_elements, 2)
        Validated element node pairs.
    geometries : ndarray of shape (n_samples, n_nodes, n_dimensions)
        Filled node coordinates of each sample.
    displacements : ndarray of shape (n_samples, n_nodes, n_dimensions) or None
        Displacements of each sample, or None.
    colors : list of colors or None
        One color per sample, or None for the default colors.
    cross_section_areas : array_like
        Areas forwarded to :func:`plot_truss_deformation`.
    options : TrussDeformationOptions
        Merged options of every sample.

    Returns
    -------
    list of tuple
        One ``(undeformed, deformed)`` pair per sample.

    Notes
    -----
    The sample color replaces the ``colors`` key (after alias resolution, also ``color``) of
    the shared ``truss_options``. Aliases are resolved in mapping order, so only the removal
    of both keys guarantees that the sample color is the one that applies.
    """
    shared = _merge_options(options.get("truss_options"))
    shared_color = shared.pop("colors", None)
    layers: list[TrussLayers] = []
    with _undo_on_failure(axes):
        for index, geometry in enumerate(geometries):
            if colors is not None:
                color: object = colors[index]
            elif shared_color is not None:
                color = shared_color
            else:
                # Cyan, yellow, purple: blue is the optimized truss.
                color = ITEM_COLORS[1 + index % 3]
            sample_options = options.copy()
            sample_options["truss_options"] = {**shared, "colors": color}
            layers.append(
                plot_truss_deformation(
                    axes,
                    geometry,
                    connectivity,
                    node_displacements=None if displacements is None else displacements[index],
                    cross_section_areas=cross_section_areas,
                    **sample_options,
                )
            )
    return layers


def _structure_legend_entries(
    trusses: list[tuple[str, str, TrussLayers | None, TrussDeformationOptions]],
    wall: Line2D | Poly3DCollection | None,
    supports: list[PathCollection],
    loads: list[Artist],
) -> tuple[list[Artist], list[str]]:
    """Return the legend handles and texts of the drawn groups of a structure figure.

    Parameters
    ----------
    trusses : list of tuple
        ``(label, name, layers, options)`` of the initial, the optimized, and the first
        sampled truss, in legend order. ``label`` names the undeformed layer, ``name`` starts
        the text of the deformed layer, ``layers`` is None for a truss that was not drawn, and
        ``options`` holds its deformation scale.
    wall : Line2D, Poly3DCollection, or None
        Drawn wall.
    supports : list of PathCollection
        Drawn support markers.
    loads : list of Artist
        Drawn load arrows.

    Returns
    -------
    handles : list of Artist
        First artist of each drawn group; a proxy line with an arrow marker for the loads.
    labels : list of str
        Legend text of each group.
    """
    handles: list[Artist] = []
    labels: list[str] = []
    for label, name, layers, options in trusses:
        if layers is None:
            continue
        undeformed, deformed = layers
        handles.append(undeformed)
        labels.append(label)
        if deformed is not None:
            scale = _scale_text(float(options.get("deformation_scale", 1.0)))
            handles.append(deformed)
            labels.append(f"{name}, deformed, displacement $\\times$ {scale}")
    if wall is not None:
        handles.append(wall)
        labels.append(str(wall.get_label()))
    for support in supports:
        handles.append(support)
        labels.append(str(support.get_label()))
    if loads:
        first = loads[0]
        edge = (
            first.get_edgecolor()
            if isinstance(first, FancyArrowPatch)
            else cast(LineCollection, first).get_edgecolor()[0]
        )
        color = to_rgba(cast(ColorType, edge))
        handles.append(Line2D([], [], color=color, linewidth=1.2, marker=">", markersize=6))
        labels.append("applied load")
    return handles, labels


def _scale_text(value: float) -> str:
    """Write a deformation scale as legend text with the native number rule of the figures.

    Parameters
    ----------
    value : float
        Finite deformation scale.

    Returns
    -------
    str
        ``"0"`` for zero. For a decimal exponent ``k = floor(log10(|value|))`` from -3 to 4,
        fixed point with ``max(2 - k, 0)`` decimals and no trailing zeros or point: 25 gives
        ``"25"``, 12.5 gives ``"12.5"``, 0.004 gives ``"0.004"``, 12345 gives ``"12345"``.
        Otherwise a mantissa with two decimals, stripped the same way, and a power of ten:
        250000 gives ``"$2.5 \\times 10^{5}$"``. A negative value is mathematical text, such
        as ``"$-2.5$"``.

    Notes
    -----
    The rule matches the number text of the DesignOptRs figures, so both implementations
    print the same digits. The exponent comes from the unrounded value, so 99999.6 gives
    ``"100000"``. The mantissa is scaled by the power of ten in two steps, so no
    intermediate power leaves the floating-point range. Mathematical text draws the minus
    sign and the times sign, which the Computer Modern text font (``cmr10``) lacks.
    """
    if value == 0.0:
        return "0"
    exponent = floor(log10(abs(value)))
    sign = "-" if value < 0.0 else ""
    if -3 <= exponent <= 4:
        text = f"{abs(value):.{max(2 - exponent, 0)}f}"
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return f"${sign}{text}$" if sign else text
    power = -exponent
    half = trunc(power / 2)
    mantissa = abs(value) * 10.0**half * 10.0 ** (power - half)
    text = f"{mantissa:.2f}".rstrip("0").rstrip(".")
    return f"${sign}{text} \\times 10^{{{exponent}}}$"


def _bars_hold_labels(axes: Axes, count: int, width: float) -> bool:
    """Return whether ranking bars are wide enough to hold a rotated number inside.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes of the ranking; its current width in the figure sets the bar width.
    count : int
        Number of bars.
    width : float
        Bar width in ranks.

    Returns
    -------
    bool
        True when the drawn bar width is at least ``LABEL_FIT_FACTOR`` times the height of
        ``"x-small"`` text.

    Notes
    -----
    The estimate uses the axes position before the final layout. Constrained layout can
    only make the axes narrower, so the factor keeps a margin for that change.
    """
    figure = axes.get_figure(root=True)
    if figure is None:
        return False
    axes_width = axes.get_position().width * figure.get_figwidth() * 72.0
    bar_width = axes_width * width / (count + 1.0)
    text_height = FontProperties(size="x-small").get_size_in_points()
    return bar_width >= LABEL_FIT_FACTOR * text_height


def _response_color_scale(
    response: FloatArray, *, signed: bool, include_zero: bool
) -> tuple[Colormap, Normalize]:
    """Return the default colormap and color limits of element responses.

    Parameters
    ----------
    response : ndarray of shape (n_elements,)
        Finite responses.
    signed : bool
        Use the diverging scale, symmetric about zero.
    include_zero : bool
        For the sequential scale, extend the limits to zero.

    Returns
    -------
    cmap : matplotlib.colors.Colormap
        :data:`~designoptpy.core.plotting.style.SIGNED_COLORMAP`, or
        :data:`~designoptpy.core.plotting.style.MAGNITUDE_COLORMAP` (reversed for responses
        that are all zero or negative with ``include_zero``).
    norm : matplotlib.colors.Normalize
        Linear color limits; a zero-width range is widened by a few rounding units.

    Notes
    -----
    Symmetric limits put zero at the neutral grey center of the diverging map, so equal
    magnitudes of opposite sign get equally strong colors. With ``include_zero``, a pale
    sequential color always means a small magnitude.
    """
    lower, upper = float(np.min(response)), float(np.max(response))
    if signed:
        bound = max(-lower, upper)
        lower, upper = -bound, bound
    elif include_zero:
        lower, upper = min(lower, 0.0), max(upper, 0.0)
    if lower == upper:
        delta = np.finfo(np.float64).eps * max(1.0, abs(lower))
        lower, upper = lower - delta, upper + delta
    if signed:
        cmap: Colormap = SIGNED_COLORMAP
    elif include_zero and upper <= 0.0:
        # Negative magnitudes grow toward the lower limit: pale must stay next to zero.
        cmap = MAGNITUDE_COLORMAP.reversed()
    else:
        cmap = MAGNITUDE_COLORMAP
    return cmap, Normalize(lower, upper)


def _load_arrows(
    positions: FloatArray,
    forces: FloatArray,
    indices: IntArray | None,
    load_length: float | None,
    three_dimensional: bool,
) -> tuple[IntArray, FloatArray, FloatArray, BoolArray]:
    """Return the geometry of the load arrows: which nodes, where each arrow starts and ends.

    Parameters
    ----------
    positions : ndarray of shape (n_nodes, dimension)
        Finite node coordinates, with ``dimension`` two or three.
    forces : ndarray of shape (n_nodes, dimension)
        Finite applied nodal loads.
    indices : ndarray of int64, shape (n_elements, 2), or None
        Validated element node pairs. None means no bars are known, so every arrow pushes.
    load_length : float or None
        Positive finite length, in coordinate units, of the arrow of the largest load. None
        uses ``LOAD_LENGTH_FRACTION`` (0.08), or ``LOAD_LENGTH_FRACTION_3D`` (0.16) when
        ``three_dimensional``, times the largest coordinate span.
    three_dimensional : bool
        Whether the arrows are drawn on three-dimensional axes; it selects the default length.

    Returns
    -------
    loaded : ndarray of int64, shape (n_loaded,)
        Indices of the nodes with a nonzero load, in increasing order.
    starts, ends : ndarray of shape (n_loaded, dimension)
        Tail and head of each arrow. A pushing arrow ends at its node; a pulling arrow starts
        at its node. ``ends - starts`` is parallel to the load.
    pulls : ndarray of bool, shape (n_loaded,)
        True where the arrow pulls on its node (see :func:`_arrows_along_bars`).

    Raises
    ------
    ValueError
        If ``load_length`` is given and not positive and finite, also without loads, or if the
        default length is zero (all nodes at one point) while a load exists.

    Notes
    -----
    The arrow lengths are proportional to the load magnitudes, and the largest load gets
    ``load_length``. The loads are first divided by their largest component, so huge values
    cannot overflow, and their norms use ``hypot`` instead of squares, so a tiny load next to a
    large one keeps its arrow. The geometry is the one before the drawing adjustments: the
    three-dimensional tip gap (``LOAD_TIP_GAP_3D``) and the two-dimensional shrink at the node
    marker are applied by the caller.
    """
    # Divide by the largest component first, so huge load values cannot overflow, and take
    # the norms without squares (hypot), so a tiny load next to a large one keeps its arrow.
    scale = float(np.max(np.abs(forces))) if forces.size else 0.0
    unit = forces / scale if scale > 0.0 else forces
    magnitudes = np.hypot.reduce(unit, axis=1)
    loaded = np.flatnonzero(magnitudes > 0.0)
    vectors = np.zeros((loaded.size, positions.shape[1]))
    if load_length is not None and (not np.isfinite(load_length) or load_length <= 0.0):
        raise ValueError("load_length must be positive and finite")
    if loaded.size:
        span = float(np.max(np.ptp(positions, axis=0)))
        fraction = LOAD_LENGTH_FRACTION_3D if three_dimensional else LOAD_LENGTH_FRACTION
        length = fraction * span if load_length is None else float(load_length)
        if not np.isfinite(length) or length <= 0.0:
            raise ValueError("load_length must be positive and finite; a single node needs one")
        vectors = length * (unit[loaded] / float(np.max(magnitudes)))
    pulls = _arrows_along_bars(positions, indices, loaded, vectors)
    # A pushing arrow runs from its tail to the node; a pulling arrow runs from the node.
    starts = np.where(pulls[:, None], positions[loaded], positions[loaded] - vectors)
    ends = starts + vectors
    return loaded.astype(np.int64), starts, ends, pulls


def _arrows_along_bars(
    positions: FloatArray,
    indices: IntArray | None,
    loaded: IntArray,
    vectors: FloatArray,
) -> BoolArray:
    """Return which pushing load arrows would lie along a bar of their node.

    Parameters
    ----------
    positions : ndarray of shape (n_nodes, dimension)
        Node coordinates.
    indices : ndarray of shape (n_elements, 2) or None
        Validated element node pairs. None means no bars are known.
    loaded : ndarray of int64, shape (n_loaded,)
        Indices of the loaded nodes.
    vectors : ndarray of shape (n_loaded, dimension)
        Arrow vectors, parallel to the loads, of positive length.

    Returns
    -------
    ndarray of bool, shape (n_loaded,)
        True where a pushing arrow, from ``node - vector`` to the node, would run within
        ``LOAD_BAR_ANGLE`` of a bar that leaves the node. False everywhere without bars.

    Notes
    -----
    The shaft of a pushing arrow leaves the node in the direction ``-vector``. A bar from the
    node to another node leaves it in the direction of that other node. When the cosine of the
    angle between the two directions exceeds ``cos(LOAD_BAR_ANGLE)``, the bar covers the shaft.
    """
    pulls = np.zeros(loaded.size, dtype=bool)
    if indices is None:
        return pulls
    threshold = np.cos(np.radians(LOAD_BAR_ANGLE))
    for row, (node, vector) in enumerate(zip(loaded, vectors, strict=True)):
        # Scaled by its largest component and normed with hypot, so a tiny arrow keeps a
        # direction (no underflow to a zero norm).
        direction = vector / np.max(np.abs(vector))
        shaft = -direction / np.hypot.reduce(direction)
        others = np.concatenate(
            [indices[indices[:, 0] == node, 1], indices[indices[:, 1] == node, 0]]
        )
        bars = positions[others] - positions[node]
        lengths = np.linalg.norm(bars, axis=1)
        bars = bars[lengths > 0.0] / lengths[lengths > 0.0, None]
        pulls[row] = bool(np.any(bars @ shaft > threshold))
    return pulls


def _wall_extent(
    positions: FloatArray,
    supported: BoolArray | None,
    margin_fraction: float | None,
) -> tuple[tuple[float, float], ...]:
    """Return the extent of the support wall along each axis parallel to the wall.

    Parameters
    ----------
    positions : ndarray of shape (n_nodes, 2 or 3)
        Finite node coordinates, at least one node.
    supported : ndarray of bool, shape (n_nodes,), or None
        Nodes that the wall must cover. None, or a mask without True, covers all nodes.
    margin_fraction : float or None
        Finite nonnegative margin as a share of the covered coordinate range. None uses
        ``WALL_MARGIN_FRACTION`` (2-D) or ``WALL_MARGIN_FRACTION_3D`` (3-D).

    Returns
    -------
    tuple of tuple of float
        ``((lower, upper),)`` along y in 2-D; ``((y_lower, y_upper), (z_lower, z_upper))`` in
        3-D.

    Raises
    ------
    ValueError
        If an extent is not finite.

    Notes
    -----
    For each wall-parallel axis, the covered nodes span ``[lo, hi]`` with the range
    ``r = hi - lo``. A zero range, for example of one supported node, uses the largest
    coordinate span of all nodes, or one when all nodes coincide, so the wall never collapses
    to a point. The extent is ``[lo - f r, hi + f r]``.
    """
    dimension = positions.shape[1]
    if margin_fraction is not None:
        fraction = float(margin_fraction)
    else:
        fraction = WALL_MARGIN_FRACTION if dimension == 2 else WALL_MARGIN_FRACTION_3D
    covered = positions if supported is None or not np.any(supported) else positions[supported]
    with np.errstate(over="ignore", invalid="ignore"):
        largest_span = float(np.max(np.ptp(positions, axis=0)))
    extent = []
    for axis in range(1, dimension):
        lower, upper = float(np.min(covered[:, axis])), float(np.max(covered[:, axis]))
        span = upper - lower
        if span == 0.0:
            span = largest_span if largest_span > 0.0 else 1.0
        # Python floats overflow to infinity without an error; the check below catches it. A
        # zero fraction adds no margin, also when the range itself overflows.
        margin = fraction * span if fraction > 0.0 else 0.0
        bounds = (lower - margin, upper + margin)
        if not all(isfinite(bound) for bound in bounds):
            raise ValueError("the wall extent exceeds the floating-point range")
        extent.append(bounds)
    return tuple(extent)


def _draw_response(
    axes: Axes,
    segments: FloatArray,
    collection: TrussLineCollection,
    markers: MarkerPlan,
    positions: FloatArray,
    response: FloatArray,
    show_values: bool,
    value_options: ArtistOptions | None,
    value_orientation: Literal["horizontal", "along"],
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
    value_orientation : {"horizontal", "along"}
        Direction of the value labels on two-dimensional axes.

    Returns
    -------
    None
        The artists are added to ``axes`` and, for the colorbar, to its figure.
    """
    _draw_layer(axes, segments, collection, markers)
    _autoscale(axes, positions)
    if show_values:
        labels = _format_signed(response)
        _add_midpoint_labels(
            axes,
            segments,
            labels,
            {**_LABEL_BOX, **(value_options or {})},
            along_bars=value_orientation == "along",
        )
    if show_colorbar:
        extent = np.ptp(positions, axis=0)
        flat = positions.shape[1] == 2 and bool(extent[1] < FLAT_TRUSS_RATIO * extent[0])
        _add_colorbar(axes, collection, colorbar_options, flat=flat)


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
    containers = {id(container) for container in axes.containers}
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
        # A bar container keeps its legend label after its patches are removed.
        axes.containers[:] = [c for c in axes.containers if id(c) in containers]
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
    axes: Axes,
    collection: TrussLineCollection,
    options: ArtistOptions | None,
    *,
    flat: bool = False,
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
    flat : bool, default=False
        Whether a two-dimensional truss is flat (see :data:`FLAT_TRUSS_RATIO`); its default
        colorbar is then horizontal, above the axes, in Matplotlib's own placement.

    Returns
    -------
    None
        The colorbar is attached to ``collection`` (``collection.colorbar``).

    Notes
    -----
    A colorbar made with ``ax=axes`` spans the layout cell of the axes. When an equal aspect
    ratio makes the axes box flatter than its cell, that colorbar is several times taller
    than the drawing. The default two-dimensional colorbar is an inset axes (a child axes of
    ``axes``) that :class:`_ColorbarBoxLocator` places next to the final axes box at each
    draw. Constrained layout reserves room for it.
    """
    caller = dict(options or {})
    figure = axes.figure
    if isinstance(axes, Axes3D):
        defaults: dict[str, object] = {"ax": axes, "shrink": 0.7, "pad": 0.1}
        figure.colorbar(collection, **cast(dict[str, Any], {**defaults, **caller}))
    elif _COLORBAR_PLACEMENT_OPTIONS & caller.keys():
        figure.colorbar(collection, **cast(dict[str, Any], {"ax": axes, **caller}))
    elif flat:
        top: dict[str, object] = {"ax": axes, "location": "top", "shrink": 0.6, "aspect": 30}
        figure.colorbar(collection, **cast(dict[str, Any], {**top, **caller}))
    else:
        cax = axes.inset_axes((1.03, 0.0, 0.035, 1.0))
        # The typing stub names the private axes base class; the locator receives these axes.
        cax.set_axes_locator(cast(Any, _ColorbarBoxLocator(axes)))
        figure.colorbar(collection, cax=cax, **cast(dict[str, Any], caller))


class _ColorbarBoxLocator:
    """Place a vertical colorbar to the right of the final box of its parent axes.

    The colorbar has a fixed width (:data:`COLORBAR_WIDTH`) and gap (:data:`COLORBAR_GAP`) in
    inches. Its length is the height of the axes box, but at least
    :data:`COLORBAR_MINIMUM_LENGTH`. A longer colorbar is centered on the box.

    Parameters
    ----------
    parent : matplotlib.axes.Axes
        Two-dimensional axes that hold the response collection.

    Notes
    -----
    Matplotlib calls an axes locator at every layout pass and draw, after the parent axes has
    applied its aspect ratio. An equal aspect ratio can make the box of a flat truss shorter
    than one inch; a colorbar of that height crowds its tick labels and is shorter than its
    own label. The minimum length keeps the scale readable, and the fixed widths keep the
    colorbars of several figures alike.
    """

    def __init__(self, parent: Axes) -> None:
        """Store the parent axes.

        Parameters
        ----------
        parent : matplotlib.axes.Axes
            Axes next to which the colorbar is placed.
        """
        self.parent = parent

    def __call__(self, colorbar_axes: Axes, renderer: RendererBase) -> Bbox:
        """Return the colorbar box in the coordinates of the (sub)figure, from 0 to 1.

        Parameters
        ----------
        colorbar_axes : matplotlib.axes.Axes
            Axes of the colorbar; unused, part of the Matplotlib locator signature.
        renderer : matplotlib.backend_bases.RendererBase
            Renderer of the draw; unused, part of the Matplotlib locator signature.

        Returns
        -------
        matplotlib.transforms.Bbox
            Position of the colorbar axes.
        """
        figure = self.parent.get_figure(root=False)
        assert figure is not None
        box = self.parent.get_position(original=False).transformed(figure.transSubfigure)
        dpi = figure.dpi
        length = max(box.height, COLORBAR_MINIMUM_LENGTH * dpi)
        display = Bbox.from_bounds(
            box.x1 + COLORBAR_GAP * dpi,
            box.y0 + 0.5 * (box.height - length),
            COLORBAR_WIDTH * dpi,
            length,
        )
        return display.transformed(figure.transSubfigure.inverted())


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
    axes: Axes,
    segments: FloatArray,
    labels: list[str],
    options: ArtistOptions | None,
    *,
    along_bars: bool = False,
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
    along_bars : bool, default=False
        On two-dimensional axes, turn each label to the direction of its bar, kept upright
        (between -90 and 90 degrees). A ``rotation`` option replaces this choice.

    Returns
    -------
    None
        The labels are added to ``axes``.

    Notes
    -----
    A label along its bar takes the space of the bar itself. Labels of neighboring inclined
    bars then do not collide side by side, as horizontal labels of equal width do at a
    one-column figure size. The angle is given in data coordinates with
    ``transform_rotates_text=True``, so Matplotlib converts it to the drawn angle for any
    aspect ratio.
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
    rotate = along_bars and segments.shape[2] == 2 and "rotation" not in text_options
    for label, segment in zip(labels, segments, strict=True):
        options_here = dict(text_options)
        if rotate:
            dx, dy = segment[1] - segment[0]
            # Keep the text upright: fold the bar angle into [-90, 90] degrees.
            angle = (np.degrees(np.arctan2(dy, dx)) + 90.0) % 180.0 - 90.0
            options_here.update(rotation=angle, rotation_mode="anchor", transform_rotates_text=True)
        cast(Any, axes).text(*np.mean(segment, axis=0), label, **options_here)


def _autoscale(axes: Axes, positions: FloatArray) -> None:
    """Extend 2-D or 3-D axes limits to include every supplied position.

    ``positions`` has shape ``(n_points, 2 or 3)`` and matches the axes dimension. On
    two-dimensional axes, the data limits also include a frame margin of
    :data:`FRAME_MARGIN_FRACTION` times the largest coordinate span on every side. The margin
    has the same length in x and y because both coordinates have the same unit; Matplotlib's
    relative margins alone would leave almost no room in the short direction of a flat truss.

    Returns
    -------
    None
        No return value.
    """
    if positions.shape[1] == 2:
        lower, upper = np.min(positions, axis=0), np.max(positions, axis=0)
        margin = FRAME_MARGIN_FRACTION * float(np.max(upper - lower))
        axes.update_datalim(np.vstack([positions, lower - margin, upper + margin]))
        axes.autoscale_view()
    else:
        cast(Axes3D, axes).auto_scale_xyz(*positions.T)
