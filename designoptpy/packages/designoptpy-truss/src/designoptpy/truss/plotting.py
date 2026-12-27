# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Plot truss geometry, deformation, element responses, supports, and loads with Matplotlib.

The functions draw on axes that the caller supplies: ordinary axes for two-column node
coordinates, ``Axes3D`` for three columns.

- :func:`plot_truss_deformation` draws a truss and, optionally, its magnified deformed copy.
- :func:`plot_truss_element_response` colors each element by a scalar response.
  :func:`member_line_key` gives a legend entry that shows a member line style.
- :func:`plot_truss_response_ranking` shows the element responses as a sorted bar chart.
- :func:`plot_truss_supports_and_loads` marks the supports and draws the loads as arrows.
  :func:`load_legend_key` gives a legend entry that shows a load as the same arrow.
- :func:`plot_truss_wall` draws an illustrative support wall.
- :func:`plot_truss_samples` draws one truss per movable-node design, for example the samples
  of a solution space.
- :func:`plot_truss_structure` combines these parts into the structure figure of a truss with
  movable nodes.

The functions draw supplied data; they solve nothing. Displacements and responses come from
the caller, for example from :func:`~designoptpy.truss.analysis.analyze_truss`.

Unchanged axes on failure. Each function validates its inputs before it adds anything to the
axes. Matplotlib checks some caller options, such as text
keywords, only when it creates the artist. If such a check fails, the function removes every
artist and figure axes that it added, restores the data and view limits, and raises the error
again. An invalid input therefore leaves the caller's axes unchanged. One limit remains: a
colorbar placed with ``ax=`` changes the layout of its parent axes, and an invalid colorbar
keyword value that Matplotlib rejects after that placement can leave this change.

Display magnification. A deformed copy shows ``x + s * u`` for the node coordinates ``x``,
the displacements ``u``, and the deformation scale ``s``. The magnification makes small
displacements visible; it does not change the solved response.

Line widths. The cross-section areas map linearly to line widths in points. Without a minimum
width, the map passes through zero area at zero width and the largest area at the maximum
width. A minimum width maps the smallest area to that width instead. Equal areas all get the
maximum width.

Artist options. Option mappings hold Matplotlib collection and marker options. Later mappings
override earlier ones, and a direct keyword overrides a mapping. The line-style aliases of
Matplotlib's ``plot`` are accepted: ``color``, ``linewidth``, ``lw``, ``linestyle``, ``ls``,
``ms``, ``mfc``, ``mec``, and ``mew``. A ``linewidths`` option replaces the area scaling.
Marker options (``marker``, ``markersize``, ``markerfacecolor``, ``markeredgecolor``,
``markeredgewidth``, and ``markevery``) draw endpoint markers as a companion scatter. The
endpoints are ordered element by element, start node first. ``markevery`` accepts a positive
stride, a Boolean mask with one value per endpoint, or endpoint indices. The default endpoint
markers are opaque circles of :data:`DEFAULT_MARKER_SIZE`. A truss with more than
:data:`DENSE_ELEMENT_COUNT` elements has no default markers, so it stays legible. Without a
marker face color, each marker repeats the color of its element. The returned objects are the
line collections.

Color scales. A response plot uses one of two scales. The diverging scale of a signed quantity
is symmetric about zero, from ``-max(|response|)`` to ``+max(|response|)``, with
:data:`~designoptpy.core.plotting.style.SIGNED_COLORMAP`. Zero then has the same neutral grey
in every plot, and equal magnitudes of opposite sign have equally strong colors. The
sequential scale of a one-sign quantity uses
:data:`~designoptpy.core.plotting.style.MAGNITUDE_COLORMAP`. With zero included, it runs
from zero to the extreme response, so a pale element carries a small magnitude; for responses
that are all zero or negative, the colormap is reversed, so that pale stays next to zero.
Without zero, it runs from the observed minimum to the observed maximum, and pale is the
smallest value. A scale of zero width is widened by a few rounding units around its value.

Frame and aspect. On two-dimensional axes, the data limits include a frame margin of
:data:`FRAME_MARGIN_FRACTION` times the largest coordinate span on every side.
Support symbols need a larger margin of 12 % of that span. The margin has
the same length in x and y, because both coordinates have one unit; Matplotlib's relative
margins alone leave almost no room in the short direction of a flat truss. The frame margin
replaces them: the functions set the relative margins of two-dimensional axes to zero. The
functions keep the aspect ratio of the axes. Call ``axes.set_aspect("equal")`` to show the true
proportions, also on three-dimensional axes.

Colors and drawing order. The functions keep the font and sizes of the caller's axes and use
the color roles of :mod:`designoptpy.core.plotting.style`. Tol blue marks a truss without
displacements, dark grey a deformed truss and the inputs of the analysis (supports and loads),
and light grey a reference geometry. A deformed truss is not blue, because blue means a
negative response (compression) in the signed response panels beside it. A light geometry
line color (relative luminance above :data:`LIGHT_LINE_LUMINANCE`) is drawn with its red,
green, and blue channels scaled by :data:`LIGHT_LINE_FACTOR`, so thin grey and yellow lines
stay visible on white. DesignOptRs draws light truss lines with the same rule.
The colormaps have no green or red, because green and red mean good and bad
designs in every DesignOptPy figure. From back to front, the layers are the 2-D wall
(:data:`WALL_ZORDER`), the undeformed reference (:data:`REFERENCE_ZORDER`), supports and
loads (:data:`SUPPORT_ZORDER`), the result lines, and the text labels.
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
from matplotlib.colorbar import Colorbar
from matplotlib.colors import Colormap, Normalize, is_color_like, to_rgba, to_rgba_array
from matplotlib.container import BarContainer
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.path import Path
from matplotlib.ticker import Formatter, Locator
from matplotlib.transforms import Affine2D, Bbox, ScaledTranslation, Transform
from matplotlib.typing import ColorType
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
    text_size,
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
compression cue.
"""

HOLLOW_WIDTH_FACTOR = 2.5
"""Width of a hollow member line (outline and core), as a multiple of its solid line width."""

HOLLOW_CORE_FACTOR = 1.05
"""Width of the white core of a hollow member line, as a multiple of its solid line width.

With :data:`HOLLOW_WIDTH_FACTOR`, each outline edge is 0.725 solid widths wide, so it keeps the
member color readable, and the core is wide enough to read as white.
"""

ZERO_MARKER_SIZE = 5.0
"""Size, in points, of the open circle that ``mark_zero`` draws at a zero-response element."""

REFERENCE_ZORDER = 1.5
"""Drawing order of the undeformed reference layer: behind the deformed lines (order 2)."""

REFERENCE_WIDTH_FACTOR = 0.75
"""Line-width factor of the undeformed reference geometry when a deformed geometry is drawn.

The dotted reference needs about three quarters of the result width, so its dots stay visible.
"""

LIGHT_LINE_LUMINANCE = 0.6
"""Relative luminance above which a geometry line color counts as light (see the module
docstring)."""

LIGHT_LINE_FACTOR = 0.8
"""Factor of the red, green, and blue channels of a light geometry line color."""

REFERENCE_MARKER_FACTOR = 0.7
"""Endpoint-marker size factor of the undeformed reference geometry, so its joints stay small."""

FRAME_MARGIN_FRACTION = 0.03
"""Share of the largest coordinate span added around a two-dimensional truss in each direction.

The same length in both directions keeps thick bars and markers at the outer nodes clear of
the axes frame, also in the short direction of a flat truss.
"""

SUPPORT_MARKER_SIZE = 11.0
"""Width of the hatched support base in points."""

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
"""Smallest ratio of bar width to text height at which ranking numbers share one height."""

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

RESPONSE_MAXIMUM_LINEWIDTH = 2.0
"""Default width, in points, of the largest area in a response plot."""

COLORBAR_MINIMUM_LENGTH = 1.6
"""Smallest length, in inches, of the default two-dimensional response colorbar."""

COLORBAR_WIDTH = 0.14
"""Width, in inches, of the default two-dimensional response colorbar."""

COLORBAR_GAP = 0.12
"""Gap, in inches, between the axes box and the default two-dimensional response colorbar."""

COLORBAR_END_GAP = 0.1
"""Share of the colorbar length within which a round tick next to a labeled end is left out.

The response colorbars label both ends of the scale. A round tick closer to an end than this
share would crowd the end label. Zero keeps its tick.
"""

STRUCTURE_DEFORMATION_SCALE = 25.0
"""Default displacement magnification of the structure figure and of sampled trusses.

Truss displacements are often a small fraction of the bar lengths. A magnification of 25
makes them visible without hiding the undeformed shape.
"""

STRUCTURE_MAXIMUM_LINEWIDTH = 3.0
"""Default width, in points, of the largest area in the structure figure."""

INITIAL_MAXIMUM_LINEWIDTH = 2.0
"""Default width, in points, of the largest area of the initial truss in the structure figure.

The initial truss is thinner than the optimized and sampled trusses, so line width tells it
apart also when the colors look alike (grayscale, color vision deficiency).
"""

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
    """Keyword arguments of :func:`plot_truss_deformation` for one truss of a structure figure.

    Every key is optional and has the meaning and domain of the keyword of the same name of
    :func:`plot_truss_deformation`. :func:`plot_truss_structure` and :func:`plot_truss_samples`
    merge a caller mapping over their own defaults. A key that is absent from both takes the
    default of :func:`plot_truss_deformation`. A mapping with another key raises ``TypeError``
    before anything is drawn.

    Attributes
    ----------
    deformation_scale : float
        Finite display magnification of the displacements.
    minimum_linewidth : float or None
        Finite nonnegative width, in points, of the smallest area. None maps zero area to zero
        width.
    maximum_linewidth : float
        Finite nonnegative width, in points, of the largest area.
    truss_options, undeformed_options, deformed_options : mapping or None
        Shared and layer-specific Matplotlib collection and marker options.
    show_node_numbers : bool
        Label joints with zero-based row numbers.
    show_bar_numbers : bool
        Write the one-based element numbers at the midpoints of the drawn result.
    bar_number_options : mapping or None
        Keyword arguments of ``axes.text`` for the bar numbers.

    Notes
    -----
    A top-level caller key replaces its default. A caller ``truss_options`` mapping is merged
    over the default one, so the other default keys stay. A caller key wins also through an
    alias, for example ``color`` over a default ``colors``, because aliases are resolved in
    order, defaults first.
    """

    deformation_scale: float
    minimum_linewidth: float | None
    maximum_linewidth: float
    truss_options: ArtistOptions | None
    undeformed_options: ArtistOptions | None
    deformed_options: ArtistOptions | None
    show_node_numbers: bool
    show_bar_numbers: bool
    bar_number_options: ArtistOptions | None


_DEFORMATION_OPTION_NAMES = TrussDeformationOptions.__optional_keys__
# Defaults of the sampled trusses of a structure figure.
_STRUCTURE_OPTIONS: TrussDeformationOptions = {
    "deformation_scale": STRUCTURE_DEFORMATION_SCALE,
    "maximum_linewidth": STRUCTURE_MAXIMUM_LINEWIDTH,
}
# The optimized truss is blue in both layers, so its undeformed reference differs from the
# reference of the initial truss.
_OPTIMIZED_OPTIONS: TrussDeformationOptions = {
    **_STRUCTURE_OPTIONS,
    "truss_options": {"colors": TOL_BRIGHT["blue"]},
}
# The initial truss is the light grey, thinner reference of the structure figure.
_INITIAL_OPTIONS: TrussDeformationOptions = {
    **_STRUCTURE_OPTIONS,
    "maximum_linewidth": INITIAL_MAXIMUM_LINEWIDTH,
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
    show_node_numbers: bool = False,
    show_bar_numbers: bool = False,
    bar_number_options: ArtistOptions | None = None,
) -> tuple[TrussLineCollection, TrussLineCollection | None]:
    """Plot a truss and, optionally, its magnified deformed geometry.

    Without displacements, the elements are solid Tol blue lines. With displacements, the
    deformed geometry is the solid dark grey (``NEUTRAL_COLOR``) result, so it does not read as
    compression in a signed response panel. The undeformed geometry then becomes a light
    grey (``PHASE_COLOR``) reference: :data:`REFERENCE_WIDTH_FACTOR` times the area-scaled widths,
    joints of :data:`REFERENCE_MARKER_FACTOR` times the marker size, and dotted lines. The
    reference is dotted, not dashed, because the ``compression_style="dashed"`` option of
    :func:`plot_truss_element_response` marks compression with dashes. A truss with more than
    :data:`DENSE_ELEMENT_COUNT` elements gets a solid reference, because short dots break up into
    speckle. Color, lightness, width, and line style tell the two geometries apart, also in
    grayscale. A light line color is drawn darker (see the module docstring). Mark supports and
    loads with :func:`plot_truss_supports_and_loads`.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two- or three-dimensional destination matching the node coordinates.
    node_positions : array_like of shape (n_nodes, 2 or 3)
        Finite undeformed node coordinates.
    connectivity : array_like of shape (n_elements, 2)
        Zero-based node index pairs, at least one element.
    node_displacements : array_like of shape (n_nodes, 2 or 3) or None, default=None
        Finite nodal displacements. None draws no deformed copy.
    cross_section_areas : array_like, default=1.0
        Finite nonnegative scalar or one value per element. It sets the line widths (see the
        module docstring).
    deformation_scale : float, default=1.0
        Finite display magnification of the displacements.
    minimum_linewidth : float or None, default=None
        Finite nonnegative width, in points, of the smallest area. None or NaN maps zero area to
        zero width.
    maximum_linewidth : float, default=1.0
        Finite nonnegative width, in points, of the largest area.
    truss_options : mapping or None, default=None
        Collection and marker options of both geometries (see the module docstring).
    undeformed_options, deformed_options : mapping or None, default=None
        Options of one geometry. They override ``truss_options``.
    show_node_numbers : bool, default=False
        Label joints on the displayed geometry with their zero-based rows in ``node_positions``.
        Use this for small trusses. The labels can overlap in a dense view.
    show_bar_numbers : bool, default=False
        Write the one-based element numbers at the midpoints of the drawn result: the deformed
        geometry when displacements are given, else the undeformed geometry. The numbers are
        small neutral grey text on a tight opaque white box, above all lines. The box hides the
        bar under a number of any width, so no line crosses a number.
    bar_number_options : mapping or None, default=None
        Keyword arguments of ``axes.text`` that override the defaults of the bar numbers.

    Returns
    -------
    undeformed : LineCollection or Line3DCollection
        Undeformed element collection.
    deformed : LineCollection or Line3DCollection or None
        Deformed element collection, or None without displacements.

    Raises
    ------
    ValueError
        If the geometry or a display option is invalid, the axes type does not match the
        coordinates, or the displaced coordinates are not finite. These checks run before
        anything is added to ``axes``.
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
    main_style: dict[str, object] = {
        "colors": TOL_BRIGHT["blue"] if node_displacements is None else NEUTRAL_COLOR,
        "linestyles": "-",
    }
    reference_style: dict[str, object] = {
        "colors": PHASE_COLOR,
        "linestyles": "-" if len(indices) > DENSE_ELEMENT_COUNT else ":",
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
        color = options.get("colors")
        if color is not None and is_color_like(color):
            options["colors"] = _line_color(cast(ColorType, color))
        segments = coordinates[indices]
        layers.append((segments, *_build_layer(segments, options)))

    had_data = axes.has_data()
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
        if show_node_numbers:
            _number_nodes(axes, shapes[-1][0], indices)
        _autoscale(
            axes, np.vstack([coordinates for coordinates, _, _ in shapes]), had_data=had_data
        )
    return layers[0][1], layers[1][1] if len(layers) > 1 else None


def plot_truss_element_response(
    axes: Axes,
    node_positions: ArrayLike,
    connectivity: ArrayLike,
    element_response: ArrayLike,
    *,
    cross_section_areas: ArrayLike = 1.0,
    minimum_linewidth: float | None = None,
    maximum_linewidth: float = RESPONSE_MAXIMUM_LINEWIDTH,
    plot_options: ArtistOptions | None = None,
    show_colorbar: bool = True,
    colorbar_options: ArtistOptions | None = None,
    compression_style: Literal["hollow", "dashed", "solid"] = "hollow",
    include_zero: bool = True,
    signed_scale: bool | None = None,
    show_values: bool = False,
    value_options: ArtistOptions | None = None,
    value_orientation: Literal["horizontal", "along"] = "horizontal",
    show_node_numbers: bool = False,
    mark_zero: bool = False,
    sign_key: bool | None = None,
    **collection_options: object,
) -> TrussLineCollection:
    """Color the elements of a two- or three-dimensional truss by a scalar response.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two- or three-dimensional destination matching the node coordinates.
    node_positions, connectivity : array_like
        Finite node coordinates of shape ``(n_nodes, 2 or 3)`` and zero-based node index pairs of
        shape ``(n_elements, 2)``.
    element_response : array_like of shape (n_elements,)
        Finite response of each element, such as the axial force.
    cross_section_areas : array_like, default=1.0
        As in :func:`plot_truss_deformation`.
    minimum_linewidth : float or None, default=None
        As in :func:`plot_truss_deformation`.
    maximum_linewidth : float, default=RESPONSE_MAXIMUM_LINEWIDTH
        As in :func:`plot_truss_deformation`. The default is wider than a geometry line, so the
        color of each element is readable.
    plot_options : mapping or None, default=None
        Collection and marker options (see the module docstring).
    show_colorbar : bool, default=True
        Add a colorbar of the response scale (see Notes). The colorbar labels both ends of the
        scale, so the darkest colors have a value, and round ticks between them.
    colorbar_options : mapping or None, default=None
        Keyword arguments of :meth:`matplotlib.figure.Figure.colorbar`, such as ``label``,
        ``location``, ``shrink``, ``pad``, or ``cax``. A ``ticks`` or ``format`` entry replaces
        the end labels.
    compression_style : {"hollow", "dashed", "solid"}, default="hollow"
        Line style of the elements with a negative response, which is compression for axial
        forces with tension positive. The style is a second cue for the sign, because both ends
        of the diverging colormap are dark and look alike in grayscale. ``"hollow"`` draws an
        outline in the element color around a white core (see Notes). ``"dashed"`` draws
        dashes. ``"solid"`` gives no cue. A response within :data:`ZERO_RESPONSE_TOLERANCE` times
        the largest magnitude counts as zero and stays solid. A ``linestyles`` option replaces
        this choice.
    include_zero : bool, default=True
        For the sequential scale, extend the scale to zero, so the color of each element is
        proportional to its magnitude. False uses the observed minimum and maximum, for
        quantities with a meaningful offset.
    signed_scale : bool or None, default=None
        True selects the diverging scale and False the sequential scale (see the module
        docstring). None selects the diverging scale when the responses have both signs. Use True
        for a signed quantity, such as an axial force, whose values happen to have one sign: zero
        then stays neutral grey and compression stays blue, as in plots with both signs. A
        ``cmap`` or ``norm`` option replaces the default scale.
    show_values : bool, default=False
        Write each signed response at its element midpoint, a sign cue that survives grayscale
        printing. Use it for small trusses. The labels share one number of decimals, which gives
        the largest magnitude three significant digits. They are mathematical text on an opaque
        rounded white box, which covers the bar under the text and keeps dash ends away from a
        minus sign.
    value_options : mapping or None, default=None
        Keyword arguments of ``axes.text`` that override the defaults of the value labels.
    value_orientation : {"horizontal", "along"}, default="horizontal"
        Direction of the value labels on two-dimensional axes. ``"horizontal"`` is fastest to
        read. ``"along"`` turns each label to the direction of its bar, kept upright, so labels of
        neighboring inclined bars do not collide in a narrow figure, such as one column of a
        paper. A ``rotation`` entry in ``value_options`` replaces this choice.
    show_node_numbers : bool, default=False
        Label joints as in :func:`plot_truss_deformation` to trace them across panels.
    mark_zero : bool, default=False
        Draw a small open circle at the midpoint of each element whose response counts as zero
        (within :data:`ZERO_RESPONSE_TOLERANCE` times the largest magnitude), such as a
        zero-force bar. The diverging colormap is grey near zero, so a small response and a zero
        response look alike; the circle marks the zeros. Use it for forces and stresses, not for
        a quantity whose small values matter, such as the geometric strain.
    sign_key : bool or None, default=None
        Add a key of two line samples next to the colorbar: "tension" (solid) and
        "compression" (``compression_style``). None adds it when the colorbar is drawn and some
        element has the compression cue. Pass False when a shared figure key names the line
        styles.
    **collection_options : object
        Direct options. They override ``plot_options``.

    Returns
    -------
    LineCollection or Line3DCollection
        The response-colored collection added to ``axes``. It has one segment per element, in
        element order, except that a hollow element has two consecutive segments: the outline,
        then the core. The array of the collection holds the response of each segment; the
        core entries are masked, and the colormap draws masked entries white.

    Raises
    ------
    ValueError
        If the geometry, the responses, the axes type, or a display option is invalid. This
        check and the TypeError check run before anything is added to ``axes``.
    TypeError
        If ``show_colorbar`` is True and ``colorbar_options`` holds a keyword that
        :meth:`matplotlib.figure.Figure.colorbar` does not accept.

    Notes
    -----
    A hollow element is :data:`HOLLOW_WIDTH_FACTOR` times as wide as a solid element of the
    same area, so compare widths only between elements of one sign. Its outline and core are
    consecutive segments of the one collection, so a later element that crosses it covers both,
    and the crossing keeps the hollow look. Matplotlib draws the segments of a 3-D collection
    in element order, not in depth order.

    The endpoint markers default to neutral dark grey joints (``NEUTRAL_COLOR``) above the lines,
    so a node that joins elements of different response has one defined color. Pass
    ``markerfacecolor=None`` to color each marker by the response of its element.

    Colorbar placement on two-dimensional axes: a colorbar made with ``ax=axes`` spans the layout
    cell of the axes. When an equal aspect ratio makes the axes box flatter than its cell, that
    colorbar is several times taller than the drawing. The default colorbar is therefore a thin
    bar to the right of the axes box, as tall as the box but at least
    :data:`COLORBAR_MINIMUM_LENGTH`, and centered on the box. A flat truss (see
    :data:`FLAT_TRUSS_RATIO`) gets a horizontal colorbar above the box instead, 0.6 times the box
    width, because an equal-aspect flat truss leaves little height but free width. The box is then
    anchored lower in its cell, so the box and the colorbar are centered together. A placement
    entry in ``colorbar_options`` (``location``, ``orientation``, ``cax``, ``ax``, ``shrink``,
    ``pad``, ``fraction``, ``aspect``, ``anchor``, or ``panchor``) selects
    Matplotlib's own placement, so that the entry takes effect. With constrained layout and an
    equal aspect ratio, give the figure a height that suits the truss; otherwise the box shrinks
    inside its layout cell and leaves empty bands. On three-dimensional axes, the defaults
    ``shrink=0.7`` and ``pad=0.1`` keep the colorbar clear of the z-axis label.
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
    # A response within the tolerance is rounding noise of a zero-force member.
    zero_limit = ZERO_RESPONSE_TOLERANCE * float(np.max(np.abs(response)))
    compression_style = parse_choice(
        compression_style, ("hollow", "dashed", "solid"), name="compression_style"
    )
    compressed = response < -zero_limit
    cue = compression_style != "solid" and "linestyles" not in options and bool(np.any(compressed))
    if cue and compression_style == "dashed":
        options["linestyles"] = ["--" if value else "-" for value in compressed]
    default_cmap, default_norm = _response_color_scale(
        response, signed=signed, include_zero=include_zero
    )
    options.setdefault("cmap", default_cmap)
    options.setdefault("norm", default_norm)
    segments = positions[indices]
    collection, markers = _build_layer(segments, options, scalar_values=response)
    if cue and compression_style == "hollow":
        _make_hollow(collection, segments, response, compressed, colors=options.get("colors"))
    if markers is not None and isinstance(axes, Axes3D):
        # Depth shading would fade distant joints into the bars underneath.
        markers[1]["depthshade"] = False
    if markers is not None and "zorder" not in options:
        # The joints lie above the lines: a hollow line is wider than a joint marker, so a
        # marker below it would leave the open line ends visible at the joint.
        markers[1]["zorder"] = collection.get_zorder() + 0.1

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
        if show_node_numbers:
            _number_nodes(axes, positions, indices)
        zeros = np.abs(response) <= zero_limit
        if mark_zero and np.any(zeros):
            # White face and dark edge: a ring that differs from the grey bar and the dark joints.
            middles = segments[zeros].mean(axis=1)
            area = ZERO_MARKER_SIZE**2
            zorder = collection.get_zorder() + 0.2
            if isinstance(axes, Axes3D):
                axes.scatter(
                    *middles.T,
                    depthshade=False,
                    marker="o",
                    s=area,
                    facecolors="white",
                    edgecolors=NEUTRAL_COLOR,
                    linewidths=1.0,
                    zorder=zorder,
                )
            else:
                axes.scatter(
                    middles[:, 0],
                    middles[:, 1],
                    marker="o",
                    s=area,
                    facecolors="white",
                    edgecolors=NEUTRAL_COLOR,
                    linewidths=1.0,
                    zorder=zorder,
                )
        if show_colorbar and (cue if sign_key is None else sign_key):
            _add_sign_key(collection, compression_style)
    return collection


def member_line_key(
    color: ColorType,
    *,
    style: Literal["solid", "dashed", "hollow"] = "solid",
    linewidth: float = 2.0,
) -> Line2D:
    """Return a legend handle that draws a member line as :func:`plot_truss_element_response` does.

    Use it for the "tension" and "compression" entries of a key that several response panels
    share.

    Parameters
    ----------
    color : color
        Member color, such as an end color of the signed colormap.
    style : {"solid", "dashed", "hollow"}, default="solid"
        Line style, as ``compression_style`` of :func:`plot_truss_element_response`.
    linewidth : float, default=2.0
        Positive finite solid line width, in points. A hollow line is
        :data:`HOLLOW_WIDTH_FACTOR` times as wide.

    Returns
    -------
    matplotlib.lines.Line2D
        Unplaced line handle without data.

    Raises
    ------
    ValueError
        If ``style`` is not a listed name or ``linewidth`` is not positive and finite.
    """
    style = parse_choice(style, ("solid", "dashed", "hollow"), name="style")
    if not (isfinite(linewidth) and linewidth > 0.0):
        raise ValueError("linewidth must be positive and finite")
    if style != "hollow":
        return Line2D(
            [], [], color=color, linestyle="-" if style == "solid" else "--", linewidth=linewidth
        )
    # The line draws the outline; a path effect then draws the white core over it.
    white = (1.0, 1.0, 1.0, to_rgba(color)[3])
    core = patheffects.Stroke(linewidth=HOLLOW_CORE_FACTOR * linewidth, foreground=white)
    return Line2D(
        [],
        [],
        color=color,
        linewidth=HOLLOW_WIDTH_FACTOR * linewidth,
        solid_capstyle="butt",
        path_effects=[patheffects.Normal(), core],
    )


def plot_truss_response_ranking(
    axes: Axes,
    element_response: ArrayLike,
    *,
    limit: float | None = None,
    signed_scale: bool | None = None,
    include_zero: bool = True,
    label_extremes: int = 3,
    count_labels: tuple[str, str, str] | None = ("compression", "zero", "tension"),
    bar_options: ArtistOptions | None = None,
) -> BarContainer:
    """Plot the element responses sorted from smallest to largest, one bar per element.

    A response plot of a dense truss shows the spatial pattern but not the distribution: how many
    bars are in tension, in compression, or beyond a limit. The ranking shows that distribution at
    any element count. The sign reads from the bar direction, so it needs no color. The colors
    repeat the scale of :func:`plot_truss_element_response`, so a bar has the color of its element
    in a response plot of the same data. The element numbers at the extremes connect the ranking
    to the bar numbers of :func:`plot_truss_deformation`. The function sets no axis labels; a
    typical x label is "bar rank (sorted by response)".

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two-dimensional destination.
    element_response : array_like of shape (n_elements,)
        Nonempty finite response of each element, such as the axial force.
    limit : float or None, default=None
        Positive finite limit, drawn as a dashed line at ``+limit`` and, for a diverging scale,
        also at ``-limit``, each labeled with its value. The line lies above the bars, with a
        thin white casing. A bar beyond a drawn line is hatched and outlined, and a legend entry
        "over limit" names the hatch. None draws no limit line.
    signed_scale : bool or None, default=None
        As in :func:`plot_truss_element_response`.
    include_zero : bool, default=True
        As in :func:`plot_truss_element_response`.
    label_extremes : int, default=3
        Number of extreme bars, at least zero, that get their one-based element number: at both
        ends of the ranking for a diverging scale, and at the end of the largest magnitude for a
        sequential scale. Ties can add more (see Notes). Zero writes no numbers.
    count_labels : tuple of str or None, default=("compression", "zero", "tension")
        Names of the negative, zero, and positive responses. For a diverging scale, each nonempty
        group gets the label ``"<name>: <n> bars"`` next to the zero line, in the middle of its
        ranks. The default names suit axial forces and stresses with tension positive. None
        writes no counts.
    bar_options : mapping or None, default=None
        Keyword arguments of :meth:`matplotlib.axes.Axes.bar` that override the defaults.

    Returns
    -------
    matplotlib.container.BarContainer
        The bars in rank order: bar ``k`` shows the ``k``-th smallest response.

    Raises
    ------
    ValueError
        If the responses are empty or not finite, ``limit`` is not positive and finite, or
        ``label_extremes`` is negative. These checks run before anything is added to ``axes``.

    Notes
    -----
    The bars are 0.8 ranks wide for at most :data:`DENSE_ELEMENT_COUNT` elements. For more, they
    touch (width 1), so a dense ranking reads as a continuous profile. The zero line is thin dark
    grey. A response within :data:`ZERO_RESPONSE_TOLERANCE` times the largest magnitude counts as
    zero, as for the dashes of :func:`plot_truss_element_response`. A bar is over the limit only
    when it passes the line by more than this tolerance, so a response at the limit up to rounding
    is not marked.

    Element numbers:

    - A tie is a bar whose response differs from the last labeled response of its end by at most
      :data:`ZERO_RESPONSE_TOLERANCE` times the largest magnitude. It is named too, so equal
      responses, for example of symmetric bars, get their numbers together. The two ends can
      therefore list different counts. When the two ends overlap (few bars), each element is
      named once.
    - Each number sits outside its bar end, horizontal and in dark grey. When a bar is narrower
      than :data:`LABEL_FIT_FACTOR` times the text height, neighboring numbers alternate between
      two heights, so they cannot merge. The data limits extend by :data:`LABEL_HEADROOM` of the
      response range, so the numbers stay inside the axes. A legend title states "labels: bar
      numbers".
    - In a dense ranking (more than :data:`DENSE_ELEMENT_COUNT` bars), a bar is narrower than one
      digit. Each end then gets one label that lists its numbers in rank order, left to right
      like the bars, for example ``"bars 108, 109, 110"``, aligned inward at the extreme bar. It
      lists at most :data:`LABEL_LIST_LIMIT` numbers and counts the rest ("and 94 more").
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
    levels = () if limit is None else ((limit, -limit) if signed else (limit,))
    # A bar beyond a drawn limit line by more than rounding noise is over the limit.
    zero_limit = ZERO_RESPONSE_TOLERANCE * float(np.max(np.abs(response)))
    over = np.zeros(response.size, dtype=bool)
    for level in levels:
        over |= ranked > level + zero_limit if level > 0.0 else ranked < level - zero_limit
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
        halo = [patheffects.withStroke(linewidth=2.6, foreground="white")]
        level_axes = axes.get_yaxis_transform()  # x in axes fraction, y in data
        for level in levels:
            # Above the bars: the line must stay visible where bars exceed it.
            # A thin white casing keeps the dashes visible over dark bars.
            axes.axhline(
                level,
                color=NEUTRAL_COLOR,
                linewidth=1.0,
                linestyle="--",
                zorder=2.6,
                path_effects=halo,
            )
            # The label sits at the middle of the ranking, where the sorted bars are shortest,
            # on the outer side of its line, 3 points clear of the line and its white casing.
            axes.annotate(
                f"limit ${level:+g}$",
                (0.5, level),
                xycoords=level_axes,
                xytext=(0.0, 3.0 if level > 0.0 else -3.0),
                textcoords="offset points",
                ha="center",
                va="bottom" if level > 0.0 else "top",
                fontsize=text_size("text"),
                color=NEUTRAL_COLOR,
                path_effects=[patheffects.withStroke(linewidth=3.0, foreground="white")],
                zorder=2.7,
            )
        for bar, beyond in zip(bars, over, strict=True):
            if beyond:
                # A white hatch and a dark outline mark the bar on dark and light colors.
                bar.set(hatch="////", hatchcolor="white", edgecolor=NEUTRAL_COLOR, linewidth=1.2)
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
        ends = []
        for end in (small_end, large_end):
            if len(end) and end.start == 0:
                stop = end.stop
                while stop < response.size and ranked[stop] <= ranked[end.stop - 1] + zero_limit:
                    stop += 1
                end = range(0, stop)
            elif len(end):
                start = end.start
                while start > 0 and ranked[start - 1] >= ranked[end.start] - zero_limit:
                    start -= 1
                end = range(start, response.size)
            ends.append(end)
        small_end, large_end = ends
        if len(small_end) and len(large_end):
            # Few bars: the two ends can overlap; each element is named once.
            large_end = range(max(large_end.start, small_end.stop), large_end.stop)
        # Narrow bars: neighboring numbers alternate between two heights, so they cannot merge.
        # The narrowest drawn bar decides, so a caller width per bar works too.
        narrowest = min(abs(float(bar.get_width())) for bar in bars)
        alternate = not _bars_fit_numbers(axes, response.size, narrowest)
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
                    ("bar " if len(end) == 1 else "bars ") + ", ".join(numbers),
                    (float(ranks[outer]), value),
                    xytext=(2.0 if outer == 0 else -2.0, 3.0 if value >= 0.0 else -3.0),
                    textcoords="offset points",
                    ha="left" if outer == 0 else "right",
                    va="bottom" if value >= 0.0 else "top",
                    fontsize=text_size("text"),
                    color=NEUTRAL_COLOR,
                )
                continue
            for step, position in enumerate(end):
                value = float(ranked[position])
                offset = 3.0 + 9.0 * (step % 2) * float(alternate)
                axes.annotate(
                    str(int(order[position]) + 1),
                    (float(ranks[position]), value),
                    xytext=(0.0, offset if value >= 0.0 else -offset),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if value >= 0.0 else "top",
                    fontsize=text_size("text"),
                    color=NEUTRAL_COLOR,
                )
        if signed and count_labels is not None:
            # Counts per sign group, written next to the zero line on the side that the bars of
            # the group leave free: above it for the negative bars, below it for the others.
            groups = (
                (ranked < -zero_limit, count_labels[0], "bottom"),
                (np.abs(ranked) <= zero_limit, count_labels[1], "bottom"),
                (ranked > zero_limit, count_labels[2], "top"),
            )
            for members, name, align in groups:
                number = int(np.count_nonzero(members))
                if number == 0:
                    continue
                middle = float(np.mean(ranks[members]))
                axes.annotate(
                    f"{name}: {number} bar{'' if number == 1 else 's'}",
                    (middle, 0.0),
                    xytext=(0.0, 4.0 if align == "bottom" else -4.0),
                    textcoords="offset points",
                    ha="center",
                    va=align,
                    fontsize=text_size("text"),
                    color=NEUTRAL_COLOR,
                )
        axes.set_xlim(0.5 - 0.5 * float(dense), response.size + 0.5 + 0.5 * float(dense))
        named = count > 0 and not dense
        if named or np.any(over):
            # The key names the hatch and states what the numbers are; the upper left corner is
            # free, because the sorted bars start with the smallest responses.
            handles = []
            if np.any(over):
                handles.append(
                    Patch(
                        facecolor="white",
                        edgecolor=NEUTRAL_COLOR,
                        hatch="////",
                        hatchcolor=NEUTRAL_COLOR,
                        label="over limit",
                    )
                )
            axes.legend(
                handles=handles,
                title="labels: bar numbers" if named else None,
                loc="upper left",
                fontsize=text_size("legend"),
                title_fontsize=text_size("legend"),
            )
        if count:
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

    A pinned support fixes every coordinate. Its grey triangle rests on hatched ground.
    A roller support fixes some coordinates. Two wheels separate its white triangle from the ground.
    The symbols show the support type. Prescribed coordinates determine the constrained directions.
    Symbols sit below their nodes. When all pins lie on a supported left edge, they face left
    to keep the bars clear. The edge must have at least two supported nodes at the smallest x.

    Each arrow ends at its node and points in the load direction: the arrow pushes on the node.
    With ``connectivity``, an arrow whose shaft would lie within :data:`LOAD_BAR_ANGLE` of a bar
    of its node starts at the node and points away from it instead: the arrow pulls on the node,
    so the bar does not hide it. Both forms show the same force direction. The arrow lengths are
    proportional to the load magnitudes. The arrows are dark grey, because a load is an input of
    the analysis, not a result. State the load magnitudes elsewhere, for example in a legend entry.
    The data limits grow to include the arrow tails.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two- or three-dimensional destination matching the node coordinates.
    node_positions : array_like of shape (n_nodes, 2 or 3)
        Finite undeformed node coordinates.
    prescribed_displacements : array_like of shape (n_nodes, 2 or 3) or None, default=None
        Supports in the convention of :class:`designoptpy.truss.TrussModel`: Boolean True, or a
        finite number, marks a prescribed coordinate; False or NaN marks a free one. Infinite
        values raise. None draws no supports.
    node_forces : array_like of shape (n_nodes, 2 or 3) or None, default=None
        Finite applied nodal loads. None or all-zero loads draw no arrows.
    connectivity : array_like of shape (n_elements, 2) or None, default=None
        Zero-based element node pairs. They let an arrow that would lie along a bar pull instead.
        None makes every arrow push.
    load_length : float or None, default=None
        Positive finite length, in coordinate units, of the arrow of the largest load. None uses
        :data:`LOAD_LENGTH_FRACTION` times the largest coordinate span, or
        :data:`LOAD_LENGTH_FRACTION_3D` on three-dimensional axes. On three-dimensional axes, an
        arrow stops :data:`LOAD_TIP_GAP_3D` of its length short of its node, so the node marker
        does not cover the arrowhead.
    support_options : mapping or None, default=None
        Keyword arguments of ``axes.scatter`` that override the support-marker defaults of both
        support kinds. The size ``s`` is one positive area or one area per node, shape
        ``(n_nodes,)``. A caller ``marker``, or one area per node, is centered on its node,
        because one offset can align the tips of only one marker size.
    load_options : mapping or None, default=None
        Keyword arguments that override the arrow defaults: of
        :class:`matplotlib.patches.FancyArrowPatch` on two-dimensional axes and of
        :meth:`mpl_toolkits.mplot3d.axes3d.Axes3D.quiver` on three-dimensional axes.

    Returns
    -------
    supports : list of matplotlib.collections.PathCollection
        Zero, one, or two marker collections: pinned supports, then roller supports. Empty kinds
        are omitted.
    loads : list of matplotlib.artist.Artist
        One arrow patch per loaded node on two-dimensional axes, or one line collection of all
        arrows on three-dimensional axes. Empty without loads. A two-dimensional arrow is also
        its own legend key; on three-dimensional axes, use :func:`load_legend_key`.

    Raises
    ------
    ValueError
        If the coordinates, supports, loads, support sizes, or ``load_length`` are invalid, the
        axes type does not match the coordinates, or all nodes coincide while a load exists and
        ``load_length`` is None. These checks run before anything is added to ``axes``.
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

    support_defaults: dict[str, object] = {
        "s": SUPPORT_MARKER_SIZE**2,
        "edgecolors": NEUTRAL_COLOR,
        "linewidths": 0.8,
        "zorder": SUPPORT_ZORDER,
    }
    sizes = np.asarray((support_options or {}).get("s", support_defaults["s"]), dtype=float)
    if sizes.ndim > 1 or (sizes.ndim == 1 and len(sizes) != len(positions)):
        raise ValueError("support_options['s'] must be one area or one area per node")
    full = np.all(supported, axis=1)
    left = positions[:, 0] == np.min(positions[:, 0])
    wall = bool(np.all(left[full]) and np.count_nonzero(left & supported.any(axis=1)) >= 2)
    rollers = np.any(supported, axis=1) & ~full
    kinds = [
        (full, _support_marker(True, wall), wall, PHASE_COLOR, "pinned support"),
        (rollers, _support_marker(False, False), False, "white", "roller support"),
    ]
    supports: list[PathCollection] = []
    loads: list[Artist] = []
    had_data = axes.has_data()
    with _undo_on_failure(axes):
        for mask, marker, sideways, fill, label in kinds:
            if np.any(mask):
                kind = {"marker": marker, "facecolors": fill, "label": label}
                options = normalize_kwargs({**support_defaults, **kind}, PathCollection)
                caller = normalize_kwargs(dict(support_options or {}), PathCollection)
                if "color" in caller:
                    options.pop("facecolor", None)
                    options.pop("edgecolor", None)
                options = cast(dict[str, Any], {**options, **caller})
                if three_d:
                    options.setdefault("depthshade", False)
                if sizes.ndim:
                    options["s"] = sizes[mask]
                elif options["marker"] is marker:
                    options["transform"] = _support_offset(axes, float(sizes), sideways)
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
                arrow = _LoadArrow(tuple(start), tuple(end), **options)
                axes.add_patch(arrow)
                loads.append(arrow)
        _autoscale(
            axes, np.vstack([positions, starts, ends]), had_data=had_data, supports=bool(supports)
        )
    return supports, loads


class _LoadArrow(FancyArrowPatch):
    """Load arrow that a legend draws as an arrow; see :func:`load_legend_key`."""


class _LoadArrowHandler(HandlerBase):
    """Draw a :class:`_LoadArrow` legend handle as a load arrow across the handle width."""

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
        """Return one arrow from the left to the right end of the handle box, at mid-height.

        Parameters
        ----------
        legend : matplotlib.legend.Legend
            Legend that draws the entry. Not used by this handler.
        orig_handle : _LoadArrow
            Handle whose color and line width the key arrow takes.
        xdescent, ydescent, width, height : float
            Handle box, in legend handle units.
        fontsize : float
            Legend font size in points. It sets the arrowhead size.
        trans : matplotlib.transforms.Transform
            Transform of the handle box.

        Returns
        -------
        list of matplotlib.artist.Artist
            The key arrow.
        """
        arrow = cast(_LoadArrow, orig_handle)
        middle = 0.5 * height - ydescent
        key = _LoadArrow(
            (-xdescent, middle),
            (width - xdescent, middle),
            arrowstyle=arrow.get_arrowstyle(),
            mutation_scale=fontsize,
            color=arrow.get_edgecolor(),
            linewidth=arrow.get_linewidth(),
            shrinkA=0.0,
            shrinkB=0.0,
            transform=trans,
        )
        return [key]


# Matplotlib chooses a legend handler by the type of the handle. The entry covers only the
# private _LoadArrow type, so no other legend changes.
Legend.update_default_handler_map({_LoadArrow: _LoadArrowHandler()})


def load_legend_key(color: ColorType = NEUTRAL_COLOR, linewidth: float = 1.2) -> FancyArrowPatch:
    """Return a legend handle that any Matplotlib legend draws as a load arrow.

    Use it as the handle of an "applied load" entry, for example of a key shared by the panels
    of a figure. A line with an arrow marker would put the arrowhead in the middle of the key.

    Parameters
    ----------
    color : color, default=NEUTRAL_COLOR
        Arrow color, as in :func:`plot_truss_supports_and_loads`.
    linewidth : float, default=1.2
        Positive finite shaft width, in points.

    Returns
    -------
    matplotlib.patches.FancyArrowPatch
        Unplaced arrow handle. The legend draws it across the handle width, with the head at the
        right end and a head size of the legend font size.
    """
    return _LoadArrow((0.0, 0.0), (1.0, 0.0), arrowstyle="-|>", color=color, linewidth=linewidth)


def _support_marker(pinned: bool, sideways: bool) -> MarkerStyle:
    """Keep the symbol centered so the legend and the drawing use the same path."""
    base = -2.6 if pinned else 0.2
    paths = [
        Path([(0, 5), (-4.5, base), (4.5, base), (0, 5)], closed=True),
        Path([(-6, -2.6), (6, -2.6)]),
        *(Path([(x, -2.6), (x - 2, -5)]) for x in (-3, 0, 3, 6)),
    ]
    if not pinned:
        paths.extend(Path.circle((x, -1.2), 1.4) for x in (-2.4, 2.4))
    path = Path.make_compound_path(*paths)
    if sideways:
        path = path.transformed(Affine2D().rotate_deg(-90))
    return MarkerStyle(path)


def _support_offset(axes: Axes, marker_area: float, sideways: bool) -> Transform:
    """Move the symbol so its tip touches the node at every zoom level.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes that draw the support markers.
    marker_area : float
        Scatter marker area ``s``, in points squared.
    sideways : bool
        Place the support on the left of the node.

    Returns
    -------
    matplotlib.transforms.Transform
        Offset transform that puts the apex of each triangle on its node.
    """
    # Matplotlib scales the 12-unit base to sqrt(s) points. The tip is 5 units from center.
    shift = np.sqrt(marker_area) * (5.0 / 12.0) / 72.0
    figure = cast(Any, axes.get_figure())
    dx, dy = (-shift, 0.0) if sideways else (0.0, -shift)
    return axes.transData + ScaledTranslation(dx, dy, figure.dpi_scale_trans)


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

    The wall marks where a structure is supported, for example a truss fixed to a building. It
    does not model support constraints. On two-dimensional axes, the wall is a thick dark grey
    line of :data:`WALL_LINEWIDTH` with butt caps. On three-dimensional axes, it is a translucent
    light grey rectangle (opacity :data:`WALL_FACE_ALPHA`) with a dark grey edge; a white face
    would be invisible on a white background. The data limits include the wall.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two- or three-dimensional destination matching the node coordinates.
    node_positions : array_like of shape (n_nodes, 2 or 3)
        Finite truss node coordinates, at least one node.
    supported : array_like of bool of shape (n_nodes,) or None, default=None
        Mask of the nodes that the wall must cover. None, or a mask without True, covers all
        nodes.
    position : float, default=0.0
        Finite x coordinate of the wall plane.
    margin_fraction : float or None, default=None
        Finite nonnegative margin beyond the covered nodes, as a share of their coordinate range
        (see Notes). None uses :data:`WALL_MARGIN_FRACTION` in 2-D and
        :data:`WALL_MARGIN_FRACTION_3D` in 3-D.
    wall_options : mapping or None, default=None
        Keyword arguments that override the defaults: of :class:`matplotlib.lines.Line2D` in 2-D
        and of :class:`mpl_toolkits.mplot3d.art3d.Poly3DCollection` in 3-D. Matplotlib aliases
        such as ``lw`` and ``fc`` are accepted.

    Returns
    -------
    matplotlib.lines.Line2D or mpl_toolkits.mplot3d.art3d.Poly3DCollection
        The wall line (2-D) or the wall rectangle (3-D), with the label ``"support wall"``.

    Raises
    ------
    ValueError
        If the coordinates are not finite or do not have two or three columns, ``supported`` is
        not a Boolean mask with one value per node, ``position`` is not finite,
        ``margin_fraction`` is negative or not finite, the axes type does not match the
        coordinates, or the wall extent leaves the floating-point range. These checks run before
        anything is added to ``axes``.

    Notes
    -----
    For each axis parallel to the wall (y in 2-D; y and z in 3-D), let ``lo`` and ``hi`` be the
    smallest and largest coordinates of the covered nodes, and ``r = hi - lo``. A zero ``r``, for
    example of one supported node, is replaced by the largest coordinate span of all nodes, or by
    one when all nodes coincide, so the wall never collapses to a point. The wall spans
    ``[lo - f r, hi + f r]`` with the margin fraction ``f``. The rule scales with the size of the
    truss, so the wall fits trusses in any unit. For example, a truss supported at y and z in
    [0, 1] gets the wall [-0.1, 1.1] in 2-D and [-0.5, 1.5] squared in 3-D with the default
    fractions.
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
        had_data = axes.has_data()
        with _undo_on_failure(axes):
            axes.add_line(line)
            _autoscale(axes, np.array([[wall, lower], [wall, upper]]), had_data=had_data)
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
    had_data = axes.has_data()
    with _undo_on_failure(axes):
        cast(Axes3D, axes).add_collection3d(surface)
        _autoscale(axes, corners, had_data=had_data)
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
    :func:`plot_truss_deformation`. Many overlaid samples show how much the designs of a solution
    space vary.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two- or three-dimensional destination matching the node coordinates.
    definition : TrussApplicationDefinition
        Base geometry with NaN at the movable coordinates, and the connectivity.
    designs : array_like of shape (n_samples, n_movable_coordinates)
        Finite design rows. Zero rows draw nothing.
    node_displacements : array_like or None, default=None
        Finite ``(n_samples, n_nodes, n_dimensions)`` displacements of each sample. For one sample,
        reshape a flattened row ``[ux1, uy1, ux2, ...]`` with
        ``row.reshape(1, n_nodes, n_dimensions)``.
        None draws no deformed copies.
    colors : sequence of Matplotlib colors or None, default=None
        One color per sample. None selects the colors of Notes.
    cross_section_areas : array_like, default=1.0
        As in :func:`plot_truss_deformation`.
    options : TrussDeformationOptions or None, default=None
        Options of every sample, merged over the defaults ``deformation_scale``
        :data:`STRUCTURE_DEFORMATION_SCALE` and ``maximum_linewidth``
        :data:`STRUCTURE_MAXIMUM_LINEWIDTH`.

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
        If the designs, displacements, or colors do not have the documented shapes and domains,
        or the axes type does not match the coordinates. These checks run before anything is
        drawn. A display value inside ``options`` is checked when its sample is drawn; when one
        fails, the axes are left unchanged.

    Notes
    -----
    Color of sample ``i``: ``colors[i]`` when ``colors`` is given; else the color of
    ``options["truss_options"]`` (its ``color`` or ``colors`` key) for every sample; else the
    cycle cyan, yellow, purple (``ITEM_COLORS[1 + i % 3]``). The cycle leaves out blue, the color
    of the optimized truss, and contains no red or green. The sample color replaces only the
    color of the shared ``truss_options``; the other caller styles stay. Layer options
    (``undeformed_options``, ``deformed_options``) still override it.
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
    """Artists of one structure figure, grouped by meaning.

    :func:`plot_truss_structure` returns this record. A group that was not drawn is None or an
    empty tuple.

    Attributes
    ----------
    initial, optimized : tuple or None
        ``(undeformed, deformed)`` line collections of the initial and the optimized truss.
        ``deformed`` is None without displacements. None when the truss was not drawn.
    samples : tuple of tuple
        One ``(undeformed, deformed)`` pair per sampled truss, in sample order.
    wall : Line2D or Poly3DCollection or None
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
    initial structure, the optimized structure, how a load deforms them (magnified), where the
    structure is supported, where the load acts, and how much sampled designs vary.

    Layers, in drawing order:

    1. Sampled trusses, one per row of ``sample_designs`` (:func:`plot_truss_samples`).
    2. The initial truss, light grey and thinner. It is drawn when ``initial_design`` is given,
       or when the base geometry has no movable coordinate (then the base is the initial truss).
    3. The optimized truss, Tol blue in both layers, drawn only when ``optimized_design`` is
       given.
    4. The support wall (``show_wall``), with :func:`plot_truss_wall`.
    5. Support markers (``show_supports``) and load arrows (``show_loads``), with
       :func:`plot_truss_supports_and_loads`.
    6. The legend (``show_legend``).

    Each truss with displacements gets an undeformed reference and its deformed copy, as in
    :func:`plot_truss_deformation`; the reference keeps the color of its truss. Afterwards the
    axes get an equal aspect ratio, and their axis lines, ticks, and labels are hidden unless
    ``show_axes``.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two-dimensional axes for two-column node coordinates, ``Axes3D`` for three columns.
    definition : TrussApplicationDefinition
        Base geometry with NaN at the movable coordinates, connectivity, supports
        (``prescribed_displacements``), and loads (``node_forces``).
    initial_design, optimized_design : array_like or None, default=None
        One design of ``n_movable_coordinates`` finite values, shape ``(n,)`` or ``(1, n)``, in
        the order of :func:`~designoptpy.truss.models.movable_node_positions`.
    initial_displacements, optimized_displacements : array_like or None, default=None
        Finite ``(n_nodes, n_dimensions)`` displacements of the drawn initial or optimized truss.
    sample_designs : array_like of shape (n_samples, n_movable_coordinates) or None, default=None
        Finite designs of the sampled trusses.
    sample_displacements : array_like or None, default=None
        Finite ``(n_samples, n_nodes, n_dimensions)`` displacements of the sampled trusses.
    sample_colors : sequence of Matplotlib colors or None, default=None
        One color per sample, as in :func:`plot_truss_samples`.
    cross_section_areas : array_like, default=1.0
        Finite nonnegative scalar or one value per element. It sets the line widths of every
        truss.
    initial_options, optimized_options, sample_options : TrussDeformationOptions, default=None
        Options of each truss kind, merged over the defaults: ``deformation_scale``
        :data:`STRUCTURE_DEFORMATION_SCALE` for all three; ``maximum_linewidth``
        :data:`INITIAL_MAXIMUM_LINEWIDTH` and ``truss_options`` ``{"colors": PHASE_COLOR}`` for
        the initial truss; ``maximum_linewidth`` :data:`STRUCTURE_MAXIMUM_LINEWIDTH` for the
        optimized and sampled trusses, and ``truss_options`` ``{"colors": TOL_BRIGHT["blue"]}``
        for the optimized truss.
    show_wall : bool, default=True
        Draw the support wall.
    wall_position : float, default=0.0
        Finite x coordinate of the wall plane.
    wall_margin_fraction : float or None, default=None
        Finite nonnegative wall margin, as in :func:`plot_truss_wall`.
    wall_options : mapping or None, default=None
        Wall options, as in :func:`plot_truss_wall`.
    show_loads : bool, default=True
        Draw the nonzero loads of ``definition.node_forces`` as arrows.
    load_length : float or None, default=None
        Positive finite arrow length of the largest load, as in
        :func:`plot_truss_supports_and_loads`.
    load_options : mapping or None, default=None
        Arrow options, as in :func:`plot_truss_supports_and_loads`.
    show_supports : bool, default=False
        Draw the support triangles of :func:`plot_truss_supports_and_loads`.
    support_options : mapping or None, default=None
        Support-marker options, as in :func:`plot_truss_supports_and_loads`.
    show_axes : bool, default=False
        Keep the axis lines, ticks, and labels.
    show_legend : bool, default=False
        Add a legend of the drawn groups.
    legend_options : mapping or None, default=None
        Keyword arguments of ``axes.legend``, merged over ``{"loc": "center left"}``.

    Returns
    -------
    TrussStructureArtists
        The artists of each drawn group.

    Raises
    ------
    TypeError
        If ``definition`` is not a :class:`~designoptpy.truss.TrussApplicationDefinition`, or an
        options mapping holds an unknown key.
    ValueError
        If a design does not supply one finite value per movable coordinate, or displacements
        have the wrong shape, are not finite, or belong to a truss that is not drawn. Also if the
        sample colors do not match the samples, no truss is to be drawn, ``wall_position`` is not
        finite, ``wall_margin_fraction`` is negative or not finite, ``load_length`` is not
        positive and finite, or the axes type does not match the coordinates. These checks run
        before anything is drawn. A later failure, for example of a display value inside an
        options mapping, leaves the axes unchanged.

    Notes
    -----
    The wall, the supports, and the loads sit at the reference geometry: the optimized geometry,
    else the initial geometry, else the first sampled geometry (undeformed). A node is supported
    when any entry of its ``prescribed_displacements`` row is True (Boolean mask) or finite
    (numeric). The wall covers the supported nodes, or all nodes when none is supported.

    The legend holds only drawn groups, in this order, each with the first artist of its group as
    handle: ``"initial truss"``, ``"initial truss, deformed, displacement $\\times$ s"``,
    ``"optimized truss"``, ``"optimized truss, deformed, displacement $\\times$ s"``,
    ``"sampled trusses (n)"``, ``"sampled trusses, deformed, displacement $\\times$ s"``, the wall
    label (``"support wall"``), the support labels (``"pinned support"``, ``"roller support"``),
    and ``"applied load"``. ``s`` is the deformation scale of that truss, and ``n`` is the number
    of samples; one sample reads ``"sampled truss"``. When only one truss is drawn, no second
    truss needs a name: its entries read ``"undeformed"`` and ``"deformed, displacement
    $\\times$ s"``, or ``"truss"`` without displacements. Mathematical text writes the times sign
    and a minus sign, which the Computer Modern text font lacks. On three-dimensional axes, the
    legend is drawn above every other
    artist, because Matplotlib gives the depth-sorted 3-D artists drawing orders above the
    default legend order at each draw.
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
    optimized_style = _deformation_options(_OPTIMIZED_OPTIONS, optimized_options)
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
            if len(sample_layers) == 1:
                trusses.append(("sampled truss", "sampled truss", sample_layers[0], sample_style))
            elif sample_layers:
                label = f"sampled trusses ({len(sample_layers)})"
                trusses.append((label, "sampled trusses", sample_layers[0], sample_style))
            drawn = [entry for entry in trusses if entry[2] is not None]
            if len(drawn) == 1 and len(sample_layers) <= 1:
                # One truss: a name such as "initial" would compare it with nothing.
                _, _, layers, style = drawn[0]
                label = "truss" if layers is None or layers[1] is None else "undeformed"
                trusses = [(label, "", layers, style)]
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
    """Raise TypeError unless ``definition`` is a TrussApplicationDefinition."""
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
        Design rows of shape ``(n_samples, n_movable_coordinates)``, or with ``single`` one design
        of shape ``(n_movable_coordinates,)`` or ``(1, n_movable_coordinates)``.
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
        Candidate ``(n_nodes, n_dimensions)`` displacements, or None.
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
        If displacements are given for a truss that is not drawn, or they are not finite with the
        shape of the base geometry.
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
    """Validate the ``(n_samples, n_nodes, n_dimensions)`` displacements of the sampled trusses.

    Raises ValueError, naming ``name``, if the shape differs from ``shape`` or a value is not
    finite.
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
    """Validate one Matplotlib color per sampled truss; None stays None (default colors).

    Raises ValueError, naming ``name``, if the length differs from ``count`` or an entry is not a
    Matplotlib color.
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
        New mapping, merged by the rule of :class:`TrussDeformationOptions`.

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
    connectivity : ndarray of int64 of shape (n_elements, 2)
        Validated element node pairs.
    geometries : ndarray of shape (n_samples, n_nodes, n_dimensions)
        Filled node coordinates of each sample.
    displacements : ndarray of shape (n_samples, n_nodes, n_dimensions) or None
        Displacements of each sample, or None.
    colors : list of colors or None
        One color per sample, or None for the default colors of :func:`plot_truss_samples`.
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
    The sample color replaces the ``colors`` key of the shared ``truss_options``, after alias
    resolution also ``color``. Aliases are resolved in mapping order, so only the removal of both
    keys guarantees that the sample color applies.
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
        ``(label, name, layers, options)`` of the initial, the optimized, and the first sampled
        truss, in legend order. ``label`` names the undeformed layer, ``name`` starts the text of
        the deformed layer (empty for a single truss), ``layers`` is None for a truss that was
        not drawn, and ``options`` holds its deformation scale.
    wall : Line2D or Poly3DCollection or None
        Drawn wall.
    supports : list of PathCollection
        Drawn support markers.
    loads : list of Artist
        Drawn load arrows.

    Returns
    -------
    handles : list of Artist
        First artist of each drawn group; a :func:`load_legend_key` arrow for the loads.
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
            prefix = f"{name}, " if name else ""
            labels.append(f"{prefix}deformed, displacement $\\times$ {scale}")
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
        key = load_legend_key(to_rgba(cast(ColorType, edge)))
        if not isinstance(first, FancyArrowPatch):
            key.set_arrowstyle("->")
        handles.append(key)
        labels.append("applied load")
    return handles, labels


def _scale_text(value: float) -> str:
    """Write a finite number, such as a deformation scale, as figure text.

    Parameters
    ----------
    value : float
        Finite number.

    Returns
    -------
    str
        ``"0"`` for zero. For a decimal exponent ``k = floor(log10(|value|))`` from -3 to 4,
        fixed point with ``max(2 - k, 0)`` decimals and no trailing zeros or point: 25 gives
        ``"25"``, 12.5 gives ``"12.5"``, 0.004 gives ``"0.004"``, 12345 gives ``"12345"``.
        Otherwise a mantissa with two decimals, stripped the same way, and a power of ten:
        250000 gives ``"$2.5 \\times 10^{5}$"``. A negative value is mathematical text, such as
        ``"$-2.5$"``.

    Notes
    -----
    The exponent comes from the unrounded value, so 99999.6 gives ``"100000"``. The mantissa is
    scaled by the power of ten in two steps, so no intermediate power leaves the floating-point
    range. Mathematical text draws the minus sign and the times sign, which the Computer Modern
    text font (``cmr10``) lacks.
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


def _bars_fit_numbers(axes: Axes, count: int, width: float) -> bool:
    """Return whether ranking bars are wide enough for one horizontal number each.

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
        True when the drawn bar width is at least :data:`LABEL_FIT_FACTOR` times the size of
        the element numbers (``text_size("text")``), about the width of a two-digit number.
        False for axes without a figure.

    Notes
    -----
    The estimate uses the axes position before the final layout. Constrained layout can only
    make the axes narrower, so the factor keeps a margin for that change.
    """
    figure = axes.get_figure(root=True)
    if figure is None:
        return False
    axes_width = axes.get_position().width * figure.get_figwidth() * 72.0
    bar_width = axes_width * width / (count + 1.0)
    text_height = text_size("text")
    return bar_width >= LABEL_FIT_FACTOR * text_height


def _response_color_scale(
    response: FloatArray, *, signed: bool, include_zero: bool
) -> tuple[Colormap, Normalize]:
    """Return the default colormap and color limits of element responses.

    The module docstring describes the two scales.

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
        The diverging or the (possibly reversed) sequential colormap.
    norm : matplotlib.colors.Normalize
        Linear color limits.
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
    """Return the geometry of the load arrows: which nodes, and where each arrow starts and ends.

    Parameters
    ----------
    positions : ndarray of shape (n_nodes, dimension)
        Finite node coordinates, with ``dimension`` two or three.
    forces : ndarray of shape (n_nodes, dimension)
        Finite applied nodal loads.
    indices : ndarray of int64 of shape (n_elements, 2) or None
        Validated element node pairs. None means that no bars are known, so every arrow pushes.
    load_length : float or None
        Length of the arrow of the largest load, as in :func:`plot_truss_supports_and_loads`.
    three_dimensional : bool
        Whether the arrows are drawn on three-dimensional axes; it selects the default length.

    Returns
    -------
    loaded : ndarray of int64 of shape (n_loaded,)
        Indices of the nodes with a nonzero load, in increasing order.
    starts, ends : ndarray of shape (n_loaded, dimension)
        Tail and head of each arrow. A pushing arrow ends at its node; a pulling arrow starts at
        its node. ``ends - starts`` is parallel to the load.
    pulls : ndarray of bool of shape (n_loaded,)
        True where the arrow pulls on its node (see :func:`_arrows_along_bars`).

    Raises
    ------
    ValueError
        If ``load_length`` is given and not positive and finite, also without loads, or if the
        default length is zero (all nodes at one point) while a load exists.

    Notes
    -----
    The geometry is the one before the drawing adjustments: the caller applies the
    three-dimensional tip gap and the two-dimensional shrink at the node marker.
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
        Validated element node pairs. None means that no bars are known.
    loaded : ndarray of int64 of shape (n_loaded,)
        Indices of the loaded nodes.
    vectors : ndarray of shape (n_loaded, dimension)
        Arrow vectors, parallel to the loads, of positive length.

    Returns
    -------
    ndarray of bool of shape (n_loaded,)
        True where a pushing arrow, from ``node - vector`` to the node, would run within
        :data:`LOAD_BAR_ANGLE` of a bar that leaves the node. False everywhere without bars.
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
    supported : ndarray of bool of shape (n_nodes,) or None
        Nodes that the wall must cover. None, or a mask without True, covers all nodes.
    margin_fraction : float or None
        Finite nonnegative margin fraction, or None for the default of the dimension.

    Returns
    -------
    tuple of tuple of float
        ``((lower, upper),)`` along y in 2-D; ``((y_lower, y_upper), (z_lower, z_upper))`` in
        3-D, by the rule of :func:`plot_truss_wall`.

    Raises
    ------
    ValueError
        If an extent is not finite.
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
    """
    had_data = axes.has_data()
    _draw_layer(axes, segments, collection, markers)
    _autoscale(axes, positions, had_data=had_data)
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

    On a failure, the manager removes every artist and every figure axes that the block added,
    restores the data limits (including the smallest positive values that logarithmic scales use)
    and the view limits, and raises the error again. The module docstring states the one limit.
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
        Response-colored collection; the colorbar is attached to it (``collection.colorbar``).
    options : mapping or None
        Keyword arguments of :meth:`matplotlib.figure.Figure.colorbar`.
    flat : bool, default=False
        Whether a two-dimensional truss is flat (see :data:`FLAT_TRUSS_RATIO`).

    Notes
    -----
    The default two-dimensional colorbar is an inset axes (a child axes of ``axes``) that
    :class:`_ColorbarBoxLocator` places next to the final axes box at each draw: at its right
    side, or above it for a flat truss. Constrained layout reserves room for it.
    """
    caller = dict(options or {})
    figure = axes.figure
    if isinstance(axes, Axes3D):
        defaults: dict[str, object] = {"ax": axes, "shrink": 0.7, "pad": 0.1}
        colorbar = figure.colorbar(collection, **cast(dict[str, Any], {**defaults, **caller}))
    elif _COLORBAR_PLACEMENT_OPTIONS & caller.keys():
        colorbar = figure.colorbar(collection, **cast(dict[str, Any], {"ax": axes, **caller}))
    else:
        cax = axes.inset_axes((1.03, 0.0, 0.035, 1.0))
        # The typing stub names the private axes base class; the locator receives these axes.
        cax.set_axes_locator(cast(Any, _ColorbarBoxLocator(axes, above=flat)))
        placement = {"location": "top"} if flat else {}
        colorbar = figure.colorbar(
            collection, cax=cax, **cast(dict[str, Any], {**placement, **caller})
        )
    if not {"ticks", "format"} & caller.keys():
        _label_colorbar_ends(colorbar)


def _label_colorbar_ends(colorbar: Colorbar) -> None:
    """Label both ends of a colorbar scale and keep the round ticks between them.

    The default locator labels round values only, so the darkest colors beyond the last round
    tick have no value. The ticks are chosen at each draw (:class:`_EndLocator`), because the
    number of round ticks depends on the final colorbar length. The labels follow
    :class:`_EndTickFormatter`.
    """
    colorbar.locator = _EndLocator(colorbar.locator)
    colorbar.formatter = _EndTickFormatter()


class _EndTickFormatter(Formatter):
    """Label the round ticks of a colorbar with one exact decimal count, and pad the end labels.

    The ticks of :class:`_EndLocator` are the two ends, first and last, and the round ticks
    between them. The round ticks take the fewest decimals that write each of them exactly, and
    a whole number has none: ``0, 0.25, 0.50``, never ``0.5`` beside ``0.25``. An end label is a
    data value, not a round tick: it has the form of :func:`_scale_text`, padded with zeros to
    the decimals of the round ticks (``1.80``, not ``1.8``), so an end value does not look
    rounded. A whole end value has no decimals.

    When the largest round tick is below 0.001 or at least 100000, all labels are mantissas of
    one common power of ten, which shows once at the end of the colorbar as its offset text:
    ``1.50, 1.55, ..., 1.80`` with the factor 10^-5. A class instance, unlike a ``lambda``, can
    be pickled into an editable figure file.
    """

    def __init__(self) -> None:
        self._exponent = 0

    def __call__(self, x: float, pos: int | None = None) -> str:
        """Return the :func:`_scale_text` label of one value; ``pos`` is not used."""
        return _scale_text(float(x))

    def get_offset(self) -> str:
        """Return the common factor of the last :meth:`format_ticks` call, or ``""`` for none."""
        return f"$\\times 10^{{{self._exponent}}}$" if self._exponent else ""

    def format_ticks(self, values: Sequence[float]) -> list[str]:
        """Return the labels of all ticks of the colorbar, ends first and last."""
        ticks = [float(value) for value in values]
        inner = ticks[1:-1]
        largest = max((abs(tick) for tick in inner), default=0.0)
        self._exponent = 0
        if len(ticks) < 3 or largest == 0.0:
            return [_scale_text(tick) for tick in ticks]
        if not 1e-3 <= largest < 1e5:
            # Scale in two steps, as in _scale_text, so no power leaves the floating-point range.
            self._exponent = floor(log10(largest))
            half = trunc(-self._exponent / 2)
            ticks = [tick * 10.0**half * 10.0 ** (-self._exponent - half) for tick in ticks]
            inner = ticks[1:-1]
            largest = max(abs(tick) for tick in inner)
        # Round ticks are short decimals; the tolerance covers only floating-point error.
        decimals = 0
        while decimals < 12 and any(
            abs(round(tick, decimals) - tick) > 1e-9 * largest for tick in inner
        ):
            decimals += 1

        def fixed(value: float) -> str:
            """Return ``value`` with the round-tick decimals, or none for a whole number."""
            text = f"{value:.{decimals}f}"
            if not text.partition(".")[2].strip("0"):
                text = text.partition(".")[0]
            text = text.lstrip("-") if float(text) == 0.0 else text
            # Math text has the minus sign that the Computer Modern text font lacks.
            return f"${text}$" if text.startswith("-") else text

        def end(value: float) -> str:
            """Return the end label, padded to the round-tick decimals in fixed-point form."""
            text = _scale_text(value)
            shown = text.strip("$").partition(".")[2]
            if "times" in text or len(shown) >= decimals or value == round(value):
                return text
            return fixed(value)

        return [end(ticks[0]), *(fixed(tick) for tick in inner), end(ticks[-1])]


class _EndLocator(Locator):
    """Place ticks at both ends of a colorbar and at the round ticks of a base locator.

    A round tick within :data:`COLORBAR_END_GAP` of the colorbar length from an end is left out,
    except zero, so no label crowds an end label.
    """

    def __init__(self, base: Locator) -> None:
        # The base locator keeps the colorbar axis that it was attached to, so its number of
        # round ticks follows the drawn colorbar length.
        self._base = base

    def __call__(self) -> Sequence[float]:
        """Return the ticks of the current view interval of the colorbar axis."""
        if self.axis is None:
            return []
        low, high = sorted(float(value) for value in self.axis.get_view_interval())
        return self.tick_values(low, high)

    def tick_values(self, vmin: float, vmax: float) -> Sequence[float]:
        """Return both ends and the round ticks of the base locator between them."""
        if not (isfinite(vmin) and isfinite(vmax) and vmin < vmax):
            return list(self._base.tick_values(vmin, vmax))
        gap = COLORBAR_END_GAP * (vmax - vmin)
        ticks = [vmin, vmax]
        for tick in np.asarray(self._base.tick_values(vmin, vmax), dtype=float):
            if vmin < tick < vmax and (tick == 0.0 or min(tick - vmin, vmax - tick) >= gap):
                ticks.append(float(tick))
        return sorted(ticks)


def _add_sign_key(
    collection: TrussLineCollection, compression_style: Literal["hollow", "dashed", "solid"]
) -> None:
    """Add the key of the sign line styles next to the colorbar of ``collection``.

    The key has two line samples in the end colors of the colormap: "tension" (solid) and
    "compression" (``compression_style``). It sits at the right end of a horizontal colorbar and
    below a vertical one, so it does not cover the truss.
    """
    colorbar = collection.colorbar
    if colorbar is None:
        return
    cmap = collection.get_cmap()
    handles = [
        member_line_key(cmap(1.0)),
        member_line_key(cmap(0.0), style=compression_style),
    ]
    placement: dict[str, object] = (
        {"loc": "center left", "bbox_to_anchor": (1.03, 0.5)}
        if colorbar.orientation == "horizontal"
        else {"loc": "upper left", "bbox_to_anchor": (0.0, -0.02)}
    )
    colorbar.ax.legend(
        handles,
        ["tension", "compression"],
        fontsize=text_size("legend"),
        frameon=False,
        handlelength=2.4,
        borderaxespad=0.0,
        **cast(dict[str, Any], placement),
    )


class _ColorbarBoxLocator:
    """Place a colorbar to the right of, or above, the final box of its parent axes.

    The colorbar has a fixed width (:data:`COLORBAR_WIDTH`) and gap (:data:`COLORBAR_GAP`) in
    inches. A vertical colorbar at the right side is as long as the height of the axes box, but at
    least :data:`COLORBAR_MINIMUM_LENGTH`. A horizontal colorbar above the box is 0.6 times the
    width of the box, but at least :data:`COLORBAR_MINIMUM_LENGTH`. The colorbar is centered on
    the box, so the drawing and its scale move together when the box moves inside its cell.

    Parameters
    ----------
    parent : matplotlib.axes.Axes
        Two-dimensional axes that hold the response collection.
    above : bool, default=False
        Place a horizontal colorbar above the box instead of a vertical one at its right side.

    Notes
    -----
    Matplotlib calls an axes locator at every layout pass and draw, after the parent axes has
    applied its aspect ratio. An equal aspect ratio can make the box of a flat truss shorter than
    one inch. A colorbar of that height crowds its tick labels and is shorter than its own label.
    The minimum length keeps the scale readable, and the fixed widths keep the colorbars of
    several figures alike.
    """

    def __init__(self, parent: Axes, *, above: bool = False) -> None:
        """Store the parent axes and the side."""
        self.parent = parent
        self.above = above

    def __call__(self, colorbar_axes: Axes, renderer: RendererBase) -> Bbox:
        """Return the colorbar box in (sub)figure coordinates, from 0 to 1.

        Matplotlib calls the locator with the colorbar axes and the renderer. The box depends only
        on the parent axes.

        Returns
        -------
        matplotlib.transforms.Bbox
            Position of the colorbar axes.
        """
        figure = self.parent.get_figure(root=False)
        assert figure is not None
        box = self.parent.get_position(original=False).transformed(figure.transSubfigure)
        dpi = figure.dpi
        if self.above:
            self._center_block(colorbar_axes, renderer, box)
            length = max(0.6 * box.width, COLORBAR_MINIMUM_LENGTH * dpi)
            display = Bbox.from_bounds(
                box.x0 + 0.5 * (box.width - length),
                box.y1 + COLORBAR_GAP * dpi,
                length,
                COLORBAR_WIDTH * dpi,
            )
            return display.transformed(figure.transSubfigure.inverted())
        length = max(box.height, COLORBAR_MINIMUM_LENGTH * dpi)
        display = Bbox.from_bounds(
            box.x1 + COLORBAR_GAP * dpi,
            box.y0 + 0.5 * (box.height - length),
            COLORBAR_WIDTH * dpi,
            length,
        )
        return display.transformed(figure.transSubfigure.inverted())

    def _center_block(self, colorbar_axes: Axes, renderer: RendererBase, box: Bbox) -> None:
        """Anchor a flat parent box so that it and the colorbar above it are centered together.

        An equal-aspect flat box is much lower than its layout cell, and Matplotlib centers the
        box alone. The colorbar above it then leaves a wide empty band below the drawing. The
        vertical anchor of the parent moves the box down by half the difference between the
        colorbar band above the box and the x-axis band below it. The box size does not depend
        on the anchor, so the next layout pass or draw places the block centered.
        """
        figure = self.parent.get_figure(root=False)
        assert figure is not None
        cell = self.parent.get_position(original=True).transformed(figure.transSubfigure)
        free = cell.height - box.height
        if free <= 0.0:
            return
        # The colorbar axes still have their previous box here, so only the height of its tick
        # labels and label (the tight box less the axes box) is taken from it.
        bar = colorbar_axes.get_tightbbox(renderer, call_axes_locator=False)
        labels = 0.0 if bar is None else bar.height - colorbar_axes.get_window_extent().height
        axis = self.parent.xaxis.get_tightbbox(renderer)
        above = (COLORBAR_GAP + COLORBAR_WIDTH) * figure.dpi + max(labels, 0.0)
        below = 0.0 if axis is None else max(box.y0 - axis.y0, 0.0)
        bottom = 0.5 * free + 0.5 * (below - above)
        anchor = self.parent.get_anchor()
        horizontal = Bbox.coefs[anchor][0] if isinstance(anchor, str) else anchor[0]
        self.parent.set_anchor((horizontal, min(max(bottom / free, 0.0), 1.0)))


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
        magnitude, rounded to three significant digits, sets one shared rounding position for all
        values: decimals, or tens and hundreds for magnitudes from 1000. When that rounded
        magnitude has a decimal exponent outside -3 to 4, every value is written as a multiple of
        its power of ten, such as ``"$-3.10 \\times 10^{5}$"``. A value that rounds to zero has no
        sign, such as ``"$0.00$"``. All-zero values give ``"$0$"``.

    Notes
    -----
    One shared number of decimals makes the labels of one plot comparable: a column of
    ``-1.50``, ``-0.56``, and ``+0.75`` reads as one precision. Mathematical text draws the minus
    sign from the math font, which Computer Modern text (``cmr10``) lacks, and it avoids Python's
    ``e`` notation in figures.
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
    """Return the default endpoint-marker options for a truss with ``number_elements`` elements.

    Circles of :data:`DEFAULT_MARKER_SIZE` points for at most :data:`DENSE_ELEMENT_COUNT`
    elements; otherwise ``{"marker": None}``, which draws no markers.
    """
    if number_elements > DENSE_ELEMENT_COUNT:
        return {"marker": None}
    return {"marker": "o", "markersize": DEFAULT_MARKER_SIZE}


def _geometry(node_positions: ArrayLike, connectivity: ArrayLike) -> tuple[FloatArray, IntArray]:
    """Validate 2-D or 3-D node coordinates and nonempty zero-based connectivity.

    Parameters
    ----------
    node_positions : array_like of shape (n_nodes, 2 or 3)
        Finite node coordinates.
    connectivity : array_like of shape (n_elements, 2)
        Zero-based node index pairs. An element can join a node to itself.

    Returns
    -------
    positions : ndarray of shape (n_nodes, 2 or 3)
        Validated ``float64`` coordinates.
    indices : ndarray of int64 of shape (n_elements, 2)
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
    """Raise ValueError unless ``axes`` is ``Axes3D`` exactly when ``dimension`` is three."""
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
    """Map nonnegative areas to line widths by the rule of the module docstring.

    Parameters
    ----------
    cross_section_areas : float or array_like
        Finite nonnegative scalar, or one value per element.
    number_elements : int
        Number of elements.
    minimum_linewidth : float or None
        Finite nonnegative width of the smallest area. None or NaN maps zero area to zero width.
    maximum_linewidth : float
        Finite nonnegative width of the largest area.

    Returns
    -------
    ndarray of shape (number_elements,)
        Line widths in points.

    Raises
    ------
    ValueError
        If an area or ``maximum_linewidth`` is not finite or is negative, a supplied
        ``minimum_linewidth`` is infinite or negative, or the area count is neither one nor
        ``number_elements``.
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


def _line_color(color: ColorType) -> ColorType:
    """Return a light geometry line color with darker channels; keep any other color.

    A color whose relative luminance (of the gamma-encoded channels) exceeds
    :data:`LIGHT_LINE_LUMINANCE` gets its red, green, and blue channels multiplied by
    :data:`LIGHT_LINE_FACTOR` and rounded to 8 bits, as DesignOptRs rounds them. The alpha value
    stays.
    """
    red, green, blue, alpha = to_rgba(color)
    if 0.2126 * red + 0.7152 * green + 0.0722 * blue <= LIGHT_LINE_LUMINANCE:
        return color
    darker = [round(channel * 255.0 * LIGHT_LINE_FACTOR) / 255.0 for channel in (red, green, blue)]
    return (darker[0], darker[1], darker[2], alpha)


def _merge_options(*option_groups: ArtistOptions | None) -> dict[str, object]:
    """Merge option mappings in increasing precedence, with aliases replaced by canonical names.

    Later mappings override earlier ones, and None entries are skipped. The function returns a
    new dictionary keyed by canonical names, such as ``linewidths`` for ``lw``, and leaves the
    inputs unchanged.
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
    scalar_values : ndarray of shape (n_elements,) or None, default=None
        Finite response of each element. When given, the element colors follow the colormap and
        norm of the collection.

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
        If ``markersize`` is not finite or is negative, or ``markevery`` is invalid. Matplotlib
        also validates the collection options at construction.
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
    element_alpha = scatter_options.get("alpha")
    if element_alpha is not None and np.ndim(element_alpha) > 0:
        # Per-element alphas: each endpoint takes the alpha of its element.
        alphas = np.repeat(np.asarray(element_alpha, dtype=np.float64), 2)
        scatter_options["alpha"] = alphas[endpoint_indices]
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


def _make_hollow(
    collection: TrussLineCollection,
    segments: FloatArray,
    response: FloatArray,
    compressed: BoolArray,
    *,
    colors: object = None,
) -> None:
    """Draw the compressed elements of a response collection as hollow lines.

    Each compressed element becomes two consecutive segments: an outline in its response color,
    :data:`HOLLOW_WIDTH_FACTOR` times its width, then a white core, :data:`HOLLOW_CORE_FACTOR`
    times its width. The core entries of the array are masked, and the colormap draws masked
    entries white. The segments of one element are consecutive, so an element drawn later covers
    the outline and the core of an earlier one together. Per-element widths, alphas, and explicit
    ``colors`` cycle over the elements, as Matplotlib cycles them, and then follow each segment
    to its element. With explicit ``colors``, or with a translucent colormap color, each core is
    white with the alpha of its element color.
    """
    count = len(segments)

    def per_element(values: FloatArray) -> FloatArray:
        return values[np.arange(count) % len(values)]

    element = np.repeat(np.arange(count), np.where(compressed, 2, 1))
    core = np.zeros(len(element), dtype=bool)
    core[1:] = element[1:] == element[:-1]
    outline = compressed[element] & ~core
    factor = np.where(core, HOLLOW_CORE_FACTOR, np.where(outline, HOLLOW_WIDTH_FACTOR, 1.0))
    widths = per_element(np.atleast_1d(np.asarray(collection.get_linewidth(), dtype=np.float64)))
    alpha = collection.get_alpha()
    if colors is None and alpha is None:
        # The colormap draws every core in one "bad" color. A core must keep the alpha of a
        # translucent colormap color, so such element colors become explicit.
        mapped = collection.to_rgba(response)
        if np.any(mapped[compressed, 3] < 1.0):
            colors = mapped
    collection.set_segments(list(segments[element]))
    collection.set_linewidth((widths[element] * factor).tolist())
    collection.set_array(np.ma.masked_array(response[element], mask=core))
    collection.set_cmap(collection.get_cmap().with_extremes(bad="white"))
    if alpha is not None and np.ndim(alpha) > 0:
        if colors is not None:
            # Matplotlib applies a new alpha array to the current colors at once, and the element
            # colors do not fit the segment alphas. "none" fits any alpha array; the segment
            # colors are set below.
            collection.set_color("none")
        alphas = per_element(np.asarray(alpha, dtype=np.float64))
        collection.set_alpha(alphas[element].tolist())
    if colors is not None:
        rgba = to_rgba_array(cast(Any, colors))
        # No colors draw nothing, as in Matplotlib, so there is nothing to expand.
        if len(rgba):
            rgba = per_element(rgba)[element]
            rgba[core, :3] = 1.0
        collection.set_color([(r, g, b, a) for r, g, b, a in rgba.tolist()])


def _marker_indices(number_endpoints: int, markevery: object) -> IntArray:
    """Resolve a Matplotlib-style ``markevery`` value to endpoint indices.

    Parameters
    ----------
    number_endpoints : int
        Number of element endpoints, ``2 * n_elements``, ordered element by element, start node
        first.
    markevery : None, int, or array_like
        None selects every endpoint. A positive integer is a stride. A Boolean array is a mask
        with one value per endpoint. Other arrays hold whole-number endpoint indices.

    Returns
    -------
    ndarray of int64
        Selected endpoint indices in ``[0, number_endpoints)``.

    Raises
    ------
    ValueError
        If the stride is not positive, the mask has the wrong size, or an index is not a whole
        number inside the endpoint range.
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

    ``markers`` is the plan of :func:`_build_layer`; None draws no markers.
    """
    if isinstance(collection, Line3DCollection):
        cast(Axes3D, axes).add_collection3d(collection)
    else:
        axes.add_collection(collection)
    if markers is not None:
        endpoint_indices, scatter_options = markers
        endpoints = segments.reshape(-1, segments.shape[2])[endpoint_indices]
        cast(Any, axes).scatter(*endpoints.T, **scatter_options)


def _number_nodes(axes: Axes, positions: FloatArray, indices: IntArray) -> None:
    """Keep each number on its joint when the view rotates or the axes change size."""
    for node in np.unique(indices):
        cast(Any, axes).text(
            *positions[node],
            str(node),
            ha="center",
            va="center",
            color="white",
            fontsize=text_size("text"),
            bbox={"boxstyle": "circle,pad=0.1", "facecolor": NEUTRAL_COLOR, "edgecolor": "none"},
            zorder=4,
        )


def _add_midpoint_labels(
    axes: Axes,
    segments: FloatArray,
    labels: list[str],
    options: ArtistOptions | None,
    *,
    along_bars: bool = False,
) -> None:
    """Write one label per element at its segment midpoint.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two- or three-dimensional destination of the labels.
    segments : ndarray of shape (n_elements, 2, dimension)
        Start and end coordinates of each element.
    labels : list of str
        One text per element, such as bar numbers or response values.
    options : mapping or None
        Keyword arguments of ``axes.text`` that override the defaults: centered, ``"small"``
        neutral grey text with a white outline (halo) of 2.5 points, drawn above the lines.
    along_bars : bool, default=False
        On two-dimensional axes, turn each label to the direction of its bar, kept upright
        (between -90 and 90 degrees). A ``rotation`` option replaces this choice.

    Notes
    -----
    The angle is given in data coordinates with ``transform_rotates_text=True``, so Matplotlib
    converts it to the drawn angle for any aspect ratio.
    """
    defaults: dict[str, object] = {
        "horizontalalignment": "center",
        "verticalalignment": "center",
        "fontsize": text_size("text"),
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


def _autoscale(
    axes: Axes, positions: FloatArray, *, had_data: bool, supports: bool = False
) -> None:
    """Extend the axes limits to include every position, with the 2-D frame margin.

    ``had_data`` tells whether ``axes`` held data before the caller drew its artists. On 3-D
    axes, the limits then grow to include the positions; otherwise they are replaced, because
    the initial data limits of an empty ``Axes3D`` are the unit cube. Two-dimensional data
    limits always grow. The module docstring explains the frame margin.
    """
    if positions.shape[1] == 2:
        lower, upper = np.min(positions, axis=0), np.max(positions, axis=0)
        # A support extends a full symbol height beyond its node.
        margin = (0.12 if supports else FRAME_MARGIN_FRACTION) * float(np.max(upper - lower))
        axes.update_datalim(np.vstack([positions, lower - margin, upper + margin]))
        # The frame margin replaces the relative margins, which would add a second, unequal one.
        axes.margins(0.0)
        axes.autoscale_view()
    else:
        cast(Axes3D, axes).auto_scale_xyz(*positions.T, had_data=had_data)
