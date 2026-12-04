# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Shared look of the DesignOptPy figures: font, sizes, and colors with fixed meanings.

Every plotting function that creates its own figure draws it inside
``matplotlib.pyplot.rc_context(figure_style())``. A function that draws into axes supplied
by the caller keeps the caller's font and sizes, and uses only the colors of this module.

The colors come from Paul Tol's "bright" palette, which stays distinguishable for the
common forms of color-vision deficiency. Two of them keep one meaning in every figure:
green (:data:`GOOD_COLOR`) marks good, accepted, or feasible designs, and red
(:data:`BAD_COLOR`) marks bad, rejected, or infeasible ones. Series that only need to be
told apart, such as design variables, components, stages, or methods, take
:data:`ITEM_COLORS` (blue, cyan, yellow, and purple), so they never read as good or bad.
Grey (:data:`NEUTRAL_COLOR` and :data:`PHASE_COLOR`) is for references, shading, and
annotations. Each item color has a line style (:data:`ITEM_LINESTYLES`), the second cue that
keeps series apart when color is lost, for example in grayscale print.

Color scales follow the same roles. A signed quantity, such as an axial force, takes the
diverging :data:`SIGNED_COLORMAP`: blue below zero, the grey :data:`SIGNED_ZERO_COLOR` at
zero, and purple above. A quantity of one sign takes the sequential
:data:`MAGNITUDE_COLORMAP` (light to dark blue). Neither scale contains green or red.

Text that lies on data stays readable with one of two treatments: a thin white outline (a
halo, :func:`matplotlib.patheffects.withStroke`) for a label on thin lines, and a white box
for a label on thick bars or fills.

A figure has one of two print widths (:data:`COLUMN_LAYOUTS`). The full width (6.4 inches,
12-point text) suits a screen, a report page, or a figure that a paper scales down. The
single-column width (3.4 inches, 9-point text) is drawn at the size of one column of a
two-column paper, so its text keeps its size in print. Functions that create figures take a
``column`` option with these two values and read the sizes from :func:`column_layout`.

A figure also has one of three shapes (:func:`figure_size`). A landscape figure is the golden
ratio (:data:`GOLDEN_RATIO`, about 1.618) times wider than high; it suits a history over the
iterations, a bar chart, or a fit. A portrait figure is the golden ratio times higher than
wide; it suits tall content in one column. A square figure suits a three-dimensional (3-D)
view and a two-dimensional view whose two axes have the same scale. Figures whose size follows
their panel count or a physical aspect, such as a projection matrix or a truss drawing to
scale, keep their own sizes.

The save functions of :mod:`designoptpy.core.plotting.figures` write raster images (PNG,
JPEG, or TIFF) with :data:`RASTER_DPI` pixels per inch of figure size, so a full-width figure
is 1280 pixels wide. Vector files (PDF, SVG, and EPS) have no resolution. Animation frames and
GIF rotations keep their own resolution settings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal

from matplotlib.colors import LinearSegmentedColormap, to_rgba

from designoptpy.core.choices import parse_choice

if TYPE_CHECKING:
    from collections.abc import Mapping

    from matplotlib.typing import LineStyleType, RcKeyType

type FigureColumn = Literal["full", "single"]
"""Print width of a figure: ``"full"`` (6.4 inches) or ``"single"`` (one paper column)."""

type FigureShape = Literal["landscape", "square", "portrait"]
"""Shape of a figure: golden landscape, square, or golden portrait (see :func:`figure_size`)."""

GOLDEN_RATIO: Final[float] = (1.0 + math.sqrt(5.0)) / 2.0
"""The golden ratio, (1 + sqrt(5)) / 2 = 1.6180339887..., the side ratio of the golden shapes."""

RASTER_DPI: Final[int] = 200
"""Resolution of the saved raster images in dots (pixels) per inch (DPI) of figure size.

At 200 DPI a full-width figure (6.4 inches) is 1280 pixels wide and a single-column figure
(3.4 inches) 680 pixels wide. Text, lines, and markers have sizes in points (1/72 inch), so the
resolution changes only the sharpness of a saved image, not its layout. Tradeoff: in one
measurement, a 200-DPI PNG file had about 2.3 times the bytes of a 100-DPI file and took about
80 ms more to write.
"""

PORTRAIT_HEIGHT_LIMIT: Final[float] = 8.5
"""Largest height in inches of a portrait figure, so that a figure and its caption fit a page."""

SQUARE_SIDE_LIMIT: Final[float] = 4.8
"""Largest side in inches of a square figure: three quarters of the full width.

A three-dimensional view in a 4.8-inch square has about the drawn size it has in a 6.4 by 4.8
inch frame, and the square fits a page column and a screen without scrolling.
"""


@dataclass(frozen=True)
class ColumnLayout:
    """Print width of a figure and the scale of its text, lines, and markers.

    Attributes
    ----------
    width : float
        Figure width in inches.
    height : float
        Default figure height in inches: the width divided by the golden ratio, so the
        default figure is a golden landscape.
    text_scale : float
        Factor on the text sizes of the full-width figure.
    line_scale : float
        Factor on the line widths of the full-width figure.
    mark_scale : float
        Factor on the marker sizes of the full-width figure.
    """

    width: float
    height: float
    text_scale: float
    line_scale: float
    mark_scale: float


COLUMN_LAYOUTS: Final[Mapping[FigureColumn, ColumnLayout]] = MappingProxyType(
    {
        "full": ColumnLayout(
            width=6.4,
            height=6.4 / GOLDEN_RATIO,
            text_scale=1.0,
            line_scale=1.0,
            mark_scale=1.0,
        ),
        "single": ColumnLayout(
            width=3.4,
            height=3.4 / GOLDEN_RATIO,
            text_scale=0.75,
            line_scale=0.85,
            mark_scale=0.7,
        ),
    }
)
"""Sizes of the two print widths, by :data:`FigureColumn` value.

One column of a two-column paper is about 3.4 inches wide. A 6.4-inch figure scaled to that
width shrinks 12-point text to about 6.4 points, below the size of the paper text. The
single-column layout is drawn at 3.4 inches instead: its text is 9 points (0.75 of the full
size), so it prints at 9 points without scaling. Lines keep 0.85 of their width and markers
0.7 of their size, so markers along a line do not touch on the narrower axes. The default
heights (6.4 by 3.955 inches and 3.4 by 2.101 inches) make golden landscapes.
"""


def column_layout(column: str) -> ColumnLayout:
    """Return the sizes of a print width.

    Parameters
    ----------
    column : {"full", "single"}
        Print width: ``"full"`` (6.4 inches, 12-point text) or ``"single"`` (one column of a
        two-column paper, 3.4 inches, 9-point text). The name follows the choice-name rule of
        :mod:`designoptpy.core.choices`.

    Returns
    -------
    ColumnLayout
        The entry of :data:`COLUMN_LAYOUTS`.

    Raises
    ------
    TypeError
        If ``column`` is not a string.
    ValueError
        If ``column`` is neither ``"full"`` nor ``"single"``.
    """
    return COLUMN_LAYOUTS[parse_choice(column, COLUMN_LAYOUTS, name="column")]


def figure_size(shape: str, column: str = "full") -> tuple[float, float]:
    """Return the width and height in inches of a figure shape at a print width.

    Parameters
    ----------
    shape : {"landscape", "square", "portrait"}
        Figure shape. ``"landscape"``: width / height = :data:`GOLDEN_RATIO` at the column
        width. ``"square"``: equal sides, the column width but at most
        :data:`SQUARE_SIDE_LIMIT`. ``"portrait"``: height / width = :data:`GOLDEN_RATIO`, at
        most the column width wide and at most :data:`PORTRAIT_HEIGHT_LIMIT` high. The name
        follows the choice-name rule of :mod:`designoptpy.core.choices`.
    column : {"full", "single"}, default="full"
        Print width (see :data:`COLUMN_LAYOUTS`).

    Returns
    -------
    tuple of (float, float)
        Positive ``(width, height)`` in inches for ``figsize`` or
        :meth:`matplotlib.figure.Figure.set_size_inches`. Full width: landscape
        6.4 by 3.955, square 4.8 by 4.8, portrait 5.253 by 8.5. Single column: landscape
        3.4 by 2.101, square 3.4 by 3.4, portrait 3.4 by 5.501.

    Raises
    ------
    TypeError
        If ``shape`` or ``column`` is not a string.
    ValueError
        If ``shape`` or ``column`` is not one of the listed values. The message lists them.

    Notes
    -----
    The golden ratio is the side ratio whose rectangle, less a square, leaves a rectangle of
    the same shape; many readers find it a balanced frame. A history over the iterations has
    a long horizontal coordinate, so the wide landscape frame shows its trend best. A
    three-dimensional axes keeps a fixed box aspect, and an axes with equal scales keeps the
    aspect of its data ranges; in a wide frame both leave empty space at the sides. A square
    frame avoids that loss and keeps the drawn size of a rotating 3-D view constant. The size
    limits keep a figure and its caption on one page and on one screen. The save functions
    of :mod:`designoptpy.core.plotting.figures` save the whole canvas by default, so the
    saved image has the shape too: at :data:`RASTER_DPI`, a full-width landscape is 1280 by
    791 pixels and a square 960 by 960 pixels.
    """
    layout = column_layout(column)
    canonical = parse_choice(shape, ("landscape", "square", "portrait"), name="shape")
    if canonical == "landscape":
        return (layout.width, layout.height)
    if canonical == "square":
        side = min(layout.width, SQUARE_SIDE_LIMIT)
        return (side, side)
    width = min(layout.width, PORTRAIT_HEIGHT_LIMIT / GOLDEN_RATIO)
    return (width, width * GOLDEN_RATIO)


TOL_BRIGHT: Final[dict[str, str]] = {
    "blue": "#4477AA",
    "red": "#EE6677",
    "green": "#228833",
    "yellow": "#CCBB44",
    "cyan": "#66CCEE",
    "purple": "#AA3377",
    "grey": "#BBBBBB",
}
"""Paul Tol's "bright" palette by color name."""

GOOD_COLOR: Final[str] = TOL_BRIGHT["green"]
"""Color of good, accepted, or feasible designs, and only of those."""

BAD_COLOR: Final[str] = TOL_BRIGHT["red"]
"""Color of bad, rejected, or infeasible designs, and only of those."""

ITEM_COLORS: Final[tuple[str, ...]] = (
    TOL_BRIGHT["blue"],
    TOL_BRIGHT["cyan"],
    TOL_BRIGHT["yellow"],
    TOL_BRIGHT["purple"],
)
"""Colors that tell series apart without a good or bad meaning, in Paul Tol's order."""

NEUTRAL_COLOR: Final[str] = "#444444"
"""Dark grey for reference lines, annotations, and neutral keys."""

PHASE_COLOR: Final[str] = TOL_BRIGHT["grey"]
"""Light grey for shaded regions such as a consolidation phase."""

ITEM_LINESTYLES: Final[tuple[LineStyleType, ...]] = ("-", "--", "-.", ":")
"""Line style of each item color, in the order of :data:`ITEM_COLORS`.

Solid, dashed, dash-dotted, and dotted. The style is the second cue that tells series apart
when color is lost, for example in grayscale print or for a color-vision deficiency: darkened
cyan and Tol blue, for example, are close in grayscale.
"""

SIGNED_ZERO_COLOR: Final[str] = "#949494"
"""Mid grey at the center of :data:`SIGNED_COLORMAP`, the color of a zero value.

Its contrast ratio with a white background is 3:1, the smallest contrast that the Web Content
Accessibility Guidelines (WCAG 2.1, criterion 1.4.11) ask for graphical objects. Thin marks
with a value near zero therefore stay visible in dense drawings.
"""

# Anchor colors of the signed map: (position, color). Position 0.5 is zero; 0 and 1 are the
# ends of the symmetric scale. Each anchor at relative magnitude t = |position - 0.5| / 0.5 has
# the CIELAB lightness L* = 61 - 35 t and chroma 36 (less where sRGB cannot show it), with the
# hue of Tol blue (negative) or Tol purple (positive).
_SIGNED_ANCHORS: Final[tuple[tuple[float, str], ...]] = (
    (0.0, "#034069"),  # t = 1:    L* 26.0, blue
    (0.125, "#045589"),  # t = 0.75: L* 34.7
    (0.25, "#276BA2"),  # t = 0.5:  L* 43.5
    (0.375, "#4581BA"),  # t = 0.25: L* 52.3
    (0.45, "#548EC9"),  # t = 0.1:  L* 57.5
    (0.5, SIGNED_ZERO_COLOR),  # zero: L* 61.3, grey
    (0.55, "#BF7298"),  # t = 0.1:  L* 57.5, purple
    (0.625, "#B0658B"),  # t = 0.25: L* 52.3
    (0.75, "#984F74"),  # t = 0.5:  L* 43.5
    (0.875, "#80395F"),  # t = 0.75: L* 34.7
    (1.0, "#69244A"),  # t = 1:    L* 26.0
)

# An odd lookup-table size (257 entries) puts one entry exactly at the center, so zero gets
# exactly SIGNED_ZERO_COLOR.
SIGNED_COLORMAP: Final[LinearSegmentedColormap] = LinearSegmentedColormap.from_list(
    "designoptpy_signed", list(_SIGNED_ANCHORS), N=257
)
"""Diverging colormap for signed values: blue below zero, grey at zero, purple above.

Use it with limits symmetric about zero, so zero maps to the center. Lightness shows the
magnitude and hue shows the sign. The CIELAB lightness L* (0 black, 100 white, uniform steps
for the eye) falls linearly from 61 at zero to 26 at both ends, so equal magnitudes of opposite
sign have the same lightness, also in grayscale print. The hue is full (chroma 36) from one
tenth of the range on, so a small value still shows its sign; only a value near zero is grey.
The map interpolates linearly in sRGB between anchors at most 0.25 apart in relative
magnitude, which keeps L* within one unit of the linear target.

The center is the mid grey :data:`SIGNED_ZERO_COLOR`, not white, so marks with a value near
zero stay visible on a white background.
"""

MAGNITUDE_COLORMAP: Final[LinearSegmentedColormap] = LinearSegmentedColormap.from_list(
    "designoptpy_magnitude",
    # The dark end is Tol blue with each channel halved: darker_color(TOL_BRIGHT["blue"], 0.5).
    ["#BBCCEE", TOL_BRIGHT["blue"], "#223C55"],
)
"""Sequential colormap for values of one sign: light blue (low) to dark blue (high).

The light end is Paul Tol's pale blue, so the lowest value stays visible on white. For values
that are all negative, use ``MAGNITUDE_COLORMAP.reversed()``, so the largest magnitude is
still the darkest.
"""


def item_color(index: int) -> str:
    """Return the color of the series with a zero-based index.

    Parameters
    ----------
    index : int
        Zero-based series index; an index beyond the four item colors repeats them.

    Returns
    -------
    str
        A ``#RRGGBB`` color of :data:`ITEM_COLORS`.
    """
    return ITEM_COLORS[index % len(ITEM_COLORS)]


def darker_color(color: str, factor: float = 0.7) -> tuple[float, float, float]:
    """Return a darker shade of a color, for outlines and for text in a series color.

    Parameters
    ----------
    color : str
        Matplotlib color.
    factor : float, default=0.7
        Scale of the red, green, and blue channels, in ``[0, 1]``; smaller is darker.

    Returns
    -------
    tuple of float
        The red, green, and blue channels scaled by ``factor``.
    """
    red, green, blue, _ = to_rgba(color)
    return (factor * red, factor * green, factor * blue)


def is_light_color(color: str) -> bool:
    """Return whether a color is light enough to need an outline on white.

    Parameters
    ----------
    color : str
        Matplotlib color.

    Returns
    -------
    bool
        True when the lightness estimate exceeds 0.6, as for cyan, yellow, and grey of the
        "bright" palette; blue, red, green, and purple are darker.

    Notes
    -----
    The estimate weights the encoded red, green, and blue channels by 0.2126, 0.7152, and
    0.0722, the luminance weights of sRGB. On the encoded channels (without the sRGB
    linearization) it follows the perceived lightness closely enough to sort a palette.
    """
    red, green, blue, _ = to_rgba(color)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue > 0.6


def figure_style(
    *, font_size: float = 12.0, column: FigureColumn = "full"
) -> dict[RcKeyType, object]:
    """Return the Matplotlib settings of a DesignOptPy figure.

    Parameters
    ----------
    font_size : float, default=12.0
        Base text size of the full-width figure in points. Axis labels are 1.125 times larger
        and legends 0.92 times as large. The single-column layout scales all three by 0.75.
    column : {"full", "single"}, default="full"
        Print width (see :data:`COLUMN_LAYOUTS`): ``"full"`` gives a 6.4 by 3.955 inch figure
        (a golden landscape); ``"single"`` a 3.4 by 2.101 inch figure for one column of a
        two-column paper, with 9-point text, lines at 0.85 of their width, and markers at 0.7
        of their size. Pass ``figsize`` with :func:`figure_size` for another shape.

    Returns
    -------
    dict[RcKeyType, object]
        Matplotlib settings (rcParams) for :func:`matplotlib.pyplot.rc_context`, which
        accepts them directly: ``with plt.rc_context(figure_style()): ...``.

    Notes
    -----
    The text uses Computer Modern, the default font of LaTeX documents. Matplotlib ships
    this font (``cmr10``) and renders mathematical text with its own TeX-like engine
    (mathtext), so no LaTeX installation is needed. ``cmr10`` has no minus-sign glyph, so
    tick labels are rendered as mathematical text, which draws the minus sign from the math
    font. ``cmr10`` also lacks the micro sign and the en dash: write ``$-$`` and ``$\\mu$``
    as mathematical text, and a hyphen or "to" in plain text. The font is named directly, not
    through the generic ``serif`` family, because a figure resolves a generic family again
    each time it draws, also outside this context.

    The line colors cycle through :data:`ITEM_COLORS`, so a series without an explicit color
    is never green or red. The full-width text sizes keep labels readable when a 6.4-inch
    wide figure is scaled down to a report page; for one column of a paper, the
    single-column layout draws the figure at its print size instead. The constrained layout
    reserves room for legends and colorbars.

    Raises
    ------
    ValueError
        If ``column`` is neither ``"full"`` nor ``"single"``.
    """
    layout = column_layout(column)
    text_size = font_size * layout.text_scale
    settings: dict[RcKeyType, object] = {
        "font.family": "cmr10",
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "axes.prop_cycle": f"cycler(color={list(ITEM_COLORS)!r})",
        "font.size": text_size,
        "axes.labelsize": 1.125 * text_size,
        "axes.titlesize": 1.125 * text_size,
        "legend.fontsize": 0.92 * text_size,
        "legend.frameon": False,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 1.8 * layout.line_scale,
        "lines.markersize": 4.5 * layout.mark_scale,
        "figure.figsize": (layout.width, layout.height),
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": 0.12,
        "figure.constrained_layout.h_pad": 0.1,
    }
    return settings
