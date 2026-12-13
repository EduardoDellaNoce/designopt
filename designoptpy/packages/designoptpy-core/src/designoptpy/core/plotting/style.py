# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Shared look of the DesignOptPy figures: font, sizes, and colors with fixed meanings.

Every plotting function that creates its own figure draws it inside
``matplotlib.pyplot.rc_context(figure_style())``. A function that draws into axes supplied
by the caller keeps the caller's font and sizes, and uses only the colors of this module.

The colors start from Paul Tol's "bright" palette, which stays distinguishable for the
common forms of color-vision deficiency (CVD). Two of them keep one meaning in every figure:
green (:data:`GOOD_COLOR`) marks good, accepted, or feasible designs, and red
(:data:`BAD_COLOR`) marks bad, rejected, or infeasible ones. Series that only need to be
told apart, such as design variables, components, stages, or methods, take
:data:`ITEM_COLORS`, so they never read as good or bad.
Grey (:data:`NEUTRAL_COLOR` and :data:`PHASE_COLOR`) is for references, shading, and
annotations. Each item color has a line style (:data:`ITEM_LINESTYLES`), the second cue that
keeps series apart when color is lost, for example in grayscale print.

The palette is checked with a CVD simulation. The simulation of Machado, Oliveira, and
Fernandes (2009) maps a color, as linear sRGB, to the color that a viewer with protanopia,
deuteranopia, or tritanopia sees. The CIEDE2000 color difference (dE00) then measures how far
apart two simulated colors look; about 1 is the smallest difference that the eye notices. A
role color is useful only if it stays apart from every other role color under all four
visions (normal and the three simulations). The item colors after Tol's four were chosen by a
search for the largest worst-case dE00 over these visions, with green and red hues and greys
left out because they carry other roles.

Color scales follow the same roles. A signed quantity, such as an axial force, takes the
diverging :data:`SIGNED_COLORMAP`: blue below zero, the grey :data:`SIGNED_ZERO_COLOR` at
zero, and ochre above. Protanopia and deuteranopia keep the blue-yellow axis of these two
arms, so the sign stays visible for the most common deficiencies.
A quantity of one sign takes the sequential :data:`MAGNITUDE_COLORMAP` (light to dark blue).
Neither scale contains green or red.

Text that lies on data stays readable with one of two treatments: a thin white outline (a
halo, :func:`matplotlib.patheffects.withStroke`) for a label on thin lines, and a white box
for a label on thick bars or fills.

All sizes are in points (1/72 inch) of the printed figure, so a size table holds for every
output format. Text has categories (:data:`TEXT_SIZE_FACTORS`): tick labels, general text,
legend entries, and notes share the base size; axis labels and panel titles are one step
larger, and figure titles one more. A title is therefore never smaller than the axis labels
below it. A panel too narrow for its title wraps the title onto two lines or shortens it, and
shrinks it only when no form fits. Code that draws text names its category (:func:`text_size`)
instead of a number, so every figure follows one table. Notes (:data:`NEUTRAL_COLOR`) are dark
grey at the legend size, and both notes and legends are centered under or over the panels that
they describe.

A figure has one of two print widths (:data:`COLUMN_LAYOUTS`). The full width suits a
screen, a report page, or a figure that a paper scales down. The single-column width is drawn
at the size of one column of a two-column paper, so its text keeps its size in print.
Functions that create figures take a ``column`` option with these two values and read the
sizes from :func:`column_layout`.

The views choose one of seven default shapes (:func:`figure_size`). These shapes are defaults,
not the only allowed sizes: any other size is fine when the caller asks for it, or when the
content needs it, such as a drawing to scale of a long, flat truss (4:1). Each shape has one of
four side ratios, in landscape or in portrait:

- The golden ratio (:data:`GOLDEN_RATIO`, 1.618) is the side ratio whose rectangle, less a
  square, leaves a rectangle of the same shape. Many readers find it a balanced frame. A golden
  landscape is the default figure. It suits a history over the iterations, a bar chart, or a
  fit, whose long horizontal coordinate shows a trend best.
- The ISO ratio (:data:`ISO_RATIO`, the square root of 2 = 1.414) is the ratio of the ISO 216
  (A-series) paper sizes. Two ISO rectangles joined at their long sides make one ISO rectangle,
  so a grid of 2 by 2 ISO panels is an ISO figure again. It suits a 4 by 3 grid of panels and a
  square view with a key beside it.
- The double ratio (2:1) suits two square panels side by side, or low and wide content such
  as one row of value strips. For a row of panels, 2:1 is the widest advised shape: a wider
  figure prints its panels too small, so a longer row of panels wraps into a grid.
- A square figure suits a three-dimensional (3-D) view and a two-dimensional view whose two
  axes have the same scale. A 3-D axes keeps a fixed box aspect, and an axes with equal scales
  keeps the aspect of its data ranges. In a wide frame, both leave empty space at the sides.
  A square frame avoids that loss and keeps the drawn size of a rotating 3-D view constant.

A figure whose natural height follows its content, such as a stack of one panel per variable,
takes the shape nearest to that height (:func:`nearest_shape_size`), and its panels fill the
shape. Size limits keep a figure and its caption on one page and on one screen.

The save functions of :mod:`designoptpy.core.plotting.figures` save the whole canvas by
default, so the saved image has the figure shape too. They write raster images (PNG, JPEG, or
TIFF) at the resolution of :func:`raster_dpi` unless the caller gives one. Vector files (PDF,
SVG, and EPS) have no resolution. Animation frames and GIF rotations keep their own resolution
settings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal

from matplotlib import font_manager, rcParams
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgba

from designoptpy.core.choices import parse_choice

if TYPE_CHECKING:
    from collections.abc import Mapping

    from matplotlib.typing import LineStyleType, RcKeyType

type FigureColumn = Literal["full", "single"]
"""Print width of a figure: ``"full"`` (6.4 inches) or ``"single"`` (one paper column)."""

type FigureShape = Literal[
    "double_landscape",
    "golden_landscape",
    "iso_landscape",
    "square",
    "iso_portrait",
    "golden_portrait",
    "double_portrait",
]
"""Shape of a figure: a side ratio and an orientation (see :func:`figure_size`)."""

type TextCategory = Literal[
    "tick", "text", "legend", "note", "axis_label", "panel_title", "figure_title"
]
"""Role of a text in a figure, which sets its size (see :data:`TEXT_SIZE_FACTORS`)."""

GOLDEN_RATIO: Final[float] = (1.0 + math.sqrt(5.0)) / 2.0
"""The golden ratio, (1 + sqrt(5)) / 2 = 1.6180339887..., the side ratio of the golden shapes."""

ISO_RATIO: Final[float] = math.sqrt(2.0)
"""The ISO 216 paper ratio, sqrt(2) = 1.4142135623..., the side ratio of the ISO shapes."""

SHAPE_RATIOS: Final[Mapping[FigureShape, float]] = MappingProxyType(
    {
        "double_landscape": 2.0,
        "golden_landscape": GOLDEN_RATIO,
        "iso_landscape": ISO_RATIO,
        "square": 1.0,
        "iso_portrait": 1.0 / ISO_RATIO,
        "golden_portrait": 1.0 / GOLDEN_RATIO,
        "double_portrait": 0.5,
    }
)
"""Width / height of each :data:`FigureShape`, from the widest to the tallest."""

RASTER_DPI: Final[int] = 200
"""Preferred resolution of saved raster images in dots (pixels) per inch (DPI) of figure size.

At 200 DPI a full-width figure (6.4 inches) is 1280 pixels wide. Text, lines, and markers have
sizes in points (1/72 inch), so the resolution changes only the sharpness of a saved image, not
its layout. :func:`raster_dpi` uses another resolution for a figure whose image at this one
would be too small or too large.
"""

RASTER_SHORT_SIDE: Final[tuple[int, int]] = (600, 1000)
"""Smallest and largest shorter side, in pixels, of a raster image at the default resolution.

Six hundred pixels keep 8-point text sharp on a screen; one thousand pixels keep a tall or wide
figure at a file size and a draw time like those of a full-width figure.
"""


def raster_dpi(width: float, height: float) -> int:
    """Return the default resolution of a raster image of a figure size.

    The shorter side of the image falls in :data:`RASTER_SHORT_SIDE`. :data:`RASTER_DPI` is
    used when it gives such an image. Otherwise the result is the whole DPI that puts the
    shorter side at the nearest bound: a small figure, such as a single-column one, gets a
    higher resolution, and a large figure a lower one. No limit applies to the longer side.

    Parameters
    ----------
    width, height : float
        Size in inches of the saved region, positive and finite. The shorter side is 0.01 to
        400 inches: a whole DPI then always reaches the range, and the DPI stays below 60001.

    Returns
    -------
    int
        Positive resolution in dots per inch (DPI). A figure of 6.4 by 3.955 inches gets 200
        (1280 by 791 pixels); one of 3.4 by 2.101 inches gets 286 (972 by 600 pixels); one of
        9.6 by 9.6 inches gets 104 (998 by 998 pixels).

    Raises
    ------
    ValueError
        If ``width`` or ``height`` is not positive and finite, or the shorter side is outside
        0.01 to 400 inches.
    """
    if not (math.isfinite(width) and math.isfinite(height) and width > 0.0 and height > 0.0):
        raise ValueError("width and height must be positive and finite")
    shorter = min(width, height)
    if not 0.01 <= shorter <= 400.0:
        raise ValueError(f"the shorter side must be 0.01 to 400 inches, got {shorter:g}")
    smallest, largest = RASTER_SHORT_SIDE
    # Agg truncates a side of L inches to floor(L * DPI) pixels, so the lower bound rounds the
    # DPI up and the upper bound rounds it down.
    if shorter * RASTER_DPI < smallest:
        return math.ceil(smallest / shorter)
    if shorter * RASTER_DPI > largest:
        return math.floor(largest / shorter)
    return RASTER_DPI


PORTRAIT_HEIGHT_LIMIT: Final[float] = 8.5
"""Largest height in inches of a portrait figure, so that a figure and its caption fit a page."""

SQUARE_SIDE_LIMIT: Final[float] = 4.8
"""Largest side in inches of a square figure: three quarters of the full width.

A three-dimensional view in a 4.8-inch square has about the drawn size it has in a 6.4 by 4.8
inch frame, and the square fits a page column and a screen without scrolling.
"""


FONT_SIZE: Final[float] = 10.0
"""Base text size in points of a full-width figure: tick labels, general text, legends, notes.

Ten points is the body text size of most papers, so figure text reads as part of the page.
"""

TEXT_SIZE_FACTORS: Final[Mapping[TextCategory, float]] = MappingProxyType(
    {
        "tick": 1.0,
        "text": 1.0,
        "legend": 1.0,
        "note": 1.0,
        "axis_label": 1.1,
        "panel_title": 1.1,
        "figure_title": 1.2,
    }
)
"""Size of each :data:`TextCategory`, in multiples of the base text size.

- ``"tick"``: axis and color-key tick labels.
- ``"text"``: general text, such as direct line labels, annotations, and member numbers.
- ``"legend"``: legend entries and legend titles.
- ``"note"``: method and count notes, drawn in :data:`NEUTRAL_COLOR`.
- ``"axis_label"``: axis labels and color-key titles.
- ``"panel_title"``: the title of one panel (axes). It equals the axis label, so a panel title
  is never the weakest text of its panel. The one exception is a title that fits its panel in
  no wrapped or shortened form; it shrinks, to at least :data:`MINIMUM_TEXT_SIZE`.
- ``"figure_title"``: the title of a figure or a grid of panels (``suptitle``).

At the full width with :data:`FONT_SIZE`, this gives 10, 11, and 12 points.
"""

LINE_WIDTH: Final[float] = 1.5
"""Width in points of a data line (curves, paths, box edges) in a full-width figure."""

MARKER_SIZE: Final[float] = 4.5
"""Diameter in points of a data marker in a full-width figure: three data line widths.

A marker of three line widths stays visible on its line and does not hide its neighbors.
"""

SPINE_WIDTH: Final[float] = 0.8
"""Width in points of the axis lines (spines) and the tick marks, at every print width."""

GRID_WIDTH: Final[float] = 0.5
"""Width in points of the grid lines, at every print width."""

LEGEND_SPACING: Final[Mapping[str, float]] = MappingProxyType(
    {"handlelength": 1.6, "handletextpad": 0.5, "columnspacing": 1.2, "labelspacing": 0.3}
)
"""Legend metrics in multiples of the legend text size, by :class:`matplotlib.legend.Legend` option.

A symbol is 1.6 long, with a gap of 0.5 to its text, 1.2 between columns, and 0.3 between rows.
Matplotlib's defaults (2.0, 0.8, 2.0, 0.5) cost about 1.5 text heights more per entry, enough to
drop a column from a single-column legend. :func:`figure_style` sets these values. A legend that
can be built again after its style context ends, for example by an animation frame, passes them
directly: ``axes.legend(..., **LEGEND_SPACING)``.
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
    scale : float
        Factor on the text sizes, data line widths, and marker sizes of the full-width
        figure. Spines, tick marks, and grid lines keep their width at every print width.
    """

    width: float
    height: float
    scale: float


COLUMN_LAYOUTS: Final[Mapping[FigureColumn, ColumnLayout]] = MappingProxyType(
    {
        "full": ColumnLayout(width=6.4, height=6.4 / GOLDEN_RATIO, scale=1.0),
        "single": ColumnLayout(width=3.4, height=3.4 / GOLDEN_RATIO, scale=0.8),
    }
)
"""Sizes of the two print widths, by :data:`FigureColumn` value.

One column of a two-column paper is about 3.4 inches wide. A 6.4-inch figure scaled to that
width shrinks 10-point text to about 5.3 points, below the size of the paper text. The
single-column layout is drawn at 3.4 inches instead, with text, data lines, and markers at 0.8
of their full size. Its smallest text is then 8 points, the minimum that most journals ask
for, and it prints at that size without scaling. Spines (0.8 point) and grid lines (0.5 point)
are already near the thinnest lines that print reliably, so they do not scale.
"""

MINIMUM_TEXT_SIZE: Final[float] = FONT_SIZE * COLUMN_LAYOUTS["single"].scale
"""Smallest text size in points of any figure: 8, the base size of the single-column layout.

A view that shrinks text to make it fit, such as many row names or a long title in a narrow
panel, stops at this size.
"""


def column_layout(column: str) -> ColumnLayout:
    """Return the sizes of a print width.

    Parameters
    ----------
    column : {"full", "single"}
        Print width (see :data:`COLUMN_LAYOUTS`). The name follows the choice-name rule of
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

    The module docstring explains which shape suits which content.

    Parameters
    ----------
    shape : str
        One of the :data:`FigureShape` names. The landscape shapes take the column width and
        the height width / ratio (:data:`SHAPE_RATIOS`). ``"square"`` takes the column width,
        at most :data:`SQUARE_SIDE_LIMIT`. The portrait shapes take the column width, at most
        :data:`PORTRAIT_HEIGHT_LIMIT` high. At the single-column width,
        ``"double_landscape"`` gives the ``"golden_landscape"`` size: a 1.7-inch height
        leaves too little room for data below a title and a legend. The name follows the
        choice-name rule of :mod:`designoptpy.core.choices`.
    column : {"full", "single"}, default="full"
        Print width (see :data:`COLUMN_LAYOUTS`).

    Returns
    -------
    tuple of (float, float)
        Positive ``(width, height)`` in inches for ``figsize`` or
        :meth:`matplotlib.figure.Figure.set_size_inches`. Full width: double landscape
        6.4 by 3.2, golden landscape 6.4 by 3.955, ISO landscape 6.4 by 4.525, square 4.8 by
        4.8, ISO portrait 6.010 by 8.5, golden portrait 5.253 by 8.5, double portrait 4.25 by
        8.5.

    Raises
    ------
    TypeError
        If ``shape`` or ``column`` is not a string.
    ValueError
        If ``shape`` or ``column`` is not one of the listed values. The message lists them.
    """
    layout = column_layout(column)
    canonical = parse_choice(shape, SHAPE_RATIOS, name="shape")
    if canonical == "double_landscape" and layout is COLUMN_LAYOUTS["single"]:
        canonical = "golden_landscape"
    ratio = SHAPE_RATIOS[canonical]
    if canonical == "square":
        side = min(layout.width, SQUARE_SIDE_LIMIT)
        return (side, side)
    if ratio > 1.0:
        return (layout.width, layout.width / ratio)
    width = min(layout.width, PORTRAIT_HEIGHT_LIMIT * ratio)
    return (width, width / ratio)


def nearest_shape_size(
    width: float, height: float, *, minimum_height: float = 0.0, locked_aspect: bool = False
) -> tuple[float, float]:
    """Return ``width`` and the height of the figure shape for a natural figure size.

    A figure whose natural height follows its content (a height per panel row, per bar, or per
    legend line) passes that size and takes the result instead. Its panels then fill the shape.
    The width stays, so the text keeps its size relative to the print width.

    The shape rule:

    - Up to ``ISO_RATIO`` (sqrt(2)) widths, the result is the shape of :data:`SHAPE_RATIOS`
      nearest to the natural size, among the shapes at least ``minimum_height`` high. The
      nearest ratio is the nearest on a logarithmic scale, so 10 % too wide and 10 % too high
      count the same, and the result can be lower than the natural height.
    - Above sqrt(2) widths, a figure is tall: it takes the golden portrait (``GOLDEN_RATIO``
      widths). A caller whose minimum lies a little above it (within about 5 %) tightens its
      own spacing to fit it.
    - A minimum height always holds: a figure whose content needs more than the golden
      portrait, such as a long grid of panels of a minimum readable size, keeps that height.

    The added height of a shape belongs to the panels: a caller lets its panels grow, and does
    not move unchanged panels apart. Panels of a fixed aspect (square plots, equal axis scales,
    3-D boxes) whose size the width limits cannot grow. Their caller passes
    ``locked_aspect=True``: the figure then keeps its natural height, or tightens to a shape at
    most 5 % lower, and never takes a taller shape.

    Parameters
    ----------
    width, height : float
        Natural figure size in inches, positive and finite.
    minimum_height : float, default=0.0
        Height in inches below which the content does not fit, finite and not negative. Only
        shapes at least this high are candidates. Pass ``height`` to get the next shape up from
        a figure that has already grown to fit its content.
    locked_aspect : bool, default=False
        True when the width limits panels of a fixed aspect, so added height would only move
        them apart. The result is the highest shape between ``height / 1.05`` and ``height``
        that keeps ``minimum_height``, else ``max(height, minimum_height)``.

    Returns
    -------
    tuple of (float, float)
        ``(width, width / ratio)`` for the chosen ratio of :data:`SHAPE_RATIOS`, or
        ``(width, minimum_height)`` when the minimum exceeds the golden portrait, or the natural
        height with ``locked_aspect``.

    Raises
    ------
    ValueError
        If ``width`` or ``height`` is not positive and finite, or ``minimum_height`` is negative
        or not finite.
    """
    if not (math.isfinite(width) and math.isfinite(height) and width > 0.0 and height > 0.0):
        raise ValueError("width and height must be positive and finite")
    if not (math.isfinite(minimum_height) and minimum_height >= 0.0):
        raise ValueError("minimum_height must be finite and not negative")
    golden = GOLDEN_RATIO * width
    if locked_aspect:
        needed = max(height, minimum_height)
        lower = [
            width / ratio
            for ratio in SHAPE_RATIOS.values()
            if ratio >= 1.0 / GOLDEN_RATIO
            and needed / 1.05 <= width / ratio <= needed * (1.0 + 1e-9)
            and width / ratio >= minimum_height * (1.0 - 1e-9)
        ]
        return (width, max(lower, default=needed))
    # A relative margin, so that a height already on a shape counts as that shape.
    if minimum_height > golden * (1.0 + 1e-9):
        return (width, minimum_height)
    if height > ISO_RATIO * width * (1.0 + 1e-9):
        return (width, golden)
    # The difference of logarithms, because width / height can overflow or underflow. The
    # golden portrait is the only candidate above sqrt(2) widths, for a minimum that needs it.
    natural = math.log(width) - math.log(height)
    candidates = [
        ratio
        for ratio in SHAPE_RATIOS.values()
        if ratio >= 1.0 / GOLDEN_RATIO and width / ratio >= minimum_height * (1.0 - 1e-9)
    ]
    ratio = min(candidates, key=lambda value: abs(math.log(value) - natural))
    return (width, width / ratio)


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

INFEASIBLE_RING_COLOR: Final[str] = "#77333C"
"""Dark red of the open rings that mark physically infeasible designs.

It is :data:`BAD_COLOR` with each channel halved, so the rings keep the "rejected" meaning of
red but are much darker (CIELAB lightness L* 31) than the red crosses of bad designs (L* 61).
The two stay at least CIEDE2000 24 apart under every simulated color-vision deficiency, where
both reds would otherwise become the same grey.
"""

ITEM_COLORS: Final[tuple[str, ...]] = (
    TOL_BRIGHT["blue"],
    TOL_BRIGHT["cyan"],
    TOL_BRIGHT["yellow"],
    TOL_BRIGHT["purple"],
    "#8888EE",  # periwinkle
    "#664400",  # dark brown
    "#1100EE",  # ultramarine
    "#BB88AA",  # mauve
)
"""Eight colors that tell series apart without a good or bad meaning.

The first four are Paul Tol's blue, cyan, yellow, and purple. Periwinkle, dark brown,
ultramarine, and mauve follow. They come from a search over the sRGB colors with 16 levels per
channel, with CIELAB lightness 30 to 82, no green or red hue, and no grey. The search
maximized the worst-case CIEDE2000 difference (dE00) under normal vision and simulated
protanopia, deuteranopia, and tritanopia, against the other item colors, :data:`GOOD_COLOR`,
:data:`BAD_COLOR`, :data:`NEUTRAL_COLOR`, and :data:`PHASE_COLOR`. The first six colors stay
at least dE00 12.8 apart from each other and from those role colors, with one exception that
Tol's palette already has: blue and green are dE00 8.6 apart under tritanopia. The seventh and
eighth colors bring the worst case down to 11.7 (mauve and light grey under deuteranopia), so
views that draw many item lines give them another line style (:data:`ITEMS_PER_LINE_STYLE`).
"""

NEUTRAL_COLOR: Final[str] = "#444444"
"""Dark grey for reference lines, annotations, notes, and neutral keys."""

NOTE_LINE_SPACING: Final[float] = 1.4
"""Line spacing of every figure note, in multiples of the Matplotlib line height.

A wrapped note line then sits about 1.27 note sizes below the line above it, so descenders
and ascenders of neighboring lines stay apart."""

PHASE_COLOR: Final[str] = TOL_BRIGHT["grey"]
"""Light grey for shaded regions such as a consolidation phase."""

ITEM_LINESTYLES: Final[tuple[LineStyleType, ...]] = ("-", "--", "-.", ":", "-.", "-", "--", ":")
"""Line style of each item color, in the order of :data:`ITEM_COLORS`.

Solid, dashed, dash-dotted, and dotted for Tol's four colors. The style is the second cue that
tells series apart when color is lost, for example in grayscale print or for a color-vision
deficiency: darkened cyan and Tol blue, for example, are close in grayscale. The later four
colors repeat these styles. Each repeat pairs colors that stay at least CIEDE2000 18 apart
under every simulated deficiency, so two items with one style never look alike.
"""

ITEMS_PER_LINE_STYLE: Final[int] = 6
"""Number of consecutive items that share one line style in a view that draws many item lines.

The first six :data:`ITEM_COLORS` stay apart by color alone. The seventh and eighth are closer
to other role colors, so a view that numbers its lines (for example, a design-variable history)
draws items 1 to 6 solid, items 7 to 12 dashed, and so on. The first 24 items then differ in
color or line style.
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
# hue of Tol blue (negative) or ochre (positive).
_SIGNED_ANCHORS: Final[tuple[tuple[float, str], ...]] = (
    (0.0, "#034069"),  # t = 1:    L* 26.0, blue
    (0.125, "#045589"),  # t = 0.75: L* 34.7
    (0.25, "#276BA2"),  # t = 0.5:  L* 43.5
    (0.375, "#4581BA"),  # t = 0.25: L* 52.3
    (0.45, "#548EC9"),  # t = 0.1:  L* 57.5
    (0.5, SIGNED_ZERO_COLOR),  # zero: L* 61.3, grey
    (0.55, "#A0884A"),  # t = 0.1:  L* 57.5, ochre
    (0.625, "#917A3E"),  # t = 0.25: L* 52.2
    (0.75, "#7A6529"),  # t = 0.5:  L* 43.5
    (0.875, "#635014"),  # t = 0.75: L* 34.8
    (1.0, "#4C3C00"),  # t = 1:    L* 26.0
)

# An odd lookup-table size (257 entries) puts one entry exactly at the center, so zero gets
# exactly SIGNED_ZERO_COLOR.
SIGNED_COLORMAP: Final[LinearSegmentedColormap] = LinearSegmentedColormap.from_list(
    "designoptpy_signed", list(_SIGNED_ANCHORS), N=257
)
"""Diverging colormap for signed values: blue below zero, grey at zero, ochre above.

Use it with limits symmetric about zero, so zero maps to the center. Lightness shows the
magnitude and hue shows the sign. The two ends stay at least CIEDE2000 30 apart under every
simulated color-vision deficiency. The CIELAB lightness L* (0 black, 100 white, uniform steps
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
        Zero-based series index; an index beyond the eight item colors repeats them. Then
        separate the series with a second cue, such as a marker shape or a line style.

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


def text_color(color: str | tuple[float, float, float]) -> str:
    """Return the shade of a color that text in it needs to stay readable on white.

    Parameters
    ----------
    color : str or tuple of float
        Matplotlib color: a name, a hex code, or red, green, and blue channels in ``[0, 1]``.

    Returns
    -------
    str
        ``#rrggbb`` hex color: ``color`` itself, or its channels scaled down in steps of 10 %
        until the contrast ratio on white reaches 4.5:1. That is the ratio for normal-size
        text in the Web Content Accessibility Guidelines (WCAG 2.1, criterion 1.4.3).

    Notes
    -----
    Scaling keeps the hue, so the text still reads as the color of its mark. The channels
    are rounded down to 8 bits, which keeps the ratio at or above 4.5.
    """

    def contrast_on_white(channels: list[float]) -> float:
        """Return the WCAG contrast ratio of sRGB channels on white."""
        linear = [
            value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
            for value in channels
        ]
        luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
        return 1.05 / (luminance + 0.05)

    channels = list(to_rgba(color)[:3])
    while contrast_on_white(channels) < 4.5:
        channels = [0.9 * value for value in channels]
    red, green, blue = (math.floor(255.0 * value) / 255.0 for value in channels)
    return to_hex((red, green, blue))


def figure_style(
    *, font_size: float = FONT_SIZE, column: FigureColumn = "full"
) -> dict[RcKeyType, object]:
    """Return the Matplotlib settings of a DesignOptPy figure.

    Parameters
    ----------
    font_size : float, default=FONT_SIZE
        Base text size of the full-width figure in points, positive. Each text category takes
        its factor of :data:`TEXT_SIZE_FACTORS` times this size. The single-column layout
        scales all of them, the data line width, and the marker size by its ``scale``.
    column : {"full", "single"}, default="full"
        Print width (see :data:`COLUMN_LAYOUTS`). It sets the default figure size, a golden
        landscape, and the scale of the text, lines, and markers. For another shape, pass
        ``figsize=figure_size(...)`` when you create the figure.

    Returns
    -------
    dict[RcKeyType, object]
        Matplotlib settings (rcParams) for :func:`matplotlib.pyplot.rc_context`, which
        accepts them directly: ``with plt.rc_context(figure_style()): ...``.

    Raises
    ------
    TypeError
        If ``column`` is not a string.
    ValueError
        If ``column`` is neither ``"full"`` nor ``"single"``.

    Notes
    -----
    The text uses Computer Modern, the default font of LaTeX documents. Matplotlib ships
    this font (``cmr10``) and renders mathematical text with its own TeX-like engine
    (mathtext), so no LaTeX installation is needed. ``cmr10`` has no minus-sign glyph, so
    tick labels are rendered as mathematical text, which draws the minus sign from the math
    font. ``cmr10`` also lacks the en dash: write ``$-$`` as mathematical text, and a hyphen or
    "to" in plain text. The micro prefix of a unit, as in "μs", comes upright from the bundled
    fallback font ``DesignOpt Text Fallback``, a subset of CMU Serif Roman (Computer Modern
    Unicode) under the SIL Open Font License 1.1. Write it as the Greek small letter mu (U+03BC):
    ``cmr10`` maps the micro sign (U+00B5) to another glyph. The fonts are named directly, not
    through the generic ``serif`` family, because a figure resolves a generic family again each
    time it draws, also outside this context.

    The legend metrics are the compact :data:`LEGEND_SPACING`.

    The line colors cycle through :data:`ITEM_COLORS`, so a series without an explicit color
    is never green or red. The constrained layout reserves room for legends and colorbars.
    """
    layout = column_layout(column)
    scale = layout.scale
    _register_fallback_font()

    def size(category: TextCategory) -> float:
        """Return the size in points of one text category at this print width."""
        return TEXT_SIZE_FACTORS[category] * font_size * scale

    settings: dict[RcKeyType, object] = {
        "font.family": ["cmr10", FALLBACK_FONT_FAMILY],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "axes.prop_cycle": f"cycler(color={list(ITEM_COLORS)!r})",
        "font.size": size("text"),
        "xtick.labelsize": size("tick"),
        "ytick.labelsize": size("tick"),
        "axes.labelsize": size("axis_label"),
        "axes.titlesize": size("panel_title"),
        "figure.labelsize": size("axis_label"),
        "figure.titlesize": size("figure_title"),
        "legend.fontsize": size("legend"),
        "legend.title_fontsize": size("legend"),
        "legend.frameon": False,
        "legend.handlelength": LEGEND_SPACING["handlelength"],
        "legend.handletextpad": LEGEND_SPACING["handletextpad"],
        "legend.columnspacing": LEGEND_SPACING["columnspacing"],
        "legend.labelspacing": LEGEND_SPACING["labelspacing"],
        "axes.linewidth": SPINE_WIDTH,
        "xtick.major.width": SPINE_WIDTH,
        "ytick.major.width": SPINE_WIDTH,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": GRID_WIDTH,
        "axes.axisbelow": True,
        "lines.linewidth": LINE_WIDTH * scale,
        "lines.markersize": MARKER_SIZE * scale,
        "figure.figsize": (layout.width, layout.height),
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": 0.12,
        "figure.constrained_layout.h_pad": 0.1,
    }
    return settings


# Family of the bundled font that supplies the characters that cmr10 lacks; see figure_style.
FALLBACK_FONT_FAMILY: Final = "DesignOpt Text Fallback"


@cache
def _register_fallback_font() -> None:
    """Add the bundled fallback font to the Matplotlib font list, once per process."""
    # Matplotlib reads the file again when it draws, so the path must stay valid: a package
    # resource extracted to a temporary file would not.
    font_manager.fontManager.addfont(
        Path(__file__).parent / "_fonts" / "DesignOptTextFallback-Regular.ttf"
    )


def text_size(category: str) -> float:
    """Return the size in points of a text category under the current Matplotlib settings.

    Inside ``matplotlib.pyplot.rc_context(figure_style(...))`` the result is the size of the
    category at that print width. Outside it, the result follows the caller's base text size
    (the ``font.size`` setting), so text drawn into a caller's axes keeps the caller's scale.

    Parameters
    ----------
    category : {"tick", "text", "legend", "note", "axis_label", "panel_title", "figure_title"}
        Text role (see :data:`TEXT_SIZE_FACTORS`). The name follows the choice-name rule of
        :mod:`designoptpy.core.choices`.

    Returns
    -------
    float
        Positive size in points: ``TEXT_SIZE_FACTORS[category] * rcParams["font.size"]``.

    Raises
    ------
    TypeError
        If ``category`` is not a string.
    ValueError
        If ``category`` is not one of the listed values.
    """
    factor = TEXT_SIZE_FACTORS[parse_choice(category, TEXT_SIZE_FACTORS, name="category")]
    return factor * float(rcParams["font.size"])
