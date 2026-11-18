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
annotations.

Text that lies on data stays readable with one of two treatments: a thin white outline (a
halo, :func:`matplotlib.patheffects.withStroke`) for a label on thin lines, and a white box
for a label on thick bars or fills.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from matplotlib.colors import to_rgba

if TYPE_CHECKING:
    from matplotlib.typing import RcKeyType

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


def figure_style(*, font_size: float = 12.0) -> dict[RcKeyType, object]:
    """Return the Matplotlib settings of a DesignOptPy figure.

    Parameters
    ----------
    font_size : float, default=12.0
        Base text size in points. Axis labels are 1.125 times larger and legends 0.92
        times as large.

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
    is never green or red. The text sizes keep labels readable when a 6.4 by 4.8 inch
    figure is scaled down to one column of a paper. The constrained layout reserves room
    for legends and colorbars.
    """
    settings: dict[RcKeyType, object] = {
        "font.family": "cmr10",
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "axes.prop_cycle": f"cycler(color={list(ITEM_COLORS)!r})",
        "font.size": font_size,
        "axes.labelsize": 1.125 * font_size,
        "axes.titlesize": 1.125 * font_size,
        "legend.fontsize": 0.92 * font_size,
        "legend.frameon": False,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 1.8,
        "lines.markersize": 4.5,
        "figure.figsize": (6.4, 4.8),
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": 0.12,
        "figure.constrained_layout.h_pad": 0.1,
    }
    return settings
