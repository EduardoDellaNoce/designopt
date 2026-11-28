# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Show every color palette and every colormap of DesignOptPy in two gallery figures.

Problem: a figure needs colors for categories (for example the lines of several methods)
and color scales for ordered values (for example contours or surfaces). The lesson lists the
discrete palettes and the continuous colormaps of DesignOptPy and draws each one, so that a
reader can compare them and choose.

Assumptions: the palettes are the color roles of the figure style, the IBM palette, the
Okabe-Ito palette, and the 18 Tol palettes. The colormaps are the two role colormaps of the
figure style (signed and magnitude), the eight maps of the viridis family, and the 22
cmocean maps, normal and inverted. The cmocean maps need the optional ``cmocean`` package,
part of the ``designoptpy-core[colors]`` extra.

A call of :func:`run`, and also direct execution, prints the palette count, each palette with
its color count, the colormap count, the usage rule, the role rule of the figure style, and
short notes on the color scales. It records this console output in a new
``RESULTS/color_gallery/<timestamp>`` folder below the current folder and saves two figures:
``palettes.png``, one row of swatches per palette, and ``colormaps.png``, one bar per
colormap. Then it shows the figures and waits until their windows close.
``results_folder=None``, or the script option ``--no-save``, writes no file.
``show_figures=False``, or ``--no-show``, shows no window. ``keep_figures=True`` keeps the
figures open after the call for interactive inspection.

Theory: use a palette for categories and a colormap for ordered values. The IBM, Okabe-Ito,
and Tol palettes are designed to stay distinguishable for the common forms of color-vision
deficiency. Viridis is perceptually uniform: equal value steps look like equal color steps,
also in grayscale. A sequential colormap changes in one direction. A diverging colormap,
such as ``balance``, has a neutral center for values around a reference, such as a zero
deficit. A cyclic colormap, such as ``phase``, has equal ends for angles. Some Tol palettes
use their last color for missing data. The gallery shows each stored color once; it does
not simulate color-vision deficiency.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
from matplotlib.colors import to_rgb

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting.colors import (
    color_palette_ibm,
    color_palette_okabe_ito,
    color_palette_tol,
    colormap_cmocean,
    colormap_viridis,
)
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    GOOD_COLOR,
    ITEM_COLORS,
    MAGNITUDE_COLORMAP,
    NEUTRAL_COLOR,
    PHASE_COLOR,
    SIGNED_COLORMAP,
)
from designoptpy.core.validation import validate_integer

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

TOL_PALETTES: Final = (
    "bright",
    "high-contrast",
    "vibrant",
    "muted",
    "medium-contrast",
    "pale",
    "dark",
    "light",
    "sunset",
    "nightfall",
    "burd",
    "prgn",
    "ylorbr",
    "iridescent",
    "incandescent",
    "discrete-rainbow",
    "discrete-rainbow-23",
    "smooth-rainbow",
)
"""The 18 Tol palette types, in gallery order."""

VIRIDIS_MAPS: Final = (
    "viridis",
    "magma",
    "inferno",
    "plasma",
    "cividis",
    "rocket",
    "mako",
    "turbo",
)
"""The eight maps of the viridis family, in gallery order."""

CMOCEAN_MAPS: Final = (
    "thermal",
    "haline",
    "solar",
    "ice",
    "gray",
    "oxy",
    "deep",
    "dense",
    "algae",
    "matter",
    "turbid",
    "speed",
    "amp",
    "tempo",
    "rain",
    "phase",
    "topo",
    "balance",
    "delta",
    "curl",
    "diff",
    "tarn",
)
"""The 22 cmocean maps, in gallery order."""

_EDGE_COLOR: Final = (0.75, 0.75, 0.75)
"""Thin grey swatch edge."""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PaletteEntry(ImmutableArrayRecord):
    """One discrete palette of the gallery.

    Attributes
    ----------
    family : str
        ``"roles"``, ``"ibm"``, ``"okabe-ito"``, or ``"tol"``.
    name : str
        ``"color roles"``, ``"IBM"``, ``"Okabe-Ito"``, or the Tol palette type.
    colors : numpy.ndarray of shape (n_colors, 3)
        Red, green, and blue channels in ``[0, 1]``, in stored order.
    """

    family: str
    name: str
    colors: FloatArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ColormapEntry(ImmutableArrayRecord):
    """One colormap of the gallery, sampled at ``number_levels`` levels.

    Attributes
    ----------
    family : str
        ``"roles"``, ``"viridis"``, or ``"cmocean"``.
    name : str
        ``"signed"`` or ``"magnitude"`` for the role maps; otherwise the map name.
    invert : bool
        True for an inverted cmocean map.
    colors : numpy.ndarray of shape (number_levels, 3)
        Red, green, and blue channels in ``[0, 1]``, from the low to the high end.
    """

    family: str
    name: str
    invert: bool
    colors: FloatArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ColorGallery(ImmutableArrayRecord):
    """Every palette and every colormap of the gallery.

    Attributes
    ----------
    palettes : tuple of PaletteEntry
        21 entries: the color roles, IBM, Okabe-Ito, and the 18 Tol palettes.
    colormaps : tuple of ColormapEntry
        54 entries: the two role maps, the eight viridis-family maps, the 22 cmocean maps,
        and the 22 inverted cmocean maps.
    """

    palettes: tuple[PaletteEntry, ...]
    colormaps: tuple[ColormapEntry, ...]


def run(
    *,
    number_levels: int = 64,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ColorGallery:
    """Collect every palette and colormap, print the gallery summary, and draw both figures.

    Parameters
    ----------
    number_levels : int, default=64
        Number of levels at which every colormap is sampled; an integer of at least 2.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/color_gallery/<timestamp>`` run folder.
        A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the figures
        ``palettes.png`` and ``colormaps.png``. None writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows, and then it closes the figures.
    keep_figures : bool, default=False
        Keep the figures open as pyplot figures after the call. With ``show_figures``, the
        windows open without waiting. Without ``show_figures``, nothing is displayed until
        the caller calls ``pyplot.show()``. With ``results_folder=None`` and both options
        False, the call draws no figure.

    Returns
    -------
    ColorGallery
        21 palettes and 54 colormaps, each with its colors.

    Raises
    ------
    TypeError
        If ``number_levels`` is not an integer, or ``show_figures`` or ``keep_figures`` is
        not a Boolean.
    ValueError
        If ``number_levels`` is below 2. These checks run before the run folder is created.
    ImportError
        If the optional ``cmocean`` package is missing; install ``designoptpy-core[colors]``.

    Notes
    -----
    The role maps are sampled at ``numpy.linspace(0, 1, number_levels)``. The signed map has
    257 table entries, so zero has its own entry: with an odd level count, the middle level
    is the grey ``SIGNED_ZERO_COLOR``. A figure that fails to draw or save is closed before
    the error propagates.
    """
    number_levels = validate_integer(number_levels, "number_levels", minimum=2)
    for name, switch in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(switch, bool):
            raise TypeError(f"{name} must be a Boolean; received {type(switch).__name__}")
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("color_gallery", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        roles = (GOOD_COLOR, BAD_COLOR, *ITEM_COLORS, NEUTRAL_COLOR, PHASE_COLOR)
        palettes = (
            PaletteEntry(
                family="roles",
                name="color roles",
                colors=np.array([to_rgb(color) for color in roles], dtype=np.float64),
            ),
            PaletteEntry(family="ibm", name="IBM", colors=color_palette_ibm()),
            PaletteEntry(family="okabe-ito", name="Okabe-Ito", colors=color_palette_okabe_ito()),
            *(
                PaletteEntry(family="tol", name=name, colors=color_palette_tol(None, name))
                for name in TOL_PALETTES
            ),
        )
        print(f"{len(palettes)} palettes:", flush=True)
        for palette in palettes:
            print(
                f"  {palette.family:>9}  {palette.name:<20} {palette.colors.shape[0]:3d} colors",
                flush=True,
            )
        levels = np.linspace(0.0, 1.0, number_levels)
        colormaps = (
            ColormapEntry(
                family="roles",
                name="signed",
                invert=False,
                colors=np.asarray(SIGNED_COLORMAP(levels), dtype=np.float64)[:, :3],
            ),
            ColormapEntry(
                family="roles",
                name="magnitude",
                invert=False,
                colors=np.asarray(MAGNITUDE_COLORMAP(levels), dtype=np.float64)[:, :3],
            ),
            *(
                ColormapEntry(
                    family="viridis",
                    name=name,
                    invert=False,
                    colors=colormap_viridis(name, number_levels),
                )
                for name in VIRIDIS_MAPS
            ),
            *(
                ColormapEntry(
                    family="cmocean",
                    name=name,
                    invert=invert,
                    colors=colormap_cmocean(name, number_levels, invert=invert),
                )
                for invert in (False, True)
                for name in CMOCEAN_MAPS
            ),
        )
        print(
            f"{len(colormaps)} colormaps at {number_levels} levels: 2 role maps (signed, "
            f"magnitude), {len(VIRIDIS_MAPS)} viridis-family maps, and {len(CMOCEAN_MAPS)} "
            "cmocean maps, normal and inverted.",
            flush=True,
        )
        for line in (
            "Use a palette for categories, such as the lines of several methods, and a "
            "colormap for ordered values, such as contours and surfaces.",
            "Figure roles: green only for good designs and red only for bad designs; item "
            "colors for series; grey for references and phases.",
            "A signed quantity takes the signed map with limits symmetric about zero; a "
            "quantity of one sign takes the magnitude map.",
            "IBM, Okabe-Ito, and Tol palettes are designed for color-vision deficiency; "
            "viridis is perceptually uniform, also in grayscale.",
            "Sequential maps change in one direction; diverging maps (such as balance) have a "
            "neutral center; cyclic maps (such as phase) have equal ends.",
            "Some Tol palettes use their last color for missing data. The gallery does not "
            "simulate color-vision deficiency.",
        ):
            print(line, flush=True)
        gallery = ColorGallery(palettes=palettes, colormaps=colormaps)
        # The figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import figure_style

            # plt.ioff() keeps an interactive session from showing a figure before the show
            # step. figure_style() gives the figures the font and sizes of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    figure = plt.figure(figsize=(9.0, 6.4), dpi=100)
                    figures.append(figure)
                    _draw_palettes(figure, gallery.palettes)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "palettes.png")
                    figure = plt.figure(figsize=(9.0, 7.6), dpi=100)
                    figures.append(figure)
                    _draw_colormaps(figure, gallery.colormaps)
                    if archive is not None:
                        assert archive.path is not None
                        # The gallery has no fixed frame; the crop keeps the long titles.
                        save_figure(figure, archive.path / "colormaps.png", crop=True)
                except BaseException:
                    for created in figures:
                        plt.close(created)
                    raise
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return gallery


def _draw_palettes(figure: Figure, palettes: Sequence[PaletteEntry]) -> None:
    """Draw the non-Tol palettes in an upper tile and the Tol palettes in a lower tile.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Empty destination figure, created inside the figure style.
    palettes : sequence of PaletteEntry
        Gallery palettes; the family ``"tol"`` goes to the lower tile.

    Returns
    -------
    None
        The function adds two axes with one row of swatches per palette.

    Notes
    -----
    Color ``k`` of a palette fills ``[k + 0.05, k + 0.95] x [row - 0.4, row + 0.4]`` with a
    thin grey edge. Both tiles use the column count of the longest palette, so equal swatch
    positions line up.
    """
    from matplotlib.collections import PolyCollection

    upper = [palette for palette in palettes if palette.family != "tol"]
    lower = [palette for palette in palettes if palette.family == "tol"]
    columns = max(palette.colors.shape[0] for palette in palettes)
    tiles = figure.subplots(2, 1, height_ratios=[len(upper) + 1, len(lower) + 1])
    for axes, group, title in (
        (tiles[0], upper, "color roles, color_palette_ibm(), color_palette_okabe_ito()"),
        (tiles[1], lower, "color_palette_tol(palette_type=...)"),
    ):
        rectangles: list[FloatArray] = []
        faces: list[FloatArray] = []
        for row, palette in enumerate(group):
            for column, color in enumerate(palette.colors):
                rectangles.append(_rectangle(column + 0.05, column + 0.95, row - 0.4, row + 0.4))
                faces.append(color)
        axes.add_collection(
            PolyCollection(rectangles, facecolors=faces, edgecolors=[_EDGE_COLOR], linewidths=0.5)
        )
        axes.set_xlim(0.0, columns)
        _format_tile(axes, [palette.name for palette in group], title)


def _draw_colormaps(figure: Figure, colormaps: Sequence[ColormapEntry]) -> None:
    """Draw the role and viridis maps in an upper tile and the cmocean maps in two lower tiles.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Empty destination figure, created inside the figure style.
    colormaps : sequence of ColormapEntry
        Gallery colormaps; normal cmocean maps go to the lower left tile and inverted ones to
        the lower right tile.

    Returns
    -------
    None
        The function adds three axes with one bar per colormap.

    Notes
    -----
    Each map is one bar of ``number_levels`` rectangles of width ``1 / number_levels`` from 0
    to 1, without edges and with the height 0.8. The rectangles carry fixed face colors, so
    the axes colormap changes no color.
    """
    from matplotlib.collections import PolyCollection

    upper = [entry for entry in colormaps if entry.family != "cmocean"]
    normal = [entry for entry in colormaps if entry.family == "cmocean" and not entry.invert]
    inverted = [entry for entry in colormaps if entry.family == "cmocean" and entry.invert]
    layout = figure.subplot_mosaic(
        [["upper", "upper"], ["normal", "inverted"]],
        height_ratios=[len(upper) + 1, len(normal) + 1],
    )
    for key, group, title in (
        (
            "upper",
            upper,
            "SIGNED_COLORMAP, MAGNITUDE_COLORMAP, colormap_viridis(map_name, number_levels)",
        ),
        ("normal", normal, "colormap_cmocean(map_name, number_levels)"),
        ("inverted", inverted, "colormap_cmocean(map_name, number_levels, invert=True)"),
    ):
        axes = layout[key]
        rectangles: list[FloatArray] = []
        faces: list[FloatArray] = []
        for row, entry in enumerate(group):
            width = 1.0 / entry.colors.shape[0]
            for level, color in enumerate(entry.colors):
                rectangles.append(
                    _rectangle(level * width, (level + 1) * width, row - 0.4, row + 0.4)
                )
                faces.append(color)
        axes.add_collection(PolyCollection(rectangles, facecolors=faces, linewidths=0.0))
        axes.set_xlim(0.0, 1.0)
        _format_tile(axes, [entry.name for entry in group], title)


def _rectangle(left: float, right: float, bottom: float, top: float) -> FloatArray:
    """Return the four corners of an axis-aligned rectangle as polygon vertices.

    Parameters
    ----------
    left, right, bottom, top : float
        Rectangle edges in data coordinates, with ``left < right`` and ``bottom < top``.

    Returns
    -------
    numpy.ndarray of shape (4, 2)
        Corners in counterclockwise order, starting at the lower left corner.
    """
    return np.array([[left, bottom], [right, bottom], [right, top], [left, top]])


def _format_tile(axes: Axes, names: Sequence[str], title: str) -> None:
    """Give a gallery tile its row names, its title, and no ruler lines.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Tile with one row per entry at the y positions ``0, 1, ...``.
    names : sequence of str
        Row names, the first one at the top.
    title : str
        Tile title.

    Returns
    -------
    None
        The function sets the y limits (first row at the top), the y tick labels, the title
        in a monospace font, and hides the x axis, the spines, the grid, and the tick marks.
    """
    axes.set_ylim(len(names) - 0.5, -0.5)
    axes.set_yticks(range(len(names)), list(names), fontsize=8)
    axes.tick_params(length=0)
    axes.get_xaxis().set_visible(False)
    axes.grid(False)
    for spine in axes.spines.values():
        spine.set_visible(False)
    # The titles name code. A monospace font shows them as code, and it has an underscore
    # glyph, which the Computer Modern text font of the figure style lacks.
    axes.set_title(title, fontsize=9, fontweight="normal", fontfamily="monospace")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Draw every palette and colormap of DesignOptPy, record the run below RESULTS in "
            "the current folder, and show the figures."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
