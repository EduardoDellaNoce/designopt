# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Format individual figures and export them in portable formats.

The functions apply text, size, legend, and view controls to the figure or axes that the
caller supplies. They do not close the caller's figures.

Staged output. The save functions render every requested file to a temporary file before they
replace any destination (:func:`designoptpy.core.io.outputs.staged_output_files`). A handled
rendering or replacement failure therefore keeps the previous destination bytes and removes
the new outputs. The functions that change a figure or a view for the export restore it after
a failure.

Editable figure file. The two save functions also write ``<name>.pickle.gz`` next to the
images. It holds the whole Matplotlib figure in Python's object-serialization format (a
pickle), compressed with gzip. :func:`load_figure` opens it again as a live figure that can be
shown, changed, and rotated in three dimensions. Python stores a function by its import name,
so a figure that holds a local function (a ``lambda`` or a function defined inside another
function), for example in a tick formatter, cannot be pickled. :func:`load_figure` states the
limits of the file.

Text engines. Matplotlib math text is a parser and layout engine inside Matplotlib for a subset
of TeX math. It needs no external program and draws glyphs from fonts that Matplotlib ships.
With the Computer Modern font of :func:`designoptpy.core.plotting.style.figure_style`, default
figures already have the LaTeX look. Matplotlib ``usetex`` instead writes each text into a
small LaTeX document and runs the external ``latex`` program, which produces a
device-independent (DVI) file. Matplotlib reads that file for vector output, or converts it to
a raster image with ``dvipng``. So ``usetex`` supports full LaTeX, inside and outside ``$``
signs, at the cost of an external installation and a slower first draw. Matplotlib caches the
results in its ``tex.cache`` folder. :func:`format_figure_text` selects the engine.
"""

from __future__ import annotations

import gzip
import locale
import pickle
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import atan2, ceil, degrees, floor, hypot
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import matplotlib
import numpy as np
from matplotlib import rc_context, rcParams
from matplotlib.artist import Artist, ArtistInspector
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure, SubFigure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.legend import Legend
from matplotlib.text import Text
from matplotlib.ticker import Locator, LogLocator, MaxNLocator, ScalarFormatter
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray
from designoptpy.core.choices import choice_key, parse_choice
from designoptpy.core.io.outputs import staged_output_files
from designoptpy.core.plotting.style import (
    FONT_SIZE,
    NEUTRAL_COLOR,
    NOTE_LINE_SPACING,
    RASTER_DPI,
    RASTER_SHORT_SIDE,
    figure_style,
    raster_dpi,
    text_size,
)

if TYPE_CHECKING:
    from matplotlib.transforms import Bbox
    from PIL import Image

_VECTOR_FORMATS: Final = frozenset({"pdf", "eps", "ps", "svg", "svgz", "pgf"})
"""Formats whose images are vector drawings; they hold at most rasterized elements."""

FIGURE_FILE_SUFFIX: Final = ".pickle.gz"
"""File-name ending of an editable figure file (format name ``"pickle"``)."""

_FIGURE_FILE_WARNING: Final = "Figure file not written"
"""Start of the warning when a figure cannot be pickled; a warning filter can match it."""


@dataclass(frozen=True)
class ItemCount:
    """Counts of the distinct source items of one kind in a figure, for its omission note.

    A source item is one input value or row, such as one record of a history. It counts once,
    also when several panels draw it, and it counts as omitted when at least one panel omits it.
    An item omitted for both reasons counts as nonfinite.

    Attributes
    ----------
    items : str
        Plural noun of the items, such as ``"records"``.
    shown : int
        Nonnegative number of items that every panel draws.
    nonfinite : int, default=0
        Nonnegative number of items omitted because a required value is not finite.
    nonpositive : int, default=0
        Nonnegative number of finite items omitted because a logarithmic axis cannot show a
        zero or negative value.
    shared : bool, default=False
        Whether several panels draw these items. The note then says "omitted from at least one
        panel".
    """

    items: str
    shown: int
    nonfinite: int = 0
    nonpositive: int = 0
    shared: bool = False

    @classmethod
    def of(
        cls,
        items: str,
        nonfinite: ArrayLike,
        nonpositive: ArrayLike | None = None,
        *,
        shared: bool = False,
    ) -> ItemCount:
        """Return the counts of boolean masks with one entry per source item.

        Parameters
        ----------
        items : str
            Plural noun of the items.
        nonfinite : array_like of bool
            True for an item that a panel omits because a required value is not finite.
        nonpositive : array_like of bool or None, default=None
            True for an item that a panel omits because a logarithmic axis cannot show its
            value. None means no such item.
        shared : bool, default=False
            Whether several panels draw these items.

        Returns
        -------
        ItemCount
            The counts.

        Raises
        ------
        ValueError
            If the two masks have different shapes.
        """
        missing = np.asarray(nonfinite, dtype=bool).reshape(-1)
        unplaced = (
            np.zeros_like(missing)
            if nonpositive is None
            else np.asarray(nonpositive, dtype=bool).reshape(-1)
        )
        if unplaced.shape != missing.shape:
            raise ValueError("the omission masks must have one entry per source item")
        unplaced = unplaced & ~missing
        return cls(
            items,
            int(np.count_nonzero(~(missing | unplaced))),
            int(np.count_nonzero(missing)),
            int(np.count_nonzero(unplaced)),
            shared,
        )

    def largest(self, other: ItemCount) -> ItemCount:
        """Return the counts with each number at the larger value of ``self`` and ``other``.

        The note of the result is at least as long as the note of either, so it bounds the
        footer of an animation.
        """
        return ItemCount(
            self.items,
            max(self.shown, other.shown),
            max(self.nonfinite, other.nonfinite),
            max(self.nonpositive, other.nonpositive),
            self.shared,
        )


def omission_note(counts: Sequence[ItemCount]) -> str:
    """Return the omission note of a figure, or ``""`` when no item is omitted.

    Each kind of item with an omission gives one clause, such as ``"records shown: 2; omitted
    from at least one panel as nonfinite: 1; as nonpositive on a log axis: 1"``. A reason with a
    zero count is left out.

    Parameters
    ----------
    counts : Sequence[ItemCount]
        Counts of each kind of source item in the figure.

    Returns
    -------
    str
        Clauses separated by ``"; "``.
    """
    clauses: list[str] = []
    for count in counts:
        if count.nonfinite + count.nonpositive == 0:
            continue
        place = " from at least one panel" if count.shared else ""
        clauses.append(f"{count.items} shown: {count.shown}")
        # The first reason says where the items are omitted; a second one only names itself.
        lead = f"omitted{place} "
        for number, reason in (
            (count.nonfinite, "nonfinite"),
            (count.nonpositive, "nonpositive on a log axis"),
        ):
            if number:
                clauses.append(f"{lead}as {reason}: {number}")
                lead = ""
    return "; ".join(clauses)


def wrap_note(note: str, label: Text, width: float) -> list[str]:
    """Return the lines of ``note`` that fit ``width`` pixels when ``label`` draws them.

    A line breaks after a ``"; "`` separator when it can, so each clause stays whole. A clause
    wider than the line breaks after its commas, and a part still wider at spaces; only a single
    word or math expression (between ``$`` signs) wider than the line can exceed it.
    The renderer of the figure measures each candidate line as ``label``, so the font, the text
    engine, and the resolution are the ones that draw the note.

    Parameters
    ----------
    note : str
        One line of text, without line breaks; empty gives no lines.
    label : Text
        Text artist of a figure that draws the note. Its text changes; the caller sets the
        final text.
    width : float
        Positive available width in display pixels.

    Returns
    -------
    list[str]
        The lines, each with its clause separators.
    """
    if not note:
        return []
    label.set_visible(True)

    def measured(text: str) -> float:
        """Return the drawn width of ``text`` in pixels."""
        label.set_text(text)
        return float(label.get_window_extent().width)

    def split(text: str, separator: str) -> list[str]:
        """Split ``text`` after each ``separator`` outside math text; each part keeps its mark."""
        parts = [""]
        inside = False
        index = 0
        while index < len(text):
            if text[index] == "$":
                inside = not inside
            if not inside and text.startswith(separator, index):
                parts[-1] += separator.rstrip(" ")
                parts.append("")
                index += len(separator)
                continue
            parts[-1] += text[index]
            index += 1
        return parts

    def pack(text: str, levels: tuple[str, ...]) -> list[str]:
        """Break ``text`` at the first separator of ``levels``; a part too wide breaks further."""
        lines: list[str] = []
        for part in split(text, levels[0]):
            if lines and measured(f"{lines[-1]} {part}") <= width:
                lines[-1] = f"{lines[-1]} {part}"
            elif len(levels) == 1 or measured(part) <= width:
                lines.append(part)
            else:
                lines.extend(pack(part, levels[1:]))
        return lines

    # Clauses stay whole when they can; a clause too wide breaks after its commas, and a part
    # still too wide at spaces. Math text never breaks.
    return pack(note, ("; ", ", ", " "))


def set_omission_note(
    figure: Figure,
    counts: Sequence[ItemCount],
    *,
    bound: Sequence[ItemCount] | None = None,
    footer: str = "",
) -> Text | None:
    """Write the one omission note of a figure below its panels, or remove it.

    The note (:func:`omission_note`) is the figure footer label (``Figure.supxlabel``):
    centered, dark grey (:data:`~designoptpy.core.plotting.style.NEUTRAL_COLOR`), at the legend
    size and the note line spacing (:data:`~designoptpy.core.plotting.style.NOTE_LINE_SPACING`),
    and wrapped to the figure width. The constrained layout reserves its room. A second call
    replaces the text of the same label, so an animation updates one note per frame.

    Parameters
    ----------
    figure : Figure
        Figure of the panels.
    counts : Sequence[ItemCount]
        Counts of the shown frame.
    bound : Sequence[ItemCount] | None, default=None
        Largest counts of any frame of an animation (:meth:`ItemCount.largest`). The footer
        then always holds the lines of their note, so every frame keeps one layout. None
        reserves only the lines of ``counts``.
    footer : str, default=""
        Lines of the figure's own footer, written above the note. A line wider than the figure
        wraps as the note does.

    Returns
    -------
    Text | None
        The footer label, or None when there is no footer, no omission, and no reserved line.
    """
    label = figure.supxlabel(
        footer or " ",
        fontsize=text_size("legend"),
        color=NEUTRAL_COLOR,
        ha="center",
        linespacing=NOTE_LINE_SPACING,
    )
    # A margin of 16 points keeps the widest line off the figure edges.
    width = figure.bbox.width - 16.0 * figure.dpi / 72.0
    own = [
        wrapped
        for line in (footer.split("\n") if footer else [])
        for wrapped in (wrap_note(line, label, width) or [line])
    ]
    lines = wrap_note(omission_note(counts), label, width)
    reserved = len(wrap_note(omission_note(bound or ()), label, width))
    lines.extend([" "] * max(0, reserved - len(lines)))
    text = "\n".join([*own, *lines])
    if not text:
        label.set_text("")
        label.set_visible(False)
        label.set_in_layout(False)
        return None
    label.set_text(text)
    label.set_visible(True)
    label.set_in_layout(True)
    return label


def style_axes(axes: Axes, *, font_size: float = FONT_SIZE, grid: bool = True) -> Axes:
    """Give existing axes the sizes, grid, and frame of a DesignOptPy figure.

    The function changes only ``axes``, not the global Matplotlib settings or other figures.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes to modify.
    font_size : float, default=FONT_SIZE
        Positive base text size in points, as in
        :func:`designoptpy.core.plotting.style.figure_style`.
    grid : bool, default=True
        Whether to show the axes grid.

    Returns
    -------
    matplotlib.axes.Axes
        The same axes.

    Raises
    ------
    ValueError
        If ``font_size`` is not positive and finite.

    Notes
    -----
    The text sizes and the grid follow :func:`designoptpy.core.plotting.style.figure_style`.
    The grid lies behind the data, the top and right spines (frame lines) are hidden, and an
    existing legend loses its frame. Three-dimensional axes also get the z-label size, but
    keep their spines and Matplotlib's 3-D grid style, because ``Axes3D.grid`` only switches
    the grid on or off.

    The function keeps the font family, because the family must be set when the text is
    created. For the Computer Modern font, create the figure inside
    ``matplotlib.pyplot.rc_context(figure_style())``.
    """
    if not np.isfinite(font_size) or font_size <= 0:
        raise ValueError("font_size must be finite and positive")
    style = figure_style(font_size=font_size)
    label_size = cast(float, style["axes.labelsize"])
    axes.tick_params(labelsize=cast(float, style["xtick.labelsize"]))
    axes.xaxis.label.set_fontsize(label_size)
    axes.yaxis.label.set_fontsize(label_size)
    axes.title.set_fontsize(cast(float, style["axes.titlesize"]))
    if isinstance(axes, Axes3D):
        axes.zaxis.label.set_fontsize(label_size)
        axes.grid(grid)
    else:
        if grid:
            axes.grid(True, alpha=style["grid.alpha"], linewidth=style["grid.linewidth"])
            axes.set_axisbelow(True)
        else:
            axes.grid(False)
        axes.spines[["top", "right"]].set_visible(False)
    legend = axes.get_legend()
    if legend is not None:
        legend.set_frame_on(False)
        for text in legend.get_texts():
            text.set_fontsize(cast(float, style["legend.fontsize"]))
    return axes


TICK_STEPS: Final = (1.0, 2.0, 2.5, 5.0, 10.0)
"""Allowed tick steps, times a power of ten: the steps of Matplotlib's ``AutoLocator``.

Steps such as 3, 4, or 1.5 make the reader add uneven amounts between labels."""


def tick_locator(
    nbins: int | Literal["auto"] = "auto",
    *,
    integer: bool = False,
    min_n_ticks: int = 2,
    symmetric: bool = False,
) -> MaxNLocator:
    """Return a tick locator that places ticks only at the allowed steps :data:`TICK_STEPS`.

    Parameters
    ----------
    nbins : int or "auto", default="auto"
        Largest number of intervals between ticks, positive; ``"auto"`` derives it from the
        axis length, as ``AutoLocator`` does.
    integer : bool, default=False
        Whether the ticks are whole numbers, as on an iteration axis. Steps below one and the
        step 2.5 times one are then not used, so the axis reads ``0, 5, 10``, not ``0, 3, 6``.
    min_n_ticks : int, default=2
        Smallest number of ticks, positive.
    symmetric : bool, default=False
        Whether the ticks are symmetric about zero.

    Returns
    -------
    MaxNLocator
        The locator.
    """
    return MaxNLocator(
        nbins=nbins,
        steps=list(TICK_STEPS),
        integer=integer,
        min_n_ticks=min_n_ticks,
        symmetric=symmetric,
    )


DECADE_STEPS: Final = (1, 2, 5)
"""Allowed exponent steps of labeled decades, times a power of ten: :data:`TICK_STEPS` in whole
numbers (2.5 is not a whole exponent)."""


class DecadeLocator(Locator):
    """Tick locator of a logarithmic axis that labels decades at one round exponent step.

    The major ticks are the decades ``10**k`` whose exponents ``k`` are multiples of a step of
    :data:`DECADE_STEPS` times a power of ten. The step is the smallest that keeps at most
    ``bins + 1`` ticks, as :func:`tick_locator` keeps at most ``bins + 1`` ticks on a linear
    axis. An axis reads ``10^0, 10^-2, 10^-4``, never ``10^1, 10^-2, 10^-5``, so the reader
    counts decades from a round anchor. With fewer than two decades inside the axis,
    Matplotlib's :class:`~matplotlib.ticker.LogLocator` places the ticks.

    Parameters
    ----------
    minor : bool, default=False
        False places the labeled decades. True places the unlabeled ticks ``j * 10**k``,
        ``j = 2, ..., 9``, when the step is one decade, and no ticks for a longer step, so no
        decade between two labels carries an unlabeled mark.
    """

    def __init__(self, *, minor: bool = False) -> None:
        self._minor = minor

    def __call__(self) -> Sequence[float]:
        """Return the ticks of the current view of the axis."""
        if self.axis is None:
            raise RuntimeError("DecadeLocator has no axis. Use tick_values with explicit bounds.")
        low, high = self.axis.get_view_interval()
        return self.tick_values(float(low), float(high))

    def tick_values(self, vmin: float, vmax: float) -> Sequence[float]:
        """Return the ticks from ``vmin`` to ``vmax``, positive bounds in any order."""
        low, high = sorted((vmin, vmax))
        fallback = LogLocator(subs="auto") if self._minor else LogLocator()
        fallback.set_axis(self.axis)
        if not (low > 0.0 and np.isfinite(high)):
            return fallback.tick_values(vmin, vmax)
        # A tolerance of 1e-9 decades keeps a decade on an axis end despite rounding.
        first = ceil(float(np.log10(low)) - 1e-9)
        last = int(np.floor(float(np.log10(high)) + 1e-9))
        if last - first < 1:
            return fallback.tick_values(vmin, vmax)
        # Intervals that fit the axis, as ``MaxNLocator(nbins="auto")`` counts them.
        bins = int(np.clip(self.axis.get_tick_space(), 1, 9)) if self.axis is not None else 9
        steps = (factor * 10**power for power in range(400) for factor in DECADE_STEPS)
        step = next(s for s in steps if len(range(-(-first // s) * s, last + 1, s)) <= bins + 1)
        if not self._minor:
            return [10.0**k for k in range(-(-first // step) * step, last + 1, step)]
        if step > 1:
            return []
        return [j * 10.0**k for k in range(first - 1, last + 1) for j in range(2, 10)]


class ExactDecimalFormatter(ScalarFormatter):
    """Tick formatter that writes the labels of one axis with one exact decimal count.

    The labels use the fewest decimals that write every tick exactly, and a whole number has
    no decimals: an axis reads ``0, 0.5, 1`` and ``1.75, 1.80``, never ``0.0`` or ``1.8``
    beside ``1.75``. The parameters, the offset, the shared power of ten, math text, and the
    locale are those of :class:`~matplotlib.ticker.ScalarFormatter`.

    When more than 20 decimals would be needed, as for ticks 0, 1e-25, and 1, each label
    instead gets the fewest significant digits that write it exactly (``0, 1e-25, 1``). A
    nonzero tick therefore never reads as zero.

    Notes
    -----
    :class:`~matplotlib.ticker.ScalarFormatter` chooses its decimals with a tolerance of a
    thousandth of the tick range, so ticks 1 and 1.0001 on a range of 2 both read ``1``. Here
    the tolerance is a thousandth of the smallest gap between two ticks, after the offset and
    the power of ten. A tick that the decimals miss by more than that is not written exactly.
    """

    _MAX_DECIMALS: Final = 20
    """Largest shared decimal count; beyond it each label gets its own significant digits."""

    _decimals: int | None = 0
    """Shared decimal count, or None when each label gets its own significant digits."""
    _tolerance: float = 0.0
    """Largest error, in scaled units, of a label that counts as exact."""

    def set_locs(self, locs: list[float]) -> None:
        """Set the tick locations; then choose the decimals from their scaled values."""
        super().set_locs(locs)
        if len(self._locs) == 0:
            return
        scale = 10.0**self._orderOfMagnitude
        scaled = (np.asarray(self._locs, dtype=np.float64) - self.offset) / scale
        gaps = np.diff(np.unique(scaled))
        if gaps.size:
            resolution = float(np.min(gaps))
        else:
            # One tick: the axis span sets the resolution, as in ScalarFormatter.
            span = 0.0 if self.axis is None else float(np.ptp(self.axis.get_view_interval()))
            resolution = span / scale or max(float(np.max(np.abs(scaled))), 1.0)
        tolerance = 1e-3 * resolution
        decimals = 0
        while (
            decimals <= self._MAX_DECIMALS
            and np.max(np.abs(scaled - np.round(scaled, decimals))) > tolerance
        ):
            decimals += 1
        self._decimals = decimals if decimals <= self._MAX_DECIMALS else None
        self._tolerance = tolerance

    def __call__(self, x: float, pos: int | None = None) -> str:
        """Return the label of the tick ``x`` at the tick index ``pos``."""
        if len(self._locs) == 0:
            return ""
        scaled = (x - self.offset) / 10.0**self._orderOfMagnitude
        tolerance = self._tolerance
        whole = round(scaled)
        if abs(scaled - whole) <= tolerance:
            # A whole number is exact without decimals; a rounded zero has no minus sign.
            return self._text("%1.0f", float(whole) if whole else 0.0)
        if self._decimals is not None:
            return self._text(f"%1.{self._decimals}f", scaled)
        # 17 significant digits write every float64 value exactly, so the loop ends.
        digits = 1
        while digits < 17 and abs(float(f"%.{digits}g" % scaled) - scaled) > tolerance:
            digits += 1
        return self._text(f"%.{digits}g", scaled)

    def _text(self, form: str, value: float) -> str:
        """Write ``value`` with the printf format ``form`` in the locale, minus, and math text."""
        math = self.get_usetex() or self.get_useMathText()
        if self.get_useLocale():
            text = locale.format_string(form, (value,), grouping=True)
            # A bare comma in math text adds a space after it; braces keep it tight.
            text = text.replace(",", "{,}") if math else text
        else:
            text = form % value
        text = self.fix_minus(text)
        return rf"$\mathdefault{{{text}}}$" if math else text


def use_exact_decimal_ticks(figure: Figure | SubFigure, *, use_offset: bool | None = None) -> None:
    """Give every axis of a figure with a plain scalar tick formatter exact tick decimals.

    Each plain :class:`~matplotlib.ticker.ScalarFormatter` becomes an
    :class:`ExactDecimalFormatter` with the same math-text, ``usetex``, and locale settings, so
    the labels of one axis share one decimal count (``0, 0.5, 1``, not ``0.0, 0.5, 1.0``). Other
    formatters stay, including an installed :class:`ExactDecimalFormatter`. A repeated call,
    also outside the style context, therefore changes nothing.

    Parameters
    ----------
    figure : Figure | SubFigure
        Figure whose axes, including twin and three-dimensional axes, get the formatter.
    use_offset : bool | None, default=None
        Offset setting of the new formatters. None keeps the setting of each replaced
        formatter, including a forced numeric offset; False writes full numbers without a
        shared offset.
    """
    for axes in figure.axes:
        for coordinate_axis in (axes.xaxis, axes.yaxis, getattr(axes, "zaxis", None)):
            if coordinate_axis is None:
                continue
            formatter = coordinate_axis.get_major_formatter()
            if type(formatter) is not ScalarFormatter:
                continue
            offset: bool | float = formatter.get_useOffset() if use_offset is None else use_offset
            if use_offset is None and not offset and formatter.offset:
                # ScalarFormatter(useOffset=1000) reports False and keeps 1000 as its offset.
                offset = formatter.offset
            coordinate_axis.set_major_formatter(
                ExactDecimalFormatter(
                    useOffset=offset,
                    useMathText=formatter.get_useMathText(),
                    useLocale=formatter.get_useLocale(),
                    usetex=formatter.get_usetex(),
                )
            )


def request_redraw(graphics_object: Artist | Axes | Figure) -> Artist | Axes | Figure:
    """Request a redraw of the figure that contains the supplied graphics object.

    The request uses ``draw_idle``, so it also works without an interactive display.

    Parameters
    ----------
    graphics_object : matplotlib Artist, Axes, or Figure
        Object whose figure canvas, the drawing surface, should redraw.

    Returns
    -------
    matplotlib Artist, Axes, or Figure
        The unchanged input object. An artist without a figure causes no redraw.

    Raises
    ------
    TypeError
        If ``graphics_object`` is not a Matplotlib artist, axes, or figure.
    """

    if not isinstance(graphics_object, (Artist, Axes, Figure)):
        raise TypeError("graphics_object must be a Matplotlib artist, axes, or figure")
    owner: Figure | SubFigure | None
    if isinstance(graphics_object, Figure):
        owner = graphics_object
    elif isinstance(graphics_object, Axes):
        owner = graphics_object.figure
    else:
        owner = graphics_object.figure
    if owner is not None:
        owner.canvas.draw_idle()
    return graphics_object


def format_figure_text(
    figure: Figure,
    *,
    interpreter: str = "tex",
    text_font_size: float = 10.0,
    axes_font_size: float = 10.0,
    label_font_size: float = 11.0,
    title_font_size: float = 11.0,
    legend_font_size: float = 10.0,
    figure_title_font_size: float = 12.0,
    use_minimum_font_size: bool = True,
) -> Figure:
    """Set the text sizes and the text engine of every existing text object of one figure.

    Each text object gets the size of its category: tick labels, axis labels (also the figure
    axis labels ``supxlabel`` and ``supylabel``), axes titles (centered, left, and right),
    legend entries and titles, and figure titles (``suptitle``). Every other text object gets
    ``text_font_size``. The defaults are the full-width sizes of
    :data:`designoptpy.core.plotting.style.TEXT_SIZE_FACTORS`.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure whose existing text objects are modified.
    interpreter : {"tex", "latex", "none"}, default="tex"
        How the markup of each text is processed. The name follows the choice-name rule of
        :mod:`designoptpy.core.choices`:

        - ``"tex"``: Matplotlib math text draws text between ``$`` signs; other characters
          are literal.
        - ``"latex"``: an external LaTeX installation typesets the whole text (Matplotlib
          ``usetex``). See Notes for its requirements.
        - ``"none"``: every character is literal; ``$`` signs are shown.

        The module docstring compares the two engines.
    text_font_size : float, default=10.0
        Positive size in points of the other text objects.
    axes_font_size : float, default=10.0
        Positive tick-label size in points.
    label_font_size : float, default=11.0
        Positive axis-label size in points.
    title_font_size : float, default=11.0
        Positive axes-title (panel title) size in points.
    legend_font_size : float, default=10.0
        Positive size in points of the legend entries and legend titles.
    figure_title_font_size : float, default=12.0
        Positive figure-title size in points.
    use_minimum_font_size : bool, default=True
        True keeps an existing larger size: each text gets the larger of its stored size and
        its category size.

    Returns
    -------
    matplotlib.figure.Figure
        The same figure.

    Raises
    ------
    TypeError
        If ``interpreter`` is not a string.
    ValueError
        If a font size is not positive and finite, or ``interpreter`` is unsupported.

    Notes
    -----
    Each interpreter sets two switches of every existing text object: the TeX switch
    (``Text.set_usetex``) and the math switch (``Text.set_parse_math``). ``"tex"`` sets
    ``usetex`` off and math on, ``"latex"`` sets both on, and ``"none"`` sets both off. The
    TeX switch is set explicitly, so ``"tex"`` and ``"none"`` also switch off TeX typesetting
    that the Matplotlib setting ``text.usetex`` or an earlier ``"latex"`` call switched on for
    these objects. The function keeps the font family of each text object and changes no
    global Matplotlib setting (``rcParams``). Text created after the call keeps its own
    settings, except that a tick label that Matplotlib creates later for a new tick position
    copies the TeX switch of an existing tick label.

    ``"latex"`` needs the ``latex`` program. Raster output (PNG, JPEG, TIFF, and the frames of
    a GIF or a video) also needs ``dvipng`` 1.6 or later, and PostScript and EPS output also
    need ``dvips`` and Ghostscript 9 or later. The function does not check for them, because
    the programs needed depend on the later output format. When Matplotlib later draws or
    saves the figure, it raises ``RuntimeError`` with the name of a missing program or with
    the LaTeX log of a rejected string. With ``"latex"``, every text must be valid LaTeX:
    outside math mode the characters ``#``, ``$``, ``%``, ``&``, ``_``, ``^``, ``{``, ``}``,
    ``~``, and ``\\`` have their LaTeX meaning, so a label such as ``x_1`` must be written
    ``$x_1$`` or ``x\\_1``.
    """

    sizes = np.asarray(
        [
            text_font_size,
            axes_font_size,
            label_font_size,
            title_font_size,
            legend_font_size,
            figure_title_font_size,
        ]
    )
    if np.any(~np.isfinite(sizes)) or np.any(sizes <= 0):
        raise ValueError("font sizes must be finite and positive")
    normalized_interpreter = parse_choice(interpreter, ("latex", "tex", "none"), name="interpreter")

    def apply(text: Text, size: float) -> None:
        """Give ``text`` its category size and the switches of the interpreter."""
        text.set_fontsize(max(float(text.get_fontsize()), size) if use_minimum_font_size else size)
        text.set_usetex(normalized_interpreter == "latex")
        text.set_parse_math(normalized_interpreter != "none")

    # Each text gets exactly one category size. Applying the general size first would let a
    # larger general size win under the minimum-size policy, for example in legends.
    categorized: list[tuple[Text, float]] = []
    for axes in figure.axes:
        if not use_minimum_font_size:
            axes.tick_params(labelsize=axes_font_size)
        for axis in (axes.xaxis, axes.yaxis, *([axes.zaxis] if hasattr(axes, "zaxis") else [])):
            categorized.extend(
                (label, axes_font_size) for label in axis.get_ticklabels(which="both")
            )
            categorized.append((axis.label, label_font_size))
        # Matplotlib keeps the left and right titles as separate private text objects.
        side_titles = (getattr(axes, "_left_title", None), getattr(axes, "_right_title", None))
        for title in (axes.title, *side_titles):
            if isinstance(title, Text):
                categorized.append((title, title_font_size))
    # Matplotlib has no public accessor for the text objects of the figure labels. Subfigures
    # can nest, so collect every level.
    owners: list[Figure | SubFigure] = [figure]
    for owner in owners:
        owners.extend(owner.subfigs)
    for owner in owners:
        for name, size in (
            ("_suptitle", figure_title_font_size),
            ("_supxlabel", label_font_size),
            ("_supylabel", label_font_size),
        ):
            text = getattr(owner, name, None)
            if isinstance(text, Text):
                categorized.append((text, size))
    # Axes legends and figure-level legends (``figure.legend``) are both legend texts.
    for legend in figure.findobj(match=Legend):
        categorized.extend((text, legend_font_size) for text in legend.get_texts())
        categorized.append((legend.get_title(), legend_font_size))
    category_ids = {id(text) for text, _ in categorized}
    for text in figure.findobj(match=Text):
        if id(text) not in category_ids:
            apply(text, text_font_size)
    for text, size in categorized:
        apply(text, size)
    return figure


def legend_valid(
    axes: Axes,
    handles: Sequence[Artist | None],
    labels: Sequence[str],
    **legend_options: object,
) -> Legend | None:
    """Create the legend of the valid handle and label pairs, or remove a stale legend.

    A pair is valid when its artist is not None, still belongs to a figure, and has a
    nonempty label. After every successful call, the legend of ``axes`` lists exactly the
    valid pairs, or the axes has no legend. Figure legends (``figure.legend``) and the legends
    of other axes do not change.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes.
    handles, labels : sequence
        Equal-length sequences of artists (or None) and of label texts.
    **legend_options : object
        Options forwarded to :meth:`matplotlib.axes.Axes.legend`. They are not used when no
        valid pair remains.

    Returns
    -------
    matplotlib.legend.Legend or None
        Created legend, or None when no valid pair remains.

    Raises
    ------
    ValueError
        If ``handles`` and ``labels`` have different lengths. The axes is then unchanged.

    Notes
    -----
    Matplotlib draws legend keys with its own handle artists, which it creates from the
    original artists when it builds the legend. Removing an original artist therefore does not
    remove its key. An old legend would then claim that an object exists that is no longer
    drawn, so the function removes it.
    """

    if len(handles) != len(labels):
        raise ValueError("handles and labels must have equal lengths")
    pairs = [
        (handle, label)
        for handle, label in zip(handles, labels, strict=True)
        if handle is not None and handle.figure is not None and label
    ]
    if not pairs:
        stale_legend = axes.get_legend()
        if stale_legend is not None:
            stale_legend.remove()
        return None
    options = cast(dict[str, Any], legend_options)
    return axes.legend([pair[0] for pair in pairs], [pair[1] for pair in pairs], **options)


# Physical length units of a figure size or a window position: each accepted spelling (in
# lowercase) maps to the number of units in one inch. 1 in = 2.54 cm = 25.4 mm = 72 pt.
# Pixels have no fixed physical length, so they are handled separately: a figure size in pixels
# counts RASTER_DPI pixels per inch, and a window position counts screen pixels
# (``figure.dpi`` per inch).
_LENGTH_UNITS_PER_INCH: Final[Mapping[str, float]] = MappingProxyType(
    {
        **dict.fromkeys(("inch", "inches", "in"), 1.0),
        **dict.fromkeys(("centimeter", "centimeters", "centimetre", "centimetres", "cm"), 2.54),
        **dict.fromkeys(("millimeter", "millimeters", "millimetre", "millimetres", "mm"), 25.4),
        **dict.fromkeys(("point", "points", "pt"), 72.0),
    }
)
_PIXEL_UNIT_NAMES: Final[frozenset[str]] = frozenset({"pixel", "pixels", "px"})
# Units that are relative to the screen or to the system font, with the reason for rejection.
_SCREEN_RELATIVE_UNITS: Final[Mapping[str, str]] = MappingProxyType(
    {"normalized": "the screen", "characters": "the system font"}
)
_SUPPORTED_LENGTH_UNITS_TEXT: Final = "use inches, centimeters, millimeters, points, or pixels"


def _figure_format(item: object, supported: tuple[str, ...]) -> str:
    """Return the canonical name of one requested figure format.

    Parameters
    ----------
    item : object
        Requested format, such as ``"PNG"`` or ``".png"``. One leading run of dots, as in a
        file suffix, is removed before the name is matched.
    supported : tuple of str
        Canonical format names.

    Returns
    -------
    str
        The element of ``supported`` that ``item`` matches under the choice-name rule of
        :mod:`designoptpy.core.choices`.

    Raises
    ------
    TypeError
        If ``item`` is not a string.
    ValueError
        If ``item`` matches no supported format. The message lists the supported names.
    """
    text = item.lstrip(".") if isinstance(item, str) else item
    return parse_choice(text, supported, name="figure format")


def _units_per_inch(units: str, pixels_per_inch: float) -> float:
    """Return how many of the requested length units make one inch.

    Parameters
    ----------
    units : str
        One accepted spelling of inches, centimeters, millimeters, points, or pixels, matched
        under the choice-name rule of :mod:`designoptpy.core.choices`.
    pixels_per_inch : float
        Positive length of an inch in pixels: :data:`RASTER_DPI` for a size, ``figure.dpi``
        for a window position.

    Returns
    -------
    float
        Positive units per inch: 1 for inches, 2.54 for centimeters, 25.4 for millimeters,
        72 for points, and ``pixels_per_inch`` for pixels.

    Raises
    ------
    ValueError
        If ``units`` is screen-relative (``"normalized"``, ``"characters"``) or unknown. Every
        message contains the word "units".
    """
    unit = parse_choice(
        units,
        (*_LENGTH_UNITS_PER_INCH, *sorted(_PIXEL_UNIT_NAMES), *_SCREEN_RELATIVE_UNITS),
        name="figure-size units",
    )
    if unit in _SCREEN_RELATIVE_UNITS:
        raise ValueError(
            f"figure-size units {unit!r} are relative to {_SCREEN_RELATIVE_UNITS[unit]} "
            f"and are not supported; {_SUPPORTED_LENGTH_UNITS_TEXT}"
        )
    if unit in _PIXEL_UNIT_NAMES:
        return pixels_per_inch
    return _LENGTH_UNITS_PER_INCH[unit]


def set_figure_size(
    figure: Figure,
    size: Sequence[float] | None = None,
    *,
    units: str = "inches",
    position: Sequence[float] | None = None,
) -> Figure:
    """Set a figure's physical size and, when supported, its window position.

    The function checks ``units``, ``size``, and ``position`` before it changes anything, so
    an invalid call leaves the figure unchanged. ``units`` is checked also when ``size`` and
    ``position`` are None; the call then changes nothing.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to resize.
    size : sequence of float or None, default=None
        Two positive finite values: width and height in ``units``. None keeps the current
        size.
    units : str, default="inches"
        Length unit of ``size`` and ``position``, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`:

        - inches: ``"inch"``, ``"inches"``, ``"in"``;
        - centimeters: ``"centimeter(s)"``, ``"centimetre(s)"``, ``"cm"`` (2.54 per inch);
        - millimeters: ``"millimeter(s)"``, ``"millimetre(s)"``, ``"mm"`` (25.4 per inch);
        - points: ``"point"``, ``"points"``, ``"pt"`` (72 per inch);
        - pixels: ``"pixel"``, ``"pixels"``, ``"px"``. A size in pixels counts
          :data:`~designoptpy.core.plotting.style.RASTER_DPI` pixels per inch. It is the pixel
          size of a raster image that :func:`save_figure` writes at its default resolution
          when the shorter side is 600 to 1000 pixels
          (:func:`~designoptpy.core.plotting.style.raster_dpi`). A position in pixels counts
          screen pixels (``figure.dpi`` per inch).

        A point (1/72 inch) is the unit of Matplotlib text sizes, so a size in points
        relates the figure to its text.
    position : sequence of float or None, default=None
        Two finite coordinates in ``units``: the top-left corner of the figure window,
        measured from the top-left corner of the screen. None keeps the window where it is.

    Returns
    -------
    matplotlib.figure.Figure
        The same figure.

    Raises
    ------
    ValueError
        If ``units`` is unsupported or screen-relative (the message names the unit and the
        reason), if ``size`` does not hold two positive finite values, or if ``position`` does
        not hold two finite values.

    Notes
    -----
    The position is applied only when the window of the Matplotlib display backend can move
    (the Qt ``move`` method or the Tk ``wm_geometry`` method). A noninteractive canvas, such
    as the canvas of a saved figure, keeps the size change and ignores the position.

    Screen-relative units (``"normalized"``, a fraction of the screen, and ``"characters"``,
    a multiple of the system font size) are not supported. A saved figure has no screen, and
    Matplotlib exposes no portable screen or system-font metrics.
    """

    units_per_inch = _units_per_inch(units, RASTER_DPI)
    inches: FloatArray | None = None
    if size is not None:
        values = np.asarray(size, dtype=float).reshape(-1)
        if values.size != 2 or np.any(~np.isfinite(values)) or np.any(values <= 0):
            raise ValueError("size must contain two positive finite values")
        inches = values / units_per_inch
    pixels: FloatArray | None = None
    if position is not None:
        location = np.asarray(position, dtype=float).reshape(-1)
        if location.size != 2 or np.any(~np.isfinite(location)):
            raise ValueError("position must contain two finite values")
        pixels = location * (float(figure.dpi) / _units_per_inch(units, float(figure.dpi)))
    if inches is not None:
        figure.set_size_inches(float(inches[0]), float(inches[1]), forward=True)
    if pixels is not None:
        _move_figure_window(figure, pixels)
    return figure


def _move_figure_window(figure: Figure, pixels: FloatArray) -> None:
    """Move the figure window with the Qt ``move`` or Tk ``wm_geometry`` method, if any.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure whose canvas manager may have a window. Without one, nothing changes.
    pixels : numpy.ndarray
        Two finite screen coordinates in pixels: the top-left window corner, measured from
        the top-left screen corner. Each coordinate is rounded to a whole pixel.
    """

    window = getattr(figure.canvas.manager, "window", None)
    if window is not None:
        if hasattr(window, "move"):
            window.move(round(float(pixels[0])), round(float(pixels[1])))
        elif hasattr(window, "wm_geometry"):
            window.wm_geometry(f"+{round(float(pixels[0]))}+{round(float(pixels[1]))}")


def save_figure(
    figure: Figure,
    path: str | Path,
    *,
    formats: Iterable[str] = ("png",),
    dpi: int | None = None,
    transparent: bool = False,
    savefig_options: Mapping[str, object] | None = None,
    pickle_file: bool = True,
    crop: bool = False,
) -> tuple[Path, ...]:
    """Save a figure in one or more formats and as an editable figure file.

    The function writes one file per format: ``path`` with the format suffix. Each image
    shows the whole figure canvas, so a raster image has the figure size times the resolution
    in pixels and the shape of the figure. The output is staged, and the figure is neither
    closed nor changed (see the module docstring).

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to export.
    path : path_like
        Base filename; its existing suffix is replaced for each format.
    formats : iterable of str, default=("png",)
        Format names: any format that the figure canvas can write
        (``figure.canvas.get_supported_filetypes()``), for example Portable Network Graphics
        (``"png"``), Portable Document Format (``"pdf"``), Scalable Vector Graphics
        (``"svg"``), Encapsulated PostScript (``"eps"``), Joint Photographic Experts Group
        (``"jpg"`` or ``"jpeg"``), or Tagged Image File Format (``"tif"`` or ``"tiff"``),
        plus ``"pickle"`` for the editable figure file. The names follow the choice-name rule
        of :mod:`designoptpy.core.choices`; a leading dot, as in a file suffix, is ignored.
    dpi : int or None, default=None
        Resolution of raster images in dots per inch (DPI), positive, used exactly. None uses
        :func:`~designoptpy.core.plotting.style.raster_dpi` of the saved region (the canvas,
        or the tight box when ``crop`` is True). Vector elements do not depend on it;
        rasterized elements inside vector files use it. A vector-only export whose region is
        outside the domain of ``raster_dpi`` uses the figure DPI.
    transparent : bool, default=False
        Whether to save transparent backgrounds.
    savefig_options : mapping or None, default=None
        Extra keyword arguments for :meth:`Figure.savefig`. They override the format, the
        ``dpi``, the transparency, and the bounding box (``"bbox_inches"``).
    pickle_file : bool, default=True
        Whether to add the format ``"pickle"``: the editable figure file
        ``<name>.pickle.gz`` (see the module docstring). False writes it only when
        ``formats`` names ``"pickle"``.
    crop : bool, default=False
        Whether to cut each image to the drawn content plus the margin
        ``rcParams["savefig.pad_inches"]`` (0.1 inch by default), a tight bounding box,
        instead of the whole canvas. A cropped image loses the shape of the figure. It also
        includes artists that reach past the canvas. ``False`` gives the whole canvas also
        when ``rcParams["savefig.bbox"]`` is ``"tight"``; only an explicit
        ``savefig_options["bbox_inches"]`` changes it.

    Returns
    -------
    tuple of pathlib.Path
        Created paths in de-duplicated format order; the editable figure file comes last
        when ``pickle_file`` adds it. A figure file that could not be
        written is not listed.

    Raises
    ------
    TypeError
        If a format name is not a string.
    ValueError
        If a format is unsupported, a destination is invalid, or ``dpi`` is not positive.
    OSError
        If filesystem staging or replacement fails.
    BaseExceptionGroup
        If recovery or temporary-file cleanup also fails.

    Warns
    -----
    UserWarning
        If the figure cannot be pickled. The message starts with "Figure file not written"
        and names the file and the cause, usually a local function in a tick formatter or a
        secondary axis. The other formats are still written.

    Notes
    -----
    The whole canvas is the default because the figure size is a layout decision: a figure
    made with :func:`~designoptpy.core.plotting.style.figure_size` keeps its golden or square
    shape in the saved image, and its pixel size follows from the size and ``dpi`` alone. A
    layout engine, such as the constrained layout of
    :func:`~designoptpy.core.plotting.style.figure_style`, keeps labels and legends inside the
    canvas. A legend wider than the figure, or an artist placed outside it, is cut at the
    canvas edge; ``crop=True`` keeps such artists and removes empty margins instead.
    """
    if dpi is not None and (isinstance(dpi, bool) or not isinstance(dpi, int) or dpi < 1):
        raise ValueError("dpi must be a positive integer or None")
    destination = Path(path)
    format_values = (formats,) if isinstance(formats, str) else tuple(formats)
    # Every format that the canvas can write, and the editable figure file.
    supported = (*figure.canvas.get_supported_filetypes(), "pickle")
    normalized = tuple(dict.fromkeys(_figure_format(item, supported) for item in format_values))
    if pickle_file and "pickle" not in normalized:
        normalized = (*normalized, "pickle")
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure_file = (
        _figure_file_bytes(figure, _figure_file_path(destination))
        if "pickle" in normalized
        else None
    )
    if figure_file is None:
        normalized = tuple(name for name in normalized if name != "pickle")
    created = tuple(
        _figure_file_path(destination) if name == "pickle" else destination.with_suffix(f".{name}")
        for name in normalized
    )
    options = dict(savefig_options or {})
    # A vector-only export can fall back to the figure DPI, which need not be whole.
    saved_dpi: float | None = dpi
    if dpi is None and "dpi" not in options and any(name != "pickle" for name in normalized):
        bbox_inches = cast(
            "Bbox | str | None", options.get("bbox_inches", "tight" if crop else None)
        )
        vector_only = all(name in _VECTOR_FORMATS or name == "pickle" for name in normalized)
        saved_dpi = _default_raster_dpi(figure, bbox_inches, options, vector_only=vector_only)
    with staged_output_files(created) as staged:
        for format_name, temporary in zip(normalized, staged, strict=True):
            if format_name == "pickle" and figure_file is not None:
                temporary.write_bytes(figure_file)
                continue
            merged: dict[str, object] = {
                "format": format_name,
                "dpi": saved_dpi,
                "transparent": transparent,
                "bbox_inches": "tight" if crop else None,
            }
            merged.update(options)
            _savefig(figure, temporary, merged)
    return created


def _default_raster_dpi(
    figure: Figure,
    bbox_inches: Bbox | str | None,
    options: Mapping[str, Any],
    *,
    vector_only: bool = False,
) -> float:
    """Return :func:`~designoptpy.core.plotting.style.raster_dpi` of the region that is saved.

    Text extents depend on the resolution, so a tight box measured at one DPI can differ from
    the box saved at another. Each candidate DPI is checked against the box measured at that
    DPI, and the next candidate comes from that box. A few corrections reach the range; a
    cycle, or a range that no candidate reaches, keeps the candidate nearest to it. A
    vector-only export holds at most rasterized elements: when the first or any later
    measured region is outside the domain of ``raster_dpi``, it gets the figure DPI instead
    of an error.
    """

    def domain_dpi(width: float, height: float) -> int | None:
        try:
            return raster_dpi(width, height)
        except ValueError:
            if vector_only:
                return None
            raise

    dpi = domain_dpi(*_saved_box_inches(figure, bbox_inches, options, figure.dpi))
    if dpi is None:
        return float(figure.dpi)
    if not isinstance(bbox_inches, str):
        return dpi
    smallest, largest = RASTER_SHORT_SIDE
    misses: dict[int, int] = {}
    for _ in range(4):
        width, height = _saved_box_inches(figure, bbox_inches, options, dpi)
        # Agg truncates each side to whole pixels.
        pixels = floor(min(width, height) * dpi)
        misses[dpi] = max(smallest - pixels, pixels - largest, 0)
        if not misses[dpi]:
            return dpi
        following = domain_dpi(width, height)
        if following is None:
            return float(figure.dpi)
        if following == dpi:
            # The box at this DPI already asks for this DPI; a rounding error is left.
            following = dpi + 1 if pixels < smallest else dpi - 1
        if following in misses:
            break
        dpi = following
    return min(misses, key=lambda candidate: misses[candidate])


def _saved_box_inches(
    figure: Figure, bbox_inches: Bbox | str | None, options: Mapping[str, Any], dpi: float
) -> tuple[float, float]:
    """Return the width and height in inches of the region that ``savefig`` writes at ``dpi``.

    A tight box comes from a draw without rendering at ``dpi``; the figure DPI is restored.
    """
    if bbox_inches is None:
        width, height = figure.get_size_inches()
    elif isinstance(bbox_inches, str):
        original = figure.dpi
        try:
            figure.set_dpi(dpi)
            figure.draw_without_rendering()
            box = figure.get_tightbbox(bbox_extra_artists=options.get("bbox_extra_artists"))
        finally:
            figure.set_dpi(original)
        # The padding of savefig: "layout" takes the pads of a constrained layout.
        pad = options.get("pad_inches")
        if pad is None:
            pad = rcParams["savefig.pad_inches"]
        engine = figure.get_layout_engine()
        if pad == "layout" and isinstance(engine, ConstrainedLayoutEngine):
            width_pad, height_pad = engine.get()["w_pad"], engine.get()["h_pad"]
        else:
            width_pad = height_pad = rcParams["savefig.pad_inches"] if pad == "layout" else pad
        width, height = box.padded(width_pad, height_pad).size
    else:
        width, height = bbox_inches.size
    return float(width), float(height)


def _savefig(figure: Figure, path: Path, options: Mapping[str, Any]) -> None:
    """Call :meth:`Figure.savefig` with ``bbox_inches=None`` meaning the whole canvas."""
    # Matplotlib reads bbox_inches=None as rcParams["savefig.bbox"]. The value "standard"
    # makes None the whole canvas also under a global "tight" setting; an explicit bbox_inches
    # of the caller still wins.
    with rc_context({"savefig.bbox": "standard"}):
        figure.savefig(path, **options)


def _figure_file_path(destination: Path) -> Path:
    """Return the path of the editable figure file for a base filename.

    Parameters
    ----------
    destination : pathlib.Path
        Base filename; its existing suffix is replaced.

    Returns
    -------
    pathlib.Path
        ``destination`` with the suffix ``.pickle.gz``.
    """
    return destination.with_suffix(FIGURE_FILE_SUFFIX)


def _figure_file_bytes(figure: Figure, output: Path) -> bytes | None:
    """Return the compressed editable figure file, or warn and return None.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to store.
    output : pathlib.Path
        Destination of the file; only its name is used, in the warning.

    Returns
    -------
    bytes or None
        Gzip-compressed pickle of the record ``{"matplotlib_version": str, "figure":
        Figure}``. None when the figure cannot be pickled.

    Warns
    -----
    UserWarning
        If pickling fails. The message names ``output`` and the error.

    Notes
    -----
    Any serialization error means that the figure cannot be stored. The usual cause is a local
    function, but a third-party artist can raise other errors. The other output formats do not
    depend on this file, so the failure becomes a warning. Compression level 6 is the usual
    gzip tradeoff between file size and time. A fixed gzip modification time (``mtime=0``)
    gives the same bytes for the same figure.
    """
    record = {"matplotlib_version": matplotlib.__version__, "figure": figure}
    try:
        payload = pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as error:
        warnings.warn(
            f"{_FIGURE_FILE_WARNING}: {output.name} (the figure cannot be pickled: "
            f"{type(error).__name__}: {error}). The other formats are saved.",
            UserWarning,
            stacklevel=3,
        )
        return None
    return gzip.compress(payload, compresslevel=6, mtime=0)


def load_figure(path: str | Path) -> Figure:
    """Open an editable figure file as a live figure registered with pyplot.

    The function reads ``<name>.pickle.gz``, which :func:`save_figure` or
    :func:`save_print_figure` writes. The figure becomes the current figure of
    :mod:`matplotlib.pyplot`, so ``plt.show()`` shows it and the mouse rotates its
    three-dimensional axes. Every property can change, for example
    ``figure.axes[0].view_init(elev=20, azim=45)`` or a title, and the figure can be saved
    again. A failed load leaves pyplot as it was: the call closes the figures that it
    registered and restores the previous current figure, also when a warning filter turns
    the version warning into an error.

    Parameters
    ----------
    path : path_like
        Editable figure file.

    Returns
    -------
    matplotlib.figure.Figure
        The stored figure.

    Raises
    ------
    OSError
        If the file cannot be read or is not gzip data.
    pickle.UnpicklingError
        If the content is not a pickle.
    ValueError
        If the file does not hold a figure record of these save functions.

    Warns
    -----
    UserWarning
        If the Matplotlib version stored in the file differs from the installed version.

    Notes
    -----
    Load only files that you made or trust. Loading a pickle can run any code that the file
    asks for, so a file from an unknown source can harm the computer.

    The file stores objects by their import names, so loading needs DesignOptPy and the same
    Matplotlib version. Matplotlib does not support figures pickled by another version; such
    a figure can draw wrongly or fail. The file is not for long-term storage: keep the data
    and the plotting script for that. Event callbacks, such as connected mouse handlers or
    slider widgets, are not stored. An animation is not a figure and is not stored.

    Matplotlib creates some artists, such as the tick labels of three-dimensional axes, each
    time the figure draws, with the Matplotlib settings (rcParams) active then. A reloaded
    DesignOptPy figure therefore draws exactly as saved inside
    ``plt.rc_context(figure_style())``; outside it, such labels take the default font.
    """
    # pyplot is imported here: only the registration needs it, and importing it selects a
    # backend.
    import matplotlib.pyplot as plt

    source = Path(path)
    numbers_before = set(plt.get_fignums())
    # plt.gcf() would create a figure when none is open, so it is called only when one is.
    current_before = plt.gcf() if numbers_before else None
    try:
        with gzip.open(source, "rb") as stream, warnings.catch_warnings():
            # Matplotlib warns about a different version without the file name; the check
            # below gives one warning that names the file and both versions.
            warnings.filterwarnings(
                "ignore",
                message="This figure was saved with matplotlib version",
                category=UserWarning,
            )
            record = pickle.load(stream)  # Trusted files only; see Notes.
        if not isinstance(record, dict) or not isinstance(record.get("figure"), Figure):
            raise ValueError(f"{source.name} does not hold a figure saved by save_figure")
        saved_version = record.get("matplotlib_version")
        if saved_version != matplotlib.__version__:
            warnings.warn(
                f"{source.name} was saved with Matplotlib {saved_version} and is loaded with "
                f"Matplotlib {matplotlib.__version__}; the figure may not draw correctly.",
                UserWarning,
                stacklevel=2,
            )
        figure = cast(Figure, record["figure"])
        plt.figure(figure)
    except BaseException:
        for number in set(plt.get_fignums()) - numbers_before:
            plt.close(number)
        if current_before is not None:
            plt.figure(current_before)
        raise
    return figure


def save_print_figure(
    figure: Figure,
    filename: str | Path,
    *,
    units: str = "centimeters",
    size: Sequence[float] | None = None,
    position: Sequence[float] | None = None,
    color: object = "white",
    paper_type: str = "A4",
    paper_orientation: str = "current",
    print_format: Iterable[str] = ("png",),
    resolution: int | None = None,
    eps_bounding_box: str = "tight",
    figure_options: Mapping[str, object] | None = None,
    pickle_file: bool = True,
    crop: bool = False,
) -> tuple[Path, ...]:
    """Save a figure in one or more formats with physical size, paper, and color controls.

    The function checks the controls before it changes the figure. A successful export keeps
    the new size, color, and ``figure_options`` on the figure; a failed export restores them
    (see Notes). Each image except EPS shows the whole figure canvas, so it has the physical
    size of the figure. The output is staged (see the module docstring).

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure modified and exported.
    filename : path_like
        Base destination filename; each requested format replaces its suffix.
    units : str, default="centimeters"
        Length unit of ``size`` and ``position``, with the spellings of
        :func:`set_figure_size`. It is used and checked only when ``size`` or ``position``
        is given.
    size : sequence of float or None, default=None
        Two positive figure dimensions in ``units``. None keeps the current size.
    position : sequence of float or None, default=None
        Two coordinates in ``units`` of the top-left corner of the figure window, as in
        :func:`set_figure_size`. None keeps the window where it is.
    color : color-like, default="white"
        Figure background color applied before export.
    paper_type : str, default="A4"
        Nonempty paper name of Encapsulated PostScript (EPS) output. It is used only when
        ``paper_orientation`` is not ``"current"``.
    paper_orientation : {"current", "portrait", "landscape"}, default="current"
        Orientation used for EPS output when not ``"current"``. The name follows the
        choice-name rule of :mod:`designoptpy.core.choices`.
    print_format : iterable of str, default=("png",)
        Requested formats: ``"jpg"`` (or ``"jpeg"``), ``"png"``, ``"tif"`` (or ``"tiff"``),
        ``"tif-compressed"`` (or ``"tiff-compressed"``), ``"pdf"``, ``"eps"``, ``"svg"``,
        and ``"pickle"`` (the editable figure file ``<name>.pickle.gz``). The names follow the
        choice-name rule of :mod:`designoptpy.core.choices`; a leading dot, as in a file
        suffix, is ignored.
    resolution : int or None, default=None
        Raster-image dots per inch (DPI), at least 0, used exactly. None uses
        :func:`~designoptpy.core.plotting.style.raster_dpi` of the saved region after the
        export changes (the tight box with ``crop=True``); 0 uses the current figure DPI. A
        vector-only export whose region is outside the domain of ``raster_dpi`` uses the
        figure DPI.
    eps_bounding_box : {"tight", "loose"}, default="tight"
        Bounding box of EPS output: ``"tight"`` cuts it to the drawn content, ``"loose"``
        keeps the whole figure. ``"loose"`` requires EPS output.
    figure_options : mapping or None, default=None
        Properties applied through :meth:`Figure.set` before saving.
    pickle_file : bool, default=True
        Whether to add the format ``"pickle"``, as in :func:`save_figure`. The file stores the
        figure after the size, color, and ``figure_options`` are applied, so a reloaded figure
        has the printed size.
    crop : bool, default=False
        Whether to cut the images other than EPS to the drawn content, as in
        :func:`save_figure`. A cropped image loses the physical size and the shape of the
        figure. As there, ``rcParams["savefig.bbox"]`` does not change the whole canvas of
        ``crop=False`` or of ``eps_bounding_box="loose"``.

    Returns
    -------
    tuple of pathlib.Path
        Created output paths in de-duplicated format order; the editable figure file comes
        last when ``pickle_file`` adds it. A figure file that could not be written is not
        listed.

    Raises
    ------
    TypeError
        If ``paper_orientation``, ``eps_bounding_box``, or a format name is not a string.
    ValueError
        If an option, a format, or a destination is invalid.
    OSError
        If filesystem staging or replacement fails.
    BaseExceptionGroup
        If recovery or temporary-file cleanup also fails.

    Warns
    -----
    UserWarning
        If the figure cannot be pickled, as in :func:`save_figure`. The other formats are
        still written.

    Notes
    -----
    The controls are the ones that the Matplotlib export interface implements: format, DPI,
    bounding box, and EPS paper type and orientation. Matplotlib has no control for the
    renderer, the EPS language level, an EPS preview, the EPS color space, or black-and-white
    EPS output, so this function offers none. For grayscale EPS output, give the artists gray
    colors and request ``"eps"``. Enhanced Metafile (EMF) output is not available.

    Before it changes the figure, the function stores every readable, settable figure
    property and the layout engine with its settings. A failed export restores only the
    changed properties, the resolution before the physical size, because both affect the
    pixel dimensions. The window position is not stored, so a window movement can remain
    after a failed export.
    """

    normalized_orientation = parse_choice(
        paper_orientation, ("current", "portrait", "landscape"), name="paper_orientation"
    )
    if not isinstance(paper_type, str) or not paper_type:
        raise ValueError("paper_type must be nonempty text")
    if resolution is not None and (
        isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 0
    ):
        raise ValueError("resolution must be a nonnegative integer or None")
    normalized_bbox = parse_choice(eps_bounding_box, ("tight", "loose"), name="eps_bounding_box")

    format_aliases = {
        "jpeg": "jpg",
        "tiff": "tif",
        "tiff-compressed": "tif-compressed",
    }
    print_values = (print_format,) if isinstance(print_format, str) else tuple(print_format)
    supported = ("jpg", "png", "tif", "tif-compressed", "pdf", "eps", "svg", "pickle")
    normalized_formats = tuple(
        _figure_format(item, (*supported, *format_aliases)) for item in print_values
    )
    requested = tuple(format_aliases.get(item, item) for item in normalized_formats)
    if not requested:
        raise ValueError("at least one print format is required")
    requested = tuple(dict.fromkeys((*requested, "pickle") if pickle_file else requested))
    if normalized_bbox != "tight" and "eps" not in requested:
        raise ValueError("EPS-specific options require EPS output")
    if not np.all(np.isfinite(to_rgba(cast(Any, color)))):
        raise ValueError("color must contain finite channels")

    destination = Path(filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # None waits for the printed size; see below.
    dpi: float | None = round(figure.dpi) if resolution == 0 else resolution
    # These aliases change size or layout. Their canonical properties are saved instead.
    property_aliases = {
        "figwidth",
        "figheight",
        "constrained_layout",
        "constrained_layout_pads",
        "tight_layout",
    }
    original_properties: dict[str, object] = {}
    for name in ArtistInspector(figure).get_setters():
        getter = getattr(figure, f"get_{name}", None)
        if name not in property_aliases and getter is not None:
            value = getter()
            original_properties[name] = value.copy() if isinstance(value, np.ndarray) else value
    original_layout_engine = figure.get_layout_engine()
    original_layout_settings = (
        None if original_layout_engine is None else original_layout_engine.get().copy()
    )
    figure_file_output = _figure_file_path(destination)
    render_plans: list[tuple[Path, dict[str, object]]] = []
    for requested_format in requested:
        if requested_format == "pickle":
            render_plans.append((figure_file_output, {}))
            continue
        output_format = (
            "tiff" if requested_format in {"tif", "tif-compressed"} else requested_format
        )
        suffix = ".tif" if requested_format in {"tif", "tif-compressed"} else f".{output_format}"
        output = (
            destination.with_name(destination.stem + "-compressed").with_suffix(suffix)
            if requested_format == "tif-compressed"
            else destination.with_suffix(suffix)
        )
        cropped = normalized_bbox == "tight" if output_format == "eps" else crop
        save_options: dict[str, object] = {
            "format": output_format,
            "bbox_inches": "tight" if cropped else None,
        }
        if requested_format == "tif-compressed":
            save_options["pil_kwargs"] = {"compression": "tiff_lzw"}
        if output_format == "eps" and normalized_orientation != "current":
            save_options["orientation"] = normalized_orientation
            # Matplotlib reads lowercase paper names; the choice key lowers ASCII letters.
            save_options["papertype"] = choice_key(paper_type)
        render_plans.append((output, save_options))
    try:
        if size is not None or position is not None:
            set_figure_size(figure, size, units=units, position=position)
        figure.set_facecolor(cast(Any, color))
        if figure_options:
            figure.set(**cast(dict[str, Any], dict(figure_options)))
        # The figure file stores the figure as printed, after the changes above.
        figure_file = (
            _figure_file_bytes(figure, figure_file_output) if "pickle" in requested else None
        )
        if figure_file is None:
            render_plans = [plan for plan in render_plans if plan[0] != figure_file_output]
        created = tuple(output for output, _ in render_plans)
        images = [output for output, _ in render_plans if output != figure_file_output]
        if dpi is None and images:
            # The default follows the printed region, so it waits for the size change above.
            # A cropped raster image takes the tight box, as in save_figure.
            vector_only = all(output.suffix[1:] in _VECTOR_FORMATS for output in images)
            dpi = _default_raster_dpi(
                figure, "tight" if crop else None, {}, vector_only=vector_only
            )
        with staged_output_files(created) as staged:
            for temporary, (output, save_options) in zip(staged, render_plans, strict=True):
                if output == figure_file_output and figure_file is not None:
                    temporary.write_bytes(figure_file)
                    continue
                # bbox_inches=None is the whole canvas also under a global "tight" setting,
                # as in save_figure.
                with rc_context({"savefig.bbox": "standard"}):
                    figure.savefig(temporary, dpi=dpi, **cast(dict[str, Any], save_options))
    except BaseException:
        # Compare at each assignment: restoring one property can change another property.
        property_order = ("dpi", "size_inches", *original_properties)
        for name in dict.fromkeys(property_order):
            if name == "layout_engine":
                continue
            value = original_properties[name]
            if _figure_property_matches(getattr(figure, f"get_{name}")(), value):
                continue
            setter = getattr(figure, f"set_{name}")
            if name == "sketch_params" and value is not None:
                setter(*cast(tuple[float, float, float], value))
            else:
                setter(value)
        # set_layout_engine(None) reads global defaults. Preserve the exact saved engine
        # reference instead, including an explicitly disabled engine under other defaults.
        if figure.get_layout_engine() is not original_layout_engine:
            figure._layout_engine = original_layout_engine  # type: ignore[attr-defined]
        if (
            original_layout_engine is not None
            and original_layout_settings is not None
            and not _figure_property_matches(original_layout_engine.get(), original_layout_settings)
        ):
            original_layout_engine.set(**original_layout_settings)
        raise
    return created


def _figure_property_matches(current: object, saved: object) -> bool:
    """Compare a current figure property with its saved value, including numeric NaN.

    Parameters
    ----------
    current, saved : object
        Values returned by the same figure-property getter before and after export.

    Returns
    -------
    bool
        True for identical objects, equal ordinary values, or equal numeric arrays with
        NaN at the same positions. An unsupported comparison returns false.

    Notes
    -----
    Avoiding unchanged assignments prevents unnecessary property notifications. Numeric NaN
    must compare equal to itself for that purpose, although ordinary numeric equality rejects it.
    """
    if current is saved:
        return True
    if (
        isinstance(current, (float, np.floating))
        and isinstance(saved, (float, np.floating))
        and np.isnan(current)
        and np.isnan(saved)
    ):
        return True
    try:
        if isinstance(current, np.ndarray) and isinstance(saved, np.ndarray):
            return bool(np.array_equal(current, saved, equal_nan=True))
        return bool(current == saved)
    except (TypeError, ValueError):
        return False


def save_gif_video_3d_azimuth_rotation(
    figure: Figure,
    filename: str | Path,
    *,
    axes: Axes3D | None = None,
    initial_azimuth: float | None = None,
    camera_position: Sequence[float] | None = None,
    duration: float = 5.0,
    frames_per_second: float = 30.0,
    elevation: float | None = None,
    save_gif: bool = True,
    gif_options: Mapping[str, object] | Sequence[object] | None = None,
    save_video: bool = True,
    video_writer_profile: str = "Motion JPEG 2000",
    video_writer_options: Mapping[str, object] | Sequence[object] | None = None,
) -> Path | tuple[Path, ...]:
    """Save one full azimuth rotation of a 3-D axes as an animated image, a video, or both.

    The function turns the camera once around the vertical axis at a constant elevation and
    saves the views as an animated Graphics Interchange Format (GIF) file, a video, or both.
    Azimuth is the viewing angle around the vertical axis. Elevation is the viewing angle
    above the horizontal plane. The output is staged (see the module docstring), and the
    caller's view is restored after success or failure.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure containing a 3-D axes.
    filename : path_like
        Base output filename. ``.gif`` and the video suffix replace its suffix. Missing
        parent folders are created.
    axes : Axes3D or None, default=None
        Rotated axes, which must belong to ``figure``. None selects the first 3-D axes of
        ``figure``.
    initial_azimuth : float or None, default=None
        Finite azimuth of the first frame in degrees. None uses the current azimuth.
    camera_position : sequence of float or None, default=None
        Three finite camera coordinates that are not all zero. Its direction sets both
        angles: the azimuth ``atan2(y, x)`` and the elevation ``atan2(z, hypot(x, y))``, in
        degrees. The existing projection is kept; only the direction sets the angles. An
        angle given together with it would have no effect, so it cannot be combined with
        ``initial_azimuth`` or ``elevation``.
    duration : float, default=5.0
        Positive, finite animation length in seconds.
    frames_per_second : float, default=30.0
        Positive, finite frame rate.
    elevation : float or None, default=None
        Finite constant elevation in degrees. None uses the current elevation.
    save_gif, save_video : bool, default=True
        Output types to write; at least one must be True.
    gif_options : mapping, name/value sequence, or None, default=None
        GIF settings, used when ``save_gif`` is true. The accepted keys are:

        - ``"loop"``: integer from 0 to 65535, default 0. It is the count of the looping
          extension; 0 repeats forever, and viewers usually play the animation ``loop + 1``
          times.
        - ``"duration"``: frame delay in milliseconds, finite, positive, and at most 655350
          (65535 hundredths of a second). Default ``round(1000 / frames_per_second)``.
        - ``"comment"``: text or bytes, written once in the file header. An empty comment
          writes no comment block.

        Any other key raises ``ValueError``.
    video_writer_profile : str, default="Motion JPEG 2000"
        Compatibility profile that sets the file suffix and the default codec:
        ``"MPEG-4"`` (``.mp4``, H.264), ``"Motion JPEG AVI"`` (``.avi``, MJPEG),
        ``"Motion JPEG 2000"`` (``.mj2``, JPEG 2000), ``"Uncompressed AVI"`` (``.avi``, raw
        video), or ``"Archival"`` (``.avi``, FFV1). The canonical names are the lowercase
        forms; the name follows the choice-name rule of :mod:`designoptpy.core.choices`.
        Motion JPEG 2000 uses a QuickTime movie (MOV) container with the ``mjp2`` format
        brand; a caller ``extra_args`` follows these encoder options and can override them.
    video_writer_options : mapping, name/value sequence, or None, default=None
        FFmpeg writer controls, used when ``save_video`` is true: ``codec``, ``bitrate``
        (integer, default -1), ``metadata``, ``extra_args``, and ``dpi``. The names are exact.

    Returns
    -------
    pathlib.Path or tuple of pathlib.Path
        One path when one output type is written, otherwise ``(gif_path, video_path)``.

    Raises
    ------
    TypeError
        If output switches or writer options have unsupported types.
    ValueError
        If timing, axes, camera, writer settings, or destinations are invalid, or if
        ``camera_position`` is combined with ``initial_azimuth`` or ``elevation``.
    RuntimeError
        If video was requested but FFmpeg is unavailable.

    Notes
    -----
    The frame count is ``round(duration * frames_per_second)``; a count below 1 raises
    ``ValueError``. Python ``round`` rounds half to even, so ``0.25 * 10 = 2.5`` gives 2
    frames. Frame ``k`` uses azimuth ``start + 360 * k / frame_count`` degrees. The last frame
    therefore stops one step before the start view, and a looping animation does not repeat a
    frame. The view keeps the original roll and vertical axis.

    The GIF writer writes each frame before it captures the next one. Memory therefore does
    not grow with the frame count; a long animation takes a long capture time and makes a
    large file. Every frame is stored whole, with its own palette of at most 256 colors.
    Identical consecutive views stay separate frames, so the file always holds
    ``frame_count`` frames with the requested delay. Tradeoff: the file is larger than one
    that stores each frame as a cropped difference to the previous frame. The file stores the
    delay in whole hundredths of a second, truncated: 33 ms becomes 30 ms, and a delay under
    10 ms becomes 0, which viewers replace with their own default.
    """

    if not save_gif and not save_video:
        raise ValueError("at least one of save_gif and save_video must be true")
    if not isinstance(save_gif, bool) or not isinstance(save_video, bool):
        raise TypeError("save_gif and save_video must be boolean")
    if (
        not np.isfinite(duration)
        or not np.isfinite(frames_per_second)
        or duration <= 0
        or frames_per_second <= 0
    ):
        raise ValueError("duration and frame rate must be positive and finite")
    requested_frames = duration * frames_per_second
    if not np.isfinite(requested_frames):
        raise ValueError("frame count must be finite")
    frame_count = round(requested_frames)
    if frame_count < 1:
        raise ValueError("rounded frame count must be at least one")
    for value, name in ((initial_azimuth, "initial_azimuth"), (elevation, "elevation")):
        if value is not None and not np.isfinite(value):
            raise ValueError(f"{name} must be finite or None")
    if camera_position is not None and (initial_azimuth is not None or elevation is not None):
        raise ValueError("camera_position cannot be combined with initial_azimuth or elevation")
    gif_settings = _option_mapping(gif_options, "gif_options")
    video_options = _option_mapping(video_writer_options, "video_writer_options")
    selected = axes
    if selected is None:
        selected = next((item for item in figure.axes if isinstance(item, Axes3D)), None)
    if selected is None:
        raise ValueError("figure does not contain a 3-D axes")
    if selected.figure is not figure:
        raise ValueError("axes must belong to figure")
    original_elevation, original_azimuth, original_roll = (
        selected.elev,
        selected.azim,
        selected.roll,
    )
    # Matplotlib accepts vertical_axis in view_init but provides no corresponding getter.
    # Preserve the stored selection to restore the original camera view.
    vertical_axis = ("x", "y", "z")[getattr(selected, "_vertical_axis", 2)]
    start_azimuth = original_azimuth if initial_azimuth is None else initial_azimuth
    target_elevation = original_elevation if elevation is None else elevation
    if camera_position is not None:
        camera = np.asarray(camera_position, dtype=float).reshape(-1)
        if camera.size != 3 or np.any(~np.isfinite(camera)) or np.all(camera == 0):
            raise ValueError("camera_position must contain three finite, nonzero coordinates")
        start_azimuth = degrees(atan2(float(camera[1]), float(camera[0])))
        target_elevation = degrees(
            atan2(float(camera[2]), hypot(float(camera[0]), float(camera[1])))
        )

    def update(frame: int) -> tuple[()]:
        """Set the view of zero-based animation frame ``frame``; return no artists.

        The empty tuple suits ``blit=False``: each frame redraws the complete view.
        """
        selected.view_init(
            target_elevation,
            start_azimuth + 360 * frame / frame_count,
            roll=original_roll,
            vertical_axis=vertical_axis,
        )
        return ()

    # The animation module loads only for this export, as Pillow does below.
    from matplotlib.animation import FFMpegWriter, FuncAnimation, writers

    if save_video and not writers.is_available("ffmpeg"):
        raise RuntimeError("video export requires an FFmpeg executable available to Matplotlib")
    if save_gif:
        gif_loop, gif_delay, gif_comment = _gif_settings(gif_settings, frames_per_second)
    if save_video:
        profiles = {
            "mpeg-4": (".mp4", "h264"),
            "motion jpeg avi": (".avi", "mjpeg"),
            "motion jpeg 2000": (".mj2", "jpeg2000"),
            "uncompressed avi": (".avi", "rawvideo"),
            "archival": (".avi", "ffv1"),
        }
        profile = parse_choice(video_writer_profile, profiles, name="video_writer_profile")
        extension, default_codec = profiles[profile]
        codec = str(video_options.pop("codec", default_codec))
        bitrate_value = video_options.pop("bitrate", -1)
        if not isinstance(bitrate_value, (int, np.integer)):
            raise TypeError("video bitrate must be an integer")
        bitrate = int(bitrate_value)
        metadata = cast(dict[str, str] | None, video_options.pop("metadata", None))
        extra_args = cast(list[str] | None, video_options.pop("extra_args", None))
        if profile == "motion jpeg 2000":
            inherited_args = rcParams["animation.ffmpeg_args"] if extra_args is None else extra_args
            extra_args = ["-f", "mov", "-brand", "mjp2", *inherited_args]
        dpi_value = video_options.pop("dpi", None)
        if dpi_value is not None and not isinstance(
            dpi_value, (int, float, np.integer, np.floating)
        ):
            raise TypeError("video dpi must be numeric or None")
        dpi = None if dpi_value is None else float(dpi_value)
        if video_options:
            raise ValueError(f"unsupported video_writer_options: {sorted(video_options)}")
    destination = Path(filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    created = tuple(
        output
        for output, enabled in (
            (destination.with_suffix(".gif"), save_gif),
            (destination.with_suffix(extension) if save_video else destination, save_video),
        )
        if enabled
    )

    def capture(frame: int) -> Image.Image:
        """Draw zero-based frame ``frame`` and return it as a new indexed image.

        An indexed image, Pillow mode "P", stores for each pixel a number into a color
        table (a palette) of at most 256 colors. GIF frames must be indexed images. The
        temporary RGBA copy of the canvas is closed before the return, so only the indexed
        frame stays alive. The caller closes the returned image.
        """
        from PIL import Image

        update(frame)
        figure.canvas.draw()
        canvas = cast(Any, figure.canvas)
        with Image.fromarray(np.asarray(canvas.buffer_rgba()).copy()) as rgba:
            return rgba.convert("P", palette=Image.Palette.ADAPTIVE)

    try:
        with staged_output_files(created) as staged:
            if save_gif:
                _write_gif_frames(
                    staged[0],
                    frame_count,
                    capture,
                    loop=gif_loop,
                    delay=gif_delay,
                    comment=gif_comment,
                )
            if save_video:
                writer = FFMpegWriter(
                    fps=cast(Any, float(frames_per_second)),
                    codec=codec,
                    bitrate=bitrate,
                    metadata=metadata,
                    extra_args=extra_args,
                )
                animation = FuncAnimation(figure, update, frames=frame_count, blit=False)
                animation.save(staged[-1], writer=writer, dpi=dpi)
    finally:
        selected.view_init(
            original_elevation, original_azimuth, roll=original_roll, vertical_axis=vertical_axis
        )
    return created[0] if len(created) == 1 else created


# The looping extension stores its count in 16 bits, and a frame stores its delay in 16 bits
# of hundredths of a second (65535 hundredths = 655350 milliseconds).
_GIF_OPTION_NAMES: Final[frozenset[str]] = frozenset({"loop", "duration", "comment"})
_GIF_MAXIMUM_LOOP_COUNT: Final = 65_535
_GIF_MAXIMUM_DELAY_MILLISECONDS: Final = 655_350


def _gif_settings(
    options: Mapping[str, object], frames_per_second: float
) -> tuple[int, float, str | bytes | None]:
    """Check the GIF options of a rotation export and resolve their defaults.

    Parameters
    ----------
    options : mapping
        GIF options by name. The accepted names are ``"loop"``, ``"duration"``, and
        ``"comment"``.
    frames_per_second : float
        Positive, finite frame rate; it gives the default delay
        ``round(1000 / frames_per_second)`` milliseconds.

    Returns
    -------
    loop : int
        Count of the looping extension, in [0, 65535]; default 0, which repeats forever.
    delay : float
        Resolved frame delay in milliseconds, in (0, 655350].
    comment : str, bytes, or None
        Comment for the file header, or ``None`` when none is given.

    Raises
    ------
    ValueError
        If an option name is not accepted, the loop count is outside [0, 65535], or the
        resolved delay is not finite, positive, and at most 655350 milliseconds. The
        delay check also applies to the default delay of a slow frame rate.
    TypeError
        If the loop count is not an integer, the delay is not a number, or the comment is
        neither text nor bytes. A Boolean is neither an integer nor a number here.

    Notes
    -----
    The writer streams the frames, so options of a whole-animation writer, such as palette
    optimization or frame disposal, would have no effect. They are rejected instead of
    ignored.
    """
    unsupported = set(options) - _GIF_OPTION_NAMES
    if unsupported:
        raise ValueError(f"unsupported gif_options: {sorted(unsupported)}")
    loop = options.get("loop", 0)
    if isinstance(loop, bool) or not isinstance(loop, (int, np.integer)):
        raise TypeError("GIF loop count must be an integer")
    if not 0 <= loop <= _GIF_MAXIMUM_LOOP_COUNT:
        raise ValueError(f"GIF loop count must be between 0 and {_GIF_MAXIMUM_LOOP_COUNT}")
    delay = options.get("duration", round(1000 / frames_per_second))
    if isinstance(delay, bool) or not isinstance(delay, (int, float, np.integer, np.floating)):
        raise TypeError("GIF frame delay must be numeric")
    if not np.isfinite(delay) or not 0 < delay <= _GIF_MAXIMUM_DELAY_MILLISECONDS:
        raise ValueError(
            "GIF delay must be positive, finite, and at most "
            f"{_GIF_MAXIMUM_DELAY_MILLISECONDS} milliseconds"
        )
    comment = options.get("comment")
    if comment is not None and not isinstance(comment, (str, bytes)):
        raise TypeError("GIF comment must be text or bytes")
    return int(loop), float(delay), comment


def _write_gif_frames(
    destination: Path,
    frame_count: int,
    capture: Callable[[int], Image.Image],
    *,
    loop: int,
    delay: float,
    comment: str | bytes | None,
) -> None:
    """Write an animated GIF file one frame at a time.

    The function asks ``capture`` for frame ``k`` only after it has written and closed frame
    ``k - 1``, so at most one captured frame is alive at any time.

    Parameters
    ----------
    destination : pathlib.Path
        File to create or replace.
    frame_count : int
        Positive number of frames.
    capture : callable
        ``capture(k)`` returns frame ``k`` (zero-based) as a new palette ("P" mode) image
        with its own palette of at most 256 colors. Every frame has the size of the first
        frame. The function closes each frame after it writes it.
    loop : int
        Count of the looping extension, from 0 to 65535; 0 repeats forever.
    delay : float
        Positive delay of every frame in milliseconds. The file stores
        ``int(delay / 10)`` hundredths of a second.
    comment : str, bytes, or None
        Comment written once in the header. None or an empty comment writes none.

    Raises
    ------
    ValueError
        If a captured frame is not a palette image.

    Notes
    -----
    A GIF file is a sequence of blocks. The header holds the logical screen size and a global
    color table, here the palette of the first frame. The looping extension follows: the
    "NETSCAPE2.0" application extension, whose count 0 means repeat forever. An optional
    comment extension comes next. Each frame then adds three blocks: a graphic control
    extension with its delay in hundredths of a second, an image descriptor with a local
    color table (the frame's own palette), and the palette indices of its pixels, compressed
    with the Lempel-Ziv-Welch (LZW) method. A one-byte trailer ``;`` ends the file. Each frame
    is one complete group of blocks, so a writer can append frames one at a time. This is
    called streaming.

    Pillow's module-level GIF helpers ``getheader`` and ``getdata`` build the blocks. The
    function never passes ``optimize`` to them: an optimized palette is remapped, and it
    would then no longer match the frame data. Before it writes a frame, the function stores
    the frame's palette as plain RGB values, the format of a GIF color table.
    """
    from PIL import GifImagePlugin

    header_info: dict[str, object] = {"loop": loop}
    if comment is not None:
        header_info["comment"] = comment
    with destination.open("wb") as stream:
        for index in range(frame_count):
            with capture(index) as frame:
                # A GIF color table holds three bytes per color. An adaptive palette of an RGBA
                # image has four, and Pillow 10.1 copies those bytes into the table unchanged,
                # which corrupts every later frame. A plain RGB palette is written correctly by
                # every supported Pillow version. GIF has no partial transparency to keep.
                rgb_palette = frame.getpalette("RGB")
                if frame.mode != "P" or rgb_palette is None:
                    raise ValueError("GIF frames must be palette images")
                frame.putpalette(rgb_palette)
                if index == 0:
                    header, _ = GifImagePlugin.getheader(frame, info=header_info)
                    stream.write(b"".join(header))
                blocks = GifImagePlugin.getdata(
                    frame, (0, 0), duration=delay, include_color_table=True
                )
                stream.write(b"".join(blocks))
        stream.write(b";")


def _option_mapping(
    value: Mapping[str, object] | Sequence[object] | None,
    name: str,
) -> dict[str, object]:
    """Convert a mapping or a name/value sequence to one dictionary.

    Parameters
    ----------
    value : mapping, sequence, or None
        Dictionary-like options, an ordered sequence ``(name1, value1, name2, value2, ...)``,
        or None for no options.
    name : str
        Argument name used in errors.

    Returns
    -------
    dict
        New dictionary of the options. For a sequence, a repeated name keeps its last value.

    Raises
    ------
    ValueError
        If a sequence has an odd length or a name that is not text.
    TypeError
        If ``value`` is text or another type that is neither a mapping nor a sequence.
    """

    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        items = tuple(value)
        if len(items) % 2 or not all(isinstance(item, str) for item in items[::2]):
            raise ValueError(f"{name} must contain name/value pairs")
        return {cast(str, key): option for key, option in zip(items[::2], items[1::2], strict=True)}
    raise TypeError(f"{name} must be a mapping or name/value sequence")
