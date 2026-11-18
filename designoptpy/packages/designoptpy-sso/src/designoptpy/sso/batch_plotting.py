# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Plot batch results for box and component solution spaces.

Cases and metric objects must have the same positional order. Functions return figure collections
without calling ``show``.
Times are shown in a unit that suits the longest duration. Normalized measures and ratios
have no units.
Case ``reference_id`` values select the reference and test cases for comparisons.

The cross-run figures use the shared DesignOptPy style
(:func:`designoptpy.core.plotting.style.figure_style`): the Computer Modern font and the
colorblind-safe Paul Tol "bright" item colors. Case IDs and option names are shown in a
typewriter font, exactly as typed.

Notes
-----
The comparison and sensitivity views are unmanaged ``matplotlib.figure.Figure`` objects.
Pyplot does not register them, so a large batch does not fill the pyplot figure list.
Python frees each one when the caller drops it. They need no closing. The per-run views of
``plot_batch_box_metrics`` and ``plot_batch_component_metrics`` come from
``plot_box_metrics`` and ``plot_component_metrics``, which create pyplot figures for
interactive display. Their ``close_after_saving`` option closes only those per-run figures,
and ``include_run_views=False`` skips them.
"""

from __future__ import annotations

import textwrap
from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from numbers import Real
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import Bbox

from designoptpy.core.plotting.style import (
    ITEM_COLORS,
    NEUTRAL_COLOR,
    PHASE_COLOR,
    TOL_BRIGHT,
    darker_color,
    figure_style,
    is_light_color,
    item_color,
)

from ._component_orchestration import postprocess_components
from ._figure_export import _retain_figure
from .batch import BatchCase
from .box import postprocess_box
from .models import (
    BoxOptimizationResult,
    BoxRunMetrics,
    ComponentOptimizationResult,
    ComponentRunMetrics,
    OptimizationPhase,
)

type BoxMetricsInput = BoxRunMetrics | BoxOptimizationResult
type ComponentMetricsInput = ComponentRunMetrics | ComponentOptimizationResult
type PlotOptions = Mapping[str, Any]


def _box_metrics(value: BoxMetricsInput) -> BoxRunMetrics:
    """Return box metrics directly or postprocess an optimization result.

    Parameters
    ----------
    value : BoxRunMetrics or BoxOptimizationResult
        Precomputed metrics or the optimization trace to postprocess.

    Returns
    -------
    BoxRunMetrics
        The supplied metrics object, or metrics computed from its optimization trace.
    """
    return value if isinstance(value, BoxRunMetrics) else postprocess_box(value)


def _component_metrics(value: ComponentMetricsInput) -> ComponentRunMetrics:
    """Return component metrics directly or postprocess an optimization result.

    Parameters
    ----------
    value : ComponentRunMetrics or ComponentOptimizationResult
        Precomputed metrics or the component trace to postprocess.

    Returns
    -------
    ComponentRunMetrics
        The supplied metrics object, or metrics computed from its optimization trace.
    """
    return value if isinstance(value, ComponentRunMetrics) else postprocess_components(value)


def _plot_options(
    supplied: PlotOptions | None,
    defaults: Mapping[str, object],
) -> dict[str, object]:
    """Resolve supplied per-case plotting options over fixed defaults.

    Parameters
    ----------
    supplied : Mapping[str, object] or None
        Optional caller plotting keywords. None contributes no overrides.
    defaults : Mapping[str, object]
        Baseline plotting keywords.

    Returns
    -------
    dict[str, object]
        New keyword dictionary. Supplied values override defaults with the same key;
        neither input mapping is modified.
    """
    return {**defaults, **({} if supplied is None else supplied)}


def _require_lengths(cases: Sequence[BatchCase], metrics: Sequence[object]) -> None:
    """Require a nonempty, one-to-one case/metric pairing.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases with IDs that are unique without regard to case.
    metrics : Sequence[object]
        Metrics or results, one per case.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If there are no cases, the lengths differ, or two IDs differ only in letter case.
    TypeError
        If an entry of ``cases`` is not a ``BatchCase``.
    """
    if not cases:
        raise ValueError("at least one batch case is required")
    if len(cases) != len(metrics):
        raise ValueError("cases and metrics must have equal length")
    if any(not isinstance(case, BatchCase) for case in cases):
        raise TypeError("cases must contain BatchCase instances")
    if len({case.id.casefold() for case in cases}) != len(cases):
        raise ValueError("cases must have unique IDs")


def _export_component(name: str) -> str:
    """Encode one logical identifier as a portable, distinct filename component.

    A filename component is one name between directory separators.

    Percent-encoding keeps ASCII letters, digits, ``-``, ``_``, and ``~``, and encodes
    every other character, also ``.``, so the name cannot climb directories. A Windows
    reserved device name gets the prefix ``%52``. An encoded name longer than 180 characters
    keeps its first 100 characters and appends a SHA-256 hash of the identifier, so long
    identifiers stay distinct in practice. An empty identifier gives ``%45``. Letter case is
    kept, so identifiers that differ only in case can share one directory on a file system
    that ignores case.

    Parameters
    ----------
    name : str
        Case ID or option name.

    Returns
    -------
    str
        Filename component that is safe on Windows and POSIX file systems.
    """
    encoded = quote(name, safe="-_").replace(".", "%2E")
    if not encoded:
        encoded = "%45"
    reserved = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
    if name.upper() in reserved:
        encoded = "%52" + encoded
    if len(encoded) > 180:
        encoded = "%54" + encoded[:100] + "-" + sha256(name.encode()).hexdigest()
    return encoded


def _preflight_export_paths(cases: Sequence[BatchCase], folder: Path | None) -> None:
    """Check every encoded export directory against the original trusted root.

    The check runs before any figure is created, so a rejected destination leaves no
    partial export.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases whose IDs and option names form the export directories.
    folder : Path | None
        Export root, or ``None`` when nothing is saved.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If an export directory resolves outside ``folder``.
    """
    if folder is None:
        return
    names = tuple(dict.fromkeys(name for case in cases for name in case.options))
    root = folder.resolve()
    targets = [root / _export_component(case.id) for case in cases]
    targets.extend(
        root / "OptionSensitivity" / _export_component(name) / _export_component(case.id)
        for name in names
        for case in cases
    )
    for target in targets:
        if not target.resolve().is_relative_to(root):
            raise ValueError("batch export destination resolves outside save_folder")


def _last(values: np.ndarray, name: str) -> float:
    """Return the last element of a required nonempty metric series.

    Parameters
    ----------
    values : numpy.ndarray
        Metric series.
    name : str
        Series name used in the error message.

    Returns
    -------
    float
        Final value of the series.

    Raises
    ------
    ValueError
        If the series is empty.
    """
    if values.size == 0:
        raise ValueError(f"cannot plot batch results with empty {name}")
    return float(values[-1])


def _same_value(left: object, right: object) -> bool:
    """Compare scalar or array option values, treating aligned NaNs as equal.

    Parameters
    ----------
    left, right : object
        Option values.

    Returns
    -------
    bool
        True when the values have the same shape and elements, NaN matching NaN. Values that
        NumPy cannot compare fall back to ``==``.
    """
    try:
        return bool(np.array_equal(cast(Any, left), cast(Any, right), equal_nan=True))
    except TypeError:
        return left == right


def _numeric_scalar(value: object) -> float | None:
    """Return a finite numeric scalar, or ``None`` when unsupported.

    Parameters
    ----------
    value : object
        Option value.

    Returns
    -------
    float | None
        The value for a finite real number that is not a Boolean; otherwise ``None``.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    result = float(value)
    return result if np.isfinite(result) else None


def _required_numeric(value: object) -> float:
    """Return a finite numeric option value or raise ``TypeError``.

    Parameters
    ----------
    value : object
        Option value.

    Returns
    -------
    float
        The finite real value.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or not a finite real number.
    """
    result = _numeric_scalar(value)
    if result is None:
        raise TypeError("expected a finite real option value")
    return result


# Above this many points per series, a marker per point hides the line: lines lose their
# markers (only the last point keeps one) and get thinner.
_DENSE_POINTS = 40
# Above this many runs, one color per run cannot be told apart: the reference runs keep a
# color, and the other runs become thin grey context lines.
_MANY_RUNS = 6
_LINE_STYLES = ("-", "--", "-.", ":")
_RUN_MARKERS = ("o", "s", "^", "v")
# Default line styles of the box (first) and component (second) runs; runs beyond the four
# item colors take the second style of their family.
_FAMILY_LINE_STYLES = (("-", "-."), ("--", ":"))
# Default markers of the box (first) and component (second) runs, one per run position, so
# runs of one method differ also without color.
_FAMILY_MARKERS = (("s", "D", "P", "X"), ("o", "^", "v", "h"))
# Upper limit of the measure-ratio axis; larger ratios are marked on the top edge.
_RATIO_CAP = 2.0
# Tick steps without 1.5, so measure ticks fall on round values such as 1.0, 1.1, 1.2.
_TICK_STEPS = [1.0, 2.0, 2.5, 5.0, 10.0]
# Boundary line of the consolidation shading.
_PHASE_EDGE_COLOR = "#8c8c8c"
# Marker sizes of equal area: a square, diamond, or triangle of the same nominal size looks
# larger or smaller than a circle.
_MARKER_SIZES = {"o": 6.0, "s": 5.3, "D": 5.0, "^": 6.6, "v": 6.6, "P": 6.0, "X": 6.0, "h": 6.0}
# Dark grey of a reference run in the final-value views: a run that the others are compared
# to, not a good or bad result.
_REFERENCE_RUN_COLOR = "#222222"
_MEASURE_NOTE = r"$V$: measure before trimming, in the units of the design space"
_CONTEXT_COLOR = TOL_BRIGHT["grey"]
# Characters that the Computer Modern text font (cmr10) lacks or draws as another glyph,
# such as an accent, and the dollar sign, which starts mathematical text. Each is drawn as
# mathematical text instead.
_IDENTIFIER_ESCAPES = {
    "_": r"$\_$",
    "{": r"$\{$",
    "}": r"$\}$",
    "~": r"$\sim$",
    "\\": r"$\backslash$",
    "<": r"$<$",
    ">": r"$>$",
    "|": r"$|$",
    '"': r"$''$",
    "^": r"$\hat{\,}$",
    "$": r"\$",
}


def _identifier(text: str) -> str:
    """Return a case ID or option name as figure text that reads exactly as typed.

    The Computer Modern text font (``cmr10``) draws ``_``, ``{``, ``}``, ``~``, ``<``,
    ``>``, ``|``, ``\\``, and ``"`` as other glyphs, and ``$`` starts mathematical text.
    These characters are drawn as mathematical text, which has the right glyphs.

    Parameters
    ----------
    text : str
        Identifier as typed by the caller.

    Returns
    -------
    str
        Text such as ``growth$\\_$rate``. Characters that cannot be printed, such as
        control characters, become ``?``.
    """
    return "".join(
        _IDENTIFIER_ESCAPES.get(character, character) if character.isprintable() else "?"
        for character in text
    )


def _number(value: float) -> str:
    """Return a number with three significant digits as text without ``e`` notation.

    Parameters
    ----------
    value : float
        Number to show.

    Returns
    -------
    str
        Plain text such as ``"0.466"`` for magnitudes from 0.001 to below 10 000 and zero;
        otherwise mathematical text such as ``"$2.37 \\times 10^{-5}$"``. ``"nan"`` for a
        number that is not finite.
    """
    if not np.isfinite(value):
        return "nan"
    if value == 0.0 or 1e-3 <= abs(value) < 1e4:
        return f"{value:#.3g}".rstrip(".")
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"${mantissa} \times 10^{{{int(exponent)}}}$"


def _time_unit(longest: float) -> tuple[float, str]:
    """Return the display factor and unit for durations up to ``longest`` seconds.

    Parameters
    ----------
    longest : float
        Largest duration of the view, in seconds.

    Returns
    -------
    tuple[float, str]
        Factor that converts seconds into the display unit, and the unit: microseconds
        below one millisecond, milliseconds below one second, minutes from two minutes on,
        and seconds otherwise.
    """
    if np.isfinite(longest) and 0.0 < longest < 1e-3:
        return 1e6, r"$\mu$s"
    if np.isfinite(longest) and 0.0 < longest < 1.0:
        return 1000.0, "ms"
    if np.isfinite(longest) and longest >= 120.0:
        return 1.0 / 60.0, "min"
    return 1.0, "s"


def _new_figure(
    rows: int = 1,
    columns: int = 1,
    *,
    size: tuple[float, float] | None = None,
    height_ratios: Sequence[float] | None = None,
    sharex: bool = True,
    sharey: bool = False,
) -> tuple[Figure, list[Axes]]:
    """Create one unmanaged figure with a grid of axes in the DesignOptPy style.

    Call it inside ``matplotlib.pyplot.rc_context(figure_style())``: the figure and its axes
    take the font, sizes, and constrained layout of that context when they are created.

    Parameters
    ----------
    rows, columns : int, default=1
        Grid of axes.
    size : tuple of float or None, default=None
        Figure width and height in inches; ``None`` keeps the 6.4 by 4.8 inch default.
    height_ratios : sequence of float or None, default=None
        Relative row heights from top to bottom; ``None`` gives equal heights.
    sharex, sharey : bool
        Whether the axes share the horizontal or the vertical coordinate.

    Returns
    -------
    tuple of (Figure, list of Axes)
        The figure and its axes in row-major order.

    Notes
    -----
    The figure is a plain ``matplotlib.figure.Figure``: pyplot does not register it, so a
    large batch does not fill the pyplot figure list. It has an Agg canvas, so the legend
    width can be measured before the figure is saved.
    """
    figure = Figure(figsize=size)
    FigureCanvasAgg(figure)
    grid = figure.subplots(
        rows,
        columns,
        sharex=sharex,
        sharey=sharey,
        squeeze=False,
        gridspec_kw=None if height_ratios is None else {"height_ratios": list(height_ratios)},
    )
    axes = [cast(Axes, grid[row, column]) for row in range(rows) for column in range(columns)]
    for axis in axes:
        # Tick labels made after the style context ends copy this font.
        axis.tick_params(labelfontfamily="cmr10")
    return figure, axes


def _legend_above(figure: Figure, handles: Sequence[Artist], notes: Sequence[str] = ()) -> None:
    """Add a legend above the axes and a caption of notes below them.

    Parameters
    ----------
    figure : Figure
        Figure with an Agg canvas (see :func:`_new_figure`).
    handles : sequence of Artist
        Labeled legend handles in display order.
    notes : sequence of str, default=()
        Short explanations, such as the definition of a symbol, one line each.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The legend first takes one row; it loses one column at a time until its drawn width,
    measured with the canvas renderer, fits 97 % of the figure width. Matplotlib fills a
    legend column by column; the entries are reordered (with blank padding) so that they
    read row by row, in the given order; when only the plain column order fits a column
    count, that order is kept. The notes form a caption below the axes, so long
    explanations do not widen the legend.
    """
    for columns in range(len(handles), 0, -1):
        rows = -(-len(handles) // columns)
        row_first: list[Artist] = []
        for column in range(columns):
            for row in range(rows):
                position = row * columns + column
                row_first.append(
                    handles[position]
                    if position < len(handles)
                    else Line2D([], [], linestyle="none", label="")
                )
        # Row order reads best; column order can fit more columns, because each column
        # then holds neighboring entries of similar width.
        fitted = False
        for ordered in (row_first, list(handles)):
            legend = figure.legend(
                handles=ordered,
                labels=[str(handle.get_label()) for handle in ordered],
                loc="outside upper center",
                ncols=columns,
                frameon=False,
                borderpad=0.1,
                columnspacing=1.2,
                handlelength=2.2,
            )
            if columns == 1 or legend.get_window_extent().width <= 0.97 * figure.bbox.width:
                fitted = True
                break
            legend.remove()
        if fitted:
            break
    _caption(figure, notes)


def _caption(figure: Figure, notes: Sequence[str]) -> None:
    """Write short notes as a caption below the axes, or replace an earlier caption.

    Parameters
    ----------
    figure : Figure
        Figure to annotate.
    notes : sequence of str
        Explanations, one per line; long notes wrap at 92 characters, so the caption never
        runs past the figure edges.

    Returns
    -------
    None
        No return value.
    """
    if notes:
        lines = [line for note in notes for line in textwrap.wrap(note, 92)]
        figure.supxlabel("\n".join(lines), fontsize=10.5, color=NEUTRAL_COLOR, linespacing=1.4)


def _grouped_legend(
    figure: Figure, groups: Sequence[Sequence[Artist]], notes: Sequence[str] = ()
) -> None:
    """Add a legend above the axes in which each group of entries fills its own columns.

    Parameters
    ----------
    figure : Figure
        Figure with an Agg canvas (see :func:`_new_figure`).
    groups : sequence of sequence of Artist
        Labeled legend handles grouped by meaning, for example the box runs, the component
        runs, and the other keys. Empty groups are skipped.
    notes : sequence of str, default=()
        Caption lines below the axes.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The legend first tries one row. Each extra row lets every group fill fewer columns,
    until the drawn width fits 97 % of the figure width. A group never shares a column with
    another group, so a reader finds all box runs in one block and all component runs in
    the next.
    """
    used = [list(group) for group in groups if group]
    tallest = max((len(group) for group in used), default=0)
    for rows in range(1, tallest + 1):
        ordered: list[Artist] = []
        for group in used:
            span = -(-len(group) // rows)
            ordered.extend(group)
            ordered.extend(
                Line2D([], [], linestyle="none", label="") for _ in range(span * rows - len(group))
            )
        columns = sum(-(-len(group) // rows) for group in used)
        legend = figure.legend(
            handles=ordered,
            labels=[str(handle.get_label()) for handle in ordered],
            loc="outside upper center",
            ncols=columns,
            frameon=False,
            borderpad=0.1,
            columnspacing=1.2,
            handlelength=2.2,
        )
        if rows == tallest or legend.get_window_extent().width <= 0.97 * figure.bbox.width:
            break
        legend.remove()
    _caption(figure, notes)


def _fraction_axis(axis: Axes, which: str = "y") -> None:
    """Fix a purity axis to ``[0, 1.05]`` with ticks at 0, 0.5, and 1.

    Parameters
    ----------
    axis : Axes
        Axes whose horizontal (``"x"``) or vertical (``"y"``) coordinate is a fraction.
    which : str, default="y"
        Coordinate to fix.

    Returns
    -------
    None
        No return value.
    """
    if which == "x":
        axis.set_xlim(0.0, 1.05)
        axis.set_xticks((0.0, 0.5, 1.0))
    else:
        axis.set_ylim(0.0, 1.05)
        axis.set_yticks((0.0, 0.5, 1.0))


def _log_if_wide(axis: Axes, values: Sequence[np.ndarray], which: str = "y") -> None:
    """Use a logarithmic scale for positive values that span more than two decades.

    Parameters
    ----------
    axis : Axes
        Axes of the values.
    values : sequence of numpy.ndarray
        Plotted series.
    which : str, default="y"
        Coordinate of the values: ``"x"`` or ``"y"``.

    Returns
    -------
    None
        No return value.
    """
    finite = [np.asarray(item, dtype=float) for item in values]
    finite = [item[np.isfinite(item)] for item in finite]
    joined = np.concatenate(finite) if finite else np.empty(0)
    if joined.size and float(joined.min()) > 0.0 and joined.max() / joined.min() > 100.0:
        (axis.set_xscale if which == "x" else axis.set_yscale)("log")


def _last_values(series: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Return the last finite value of each series, for the scale choice of a history view.

    A run often starts from a tiny box, so its first measures are orders of magnitude
    smaller than the rest. The scale of a cross-run history therefore follows the values
    that the runs reach, not the values they start from.

    Parameters
    ----------
    series : sequence of numpy.ndarray
        One plotted series per run.

    Returns
    -------
    list of numpy.ndarray
        One array per series that holds its last finite value, or nothing without one.
    """
    output: list[np.ndarray] = []
    for item in series:
        values = np.asarray(item, dtype=float)
        output.append(values[np.isfinite(values)][-1:])
    return output


def _reference_indices(cases: Sequence[BatchCase]) -> list[int]:
    """Return the positions of the cases that another case (or itself) names as reference.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases.

    Returns
    -------
    list[int]
        Positions in case order.
    """
    named = {case.reference_id.casefold() for case in cases if case.reference_id}
    return [index for index, case in enumerate(cases) if case.id.casefold() in named]


def _minimum_span(axis: Axes, values: Sequence[float], which: str = "y") -> None:
    """Widen a linear axis so that it spans at least 10 % of the values' magnitude.

    Without this, a 2 % difference between runs fills the whole axis and looks large.

    Parameters
    ----------
    axis : Axes
        Axes with a linear scale on ``which``.
    values : sequence of float
        Plotted values.
    which : str, default="y"
        Coordinate of the values: ``"x"`` or ``"y"``.

    Returns
    -------
    None
        No return value.
    """
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return
    scale_name = axis.get_xscale() if which == "x" else axis.get_yscale()
    if scale_name != "linear":
        return
    low, high = axis.get_xlim() if which == "x" else axis.get_ylim()
    center = 0.5 * (float(finite.min()) + float(finite.max()))
    span = 0.10 * max(abs(center), float(np.abs(finite).max()))
    if span <= 0.0 or high - low >= span:
        return
    limits = (center - 0.5 * span, center + 0.5 * span)
    (axis.set_xlim if which == "x" else axis.set_ylim)(*limits)


def _label_points(
    axis: Axes,
    x: Sequence[float],
    y: Sequence[float],
    texts: Sequence[str],
    obstacles: Sequence[tuple[float, float]] = (),
    lines: Sequence[tuple[float, float]] = (),
    below: Sequence[bool] = (),
    alone: int = 0,
) -> bool:
    """Write a label next to each point, or group of coincident points, without collisions.

    Call it after the figure layout is final (after the legend and a draw), because the
    collision checks use display positions.

    Parameters
    ----------
    axis : Axes
        Axes with final limits and position, in a figure with an Agg canvas.
    x, y : sequence of float
        Point coordinates, in priority order.
    texts : sequence of str
        One label per point.
    obstacles : sequence of (float, float), default=()
        Further marked points, such as a box run, that no label may cover.
    lines : sequence of (float, float), default=()
        Points sampled densely along drawn lines, such as a front, that no label may cover.
    below : sequence of bool, default=()
        For each point, whether its last sample purity is below 1. In a merged label, such
        a name gets a degree sign, because its open marker can hide under a filled one.
    alone : int, default=0
        Number of leading points, such as the reference runs, that keep a label of their
        own and never merge with neighbors.

    Returns
    -------
    bool
        Whether a placed label marks a name with a degree sign.

    Notes
    -----
    Points whose markers overlap share one label, such as ``g0.2, g0.25``, with two names
    per line, ordered from the highest point to the lowest. A label first tries
    the positions beside its point, then above, below, and the diagonals, then farther
    positions with a thin leader line. It keeps the first position whose box stays inside
    the axes, covers no marker, overlaps no earlier label, and lies closer to its own point
    than to any other point, so a reader cannot attach it to a neighbor. A label without such
    a position is left out; the final-value view names every run. Labels do not take part in
    the constrained layout, so they cannot move the axes.
    """
    dpi = cast(Figure, axis.get_figure(root=True)).dpi
    frame = axis.get_window_extent()
    points = axis.transData.transform(np.column_stack((x, y)))
    extra = (
        axis.transData.transform(np.asarray(obstacles, dtype=float))
        if len(obstacles)
        else np.empty((0, 2))
    )
    every_point = np.vstack((points, extra))
    radius = 4.0 * dpi / 72.0
    line_points = (
        axis.transData.transform(np.asarray(lines, dtype=float)) if len(lines) else np.empty((0, 2))
    )
    # Points whose markers overlap (closer than one marker diameter, chained) share one
    # label, in priority order; a reader cannot tell such points apart anyway.
    diameter = 6.0 * dpi / 72.0
    groups: list[list[int]] = []
    for index in range(len(texts)):
        touching = [
            group
            for group in groups
            if index >= alone
            and group[0] >= alone
            and any(
                float(np.hypot(*(points[member] - points[index]))) < diameter for member in group
            )
        ]
        merged = [member for group in touching for member in group] + [index]
        groups = [group for group in groups if group not in touching]
        groups.append(sorted(merged))
    groups.sort(key=lambda group: group[0])
    near = (
        (7.0, 0.0, "left", "center"),
        (-7.0, 0.0, "right", "center"),
        (0.0, 7.0, "center", "bottom"),
        (0.0, -7.0, "center", "top"),
        (6.0, 5.0, "left", "bottom"),
        (6.0, -5.0, "left", "top"),
        (-6.0, 5.0, "right", "bottom"),
        (-6.0, -5.0, "right", "top"),
    )
    far = tuple(
        (reach * step_x, reach * step_y, horizontal, vertical)
        for reach in (18.0, 30.0, 45.0, 60.0)
        for step_x, step_y, horizontal, vertical in (
            (1.0, 0.0, "left", "center"),
            (-1.0, 0.0, "right", "center"),
            (0.7, 0.7, "left", "bottom"),
            (-0.7, 0.7, "right", "bottom"),
            (0.7, -0.7, "left", "top"),
            (-0.7, -0.7, "right", "top"),
            (0.0, 1.0, "center", "bottom"),
            (0.0, -1.0, "center", "top"),
        )
    )
    placed: list[Bbox] = []
    leaders: list[tuple[np.ndarray, np.ndarray]] = []
    marked = False
    for group in groups:
        anchor = points[group]
        # Two names per line keep a merged label narrow enough to fit beside its points.
        ranked = sorted(group, key=lambda index: -float(y[index]))
        names = [
            texts[index] + (r"$^{\circ}$" if len(group) > 1 and len(below) and below[index] else "")
            for index in ranked
        ]
        text = ",\n".join(", ".join(names[start : start + 2]) for start in range(0, len(names), 2))
        others = np.asarray(
            [point for position, point in enumerate(every_point) if position not in group]
        ).reshape(-1, 2)
        for offset_x, offset_y, horizontal, vertical in (*near, *far):
            leader = abs(offset_x) > 10.0 or abs(offset_y) > 10.0
            label = axis.annotate(
                text,
                xy=(x[group[0]], y[group[0]]),
                xytext=(offset_x, offset_y),
                textcoords="offset points",
                ha=horizontal,
                va=vertical,
                fontsize=9.5,
                color="#222222",
                zorder=5,
                path_effects=[patheffects.withStroke(linewidth=2.0, foreground="white")],
                arrowprops=(
                    {"arrowstyle": "-", "color": "#777777", "linewidth": 0.6, "shrinkB": 3.0}
                    if leader
                    else None
                ),
            )
            label.set_in_layout(False)
            # The text box alone: the extent of an annotation also covers its leader line.
            # Measuring the whole annotation first places its text at the offset.
            label.get_window_extent()
            box = Text.get_window_extent(label)
            # Distance from the label box to a point: zero inside, else to the nearest edge.
            gap_x = np.maximum(np.maximum(box.x0 - others[:, 0], others[:, 0] - box.x1), 0.0)
            gap_y = np.maximum(np.maximum(box.y0 - others[:, 1], others[:, 1] - box.y1), 0.0)
            to_others = np.hypot(gap_x, gap_y)
            own_x = np.maximum(np.maximum(box.x0 - anchor[:, 0], anchor[:, 0] - box.x1), 0.0)
            own_y = np.maximum(np.maximum(box.y0 - anchor[:, 1], anchor[:, 1] - box.y1), 0.0)
            to_own = float(np.hypot(own_x, own_y).min())
            inside = (
                box.x0 >= frame.x0
                and box.x1 <= frame.x1
                and box.y0 >= frame.y0
                and box.y1 <= frame.y1
            )
            clear = not others.size or (
                float(to_others.min()) > radius and (leader or float(to_others.min()) > to_own)
            )
            center = np.array([0.5 * (box.x0 + box.x1), 0.5 * (box.y0 + box.y1)])
            if clear and not leader and others.size:
                # A long label beside its point could still be read as belonging to a
                # neighbor: its center must also lie nearer its own point.
                own_center = float(np.hypot(*(anchor - center).T).min())
                clear = own_center < float(np.hypot(*(others - center).T).min())
            if leader and clear:
                # The leader runs from the point to the label; it must cross no other label,
                # no other leader, and pass no other marker, or it would seem to point there.
                start = anchor[0]
                clear = not any(
                    _segments_cross(start, center, other_start, other_end)
                    for other_start, other_end in leaders
                )
                path = start + np.linspace(0.15, 0.85, 8)[:, None] * (center - start)
                crosses = any(other.contains(*sample) for other in placed for sample in path)
                passes = others.size > 0 and bool(
                    np.any(
                        np.hypot(
                            path[:, None, 0] - others[None, :, 0],
                            path[:, None, 1] - others[None, :, 1],
                        )
                        < radius
                    )
                )
                clear = clear and not (crosses or passes)
            if line_points.size and clear:
                # A label on a drawn line would hide it.
                clear = not bool(
                    np.any(
                        (line_points[:, 0] > box.x0 - 1.0)
                        & (line_points[:, 0] < box.x1 + 1.0)
                        & (line_points[:, 1] > box.y0 - 1.0)
                        & (line_points[:, 1] < box.y1 + 1.0)
                    )
                )
            if clear and leaders:
                # An earlier leader must not run through this label.
                fractions = np.linspace(0.0, 1.0, 12)[:, None]
                padded = box.padded(2.0)
                clear = not any(
                    padded.contains(*(start + fraction * (end - start)))
                    for start, end in leaders
                    for fraction in fractions
                )
            # A gap of 3 pixels keeps separate labels from reading as one.
            if (
                inside
                and clear
                and not any(box.overlaps(other.expanded(1.0, 1.0).padded(3.0)) for other in placed)
            ):
                placed.append(box)
                if leader:
                    leaders.append((anchor[0], center))
                marked |= len(group) > 1 and any(len(below) and below[index] for index in group)
                break
            label.remove()
    return marked


def _segments_cross(
    first_start: np.ndarray,
    first_end: np.ndarray,
    second_start: np.ndarray,
    second_end: np.ndarray,
) -> bool:
    """Return whether two line segments cross.

    Parameters
    ----------
    first_start, first_end, second_start, second_end : numpy.ndarray
        End points of the two segments, in display coordinates.

    Returns
    -------
    bool
        True when each segment has its end points on opposite sides of the other segment's
        line (the orientation test); touching or collinear segments do not count.
    """

    def side(origin: np.ndarray, target: np.ndarray, point: np.ndarray) -> float:
        """Return the signed area that tells on which side of a line a point lies.

        Parameters
        ----------
        origin, target : numpy.ndarray
            Two points of the line.
        point : numpy.ndarray
            Point to test.

        Returns
        -------
        float
            Positive on the left of ``origin -> target``, negative on the right, 0 on it.
        """
        return float(
            (target[0] - origin[0]) * (point[1] - origin[1])
            - (target[1] - origin[1]) * (point[0] - origin[0])
        )

    return (
        side(first_start, first_end, second_start) * side(first_start, first_end, second_end) < 0.0
        and side(second_start, second_end, first_start) * side(second_start, second_end, first_end)
        < 0.0
    )


def _history_styles(
    cases: Sequence[BatchCase], points: Sequence[int], overrides: PlotOptions
) -> tuple[list[dict[str, Any]], list[Artist]]:
    """Return the line settings of each run in the cross-run history views, and the legend.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases in plotting order.
    points : Sequence[int]
        Number of recorded iterations of each run.
    overrides : PlotOptions
        Caller's line settings, such as ``collated_options``; they take precedence over the
        defaults of every run and of its legend key.

    Returns
    -------
    tuple of (list of dict, list of Artist)
        Line settings per run, and the legend handles of the runs.

    Notes
    -----
    Reference runs are dark grey lines with diamonds, as in the final-value views. Up to
    ``_MANY_RUNS`` runs, each other run has its own item color, line style, and marker, so
    runs differ also in grayscale. With more runs, colors can no longer be matched to runs.
    Then only the reference runs stay dark and thick; the other runs become thin light-grey
    context lines that show the spread of the batch. The final-value and
    cost views name every run. Every run marks its last point, so a reader sees where each
    run stopped. Reference runs are drawn above the other runs.
    """
    references = set(_reference_indices(cases))
    many = len(cases) > _MANY_RUNS
    styles: list[dict[str, Any]] = []
    handles: list[Artist] = []
    position = 0
    for index, (case, count) in enumerate(zip(cases, points, strict=True)):
        dense = count > _DENSE_POINTS
        if many and index not in references:
            style: dict[str, Any] = {
                "color": _CONTEXT_COLOR,
                "linewidth": 0.8,
                "marker": "o",
                "markersize": 2.5,
                "markevery": [-1],
                "zorder": 1.5,
                "label": "_nolegend_",
            }
        else:
            reference = index in references
            if reference:
                # A reference run is the baseline of the others: dark grey with a diamond,
                # as in the final-value views, not an item color.
                color, marker, line_style = _REFERENCE_RUN_COLOR, "D", "-"
            else:
                color = item_color(position)
                marker = _RUN_MARKERS[position % len(_RUN_MARKERS)]
                line_style = _LINE_STYLES[position % len(_LINE_STYLES)]
                position += 1
            suffix = " (reference)" if reference else ""
            style = {
                "color": color,
                "linestyle": line_style,
                "linewidth": 1.2 if dense else 1.7,
                "marker": marker,
                "markersize": _MARKER_SIZES[marker] * (1.15 if dense else 0.8),
                "markevery": [-1] if dense else None,
                "markeredgecolor": darker_color(color, 0.6) if is_light_color(color) else color,
                "zorder": 4.0 if reference else 3.0,
                "label": _identifier(case.id) + suffix,
            }
            handles.append(Line2D([], [], **{**style, **overrides, "markevery": None}))
        styles.append({**style, **overrides})
    if many:
        others = len(cases) - len(references)
        handles.append(
            Line2D(
                [],
                [],
                **{
                    "color": _CONTEXT_COLOR,
                    "linewidth": 0.8,
                    "marker": "o",
                    "markersize": 2.5,
                    **overrides,
                    "markevery": None,
                    "label": f"other runs ({others})",
                },
            )
        )
    return styles, handles


def _box_run_style(points: int) -> dict[str, Any]:
    """Return the line settings of the box run in the component batch views.

    Parameters
    ----------
    points : int
        Number of recorded iterations of the box run.

    Returns
    -------
    dict[str, Any]
        Neutral dotted line with a square on the last point: the box run is a reference
        for the component runs.
    """
    return {
        "color": NEUTRAL_COLOR,
        "linestyle": ":",
        "linewidth": 1.1 if points > _DENSE_POINTS else 1.6,
        "marker": "s",
        "markersize": 4.5,
        "markevery": [-1],
        "zorder": 2.5,
        "label": "box run",
    }


def _sensitivity_figures(
    cases: Sequence[BatchCase],
    metrics: Sequence[BoxRunMetrics],
    measure: Callable[[BoxRunMetrics], float],
    measure_label: str,
    *,
    notes: Sequence[str],
    measure_reference: tuple[float, str] | None,
    save_folder: Path | None,
    save_options: PlotOptions,
    all_options: PlotOptions,
    individual_options: PlotOptions,
) -> list[Figure]:
    """Create one unmanaged option-sensitivity figure per reference case and numeric option.

    Each figure has three stacked panels that share the option value as horizontal
    coordinate: the last measure, the total evaluations, and the last sample purity of each
    run. Small grey dots show every run of the reference group with a numeric value of
    the option (the ``All`` selection); these runs may also change other options. Blue
    points joined by a line show the runs that differ from the reference in this option
    alone (the ``Individual`` selection). They show the effect of one option without the
    effects of the others. A dark diamond marks the reference run. As in every batch view,
    an open marker means a last sample purity below 1; the purity value is written under
    its point. A ``measure_reference`` line is named at its right end.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases; ``reference_id`` links a derived case to its reference.
    metrics : Sequence[BoxRunMetrics]
        Metrics aligned with ``cases``.
    measure : Callable[[BoxRunMetrics], float]
        Final measure of one run.
    measure_label : str
        Axis label of the measure.
    notes : Sequence[str]
        Caption lines, for example the definition of a normalization.
    measure_reference : tuple of (float, str) or None
        Value and legend label of a dotted reference line in the measure panel, or ``None``.
    save_folder : Path | None
        Export root, or ``None``.
    save_options : PlotOptions
        Save options, as in :func:`designoptpy.sso._figure_export._retain_figure`.
    all_options, individual_options : PlotOptions
        Line properties that override the ``All`` and ``Individual`` series.

    Returns
    -------
    list[Figure]
        Unmanaged figures in creation order.

    Raises
    ------
    ValueError
        If a required metric series is empty or a save fails a check.
    """
    figures: list[Figure] = []
    option_names = tuple(dict.fromkeys(name for case in cases for name in case.options))
    by_id = {case.id.casefold(): index for index, case in enumerate(cases)}
    reference_ids = tuple(dict.fromkeys(case.reference_id.casefold() for case in cases))
    for reference_id in reference_ids:
        reference_index = by_id.get(reference_id)
        if reference_index is None:
            continue
        reference = cases[reference_index]
        derived = [
            index
            for index, case in enumerate(cases)
            if case.reference_id.casefold() == reference_id and index != reference_index
        ]
        # The option names in which each derived case differs from the reference, by
        # presence or by value. A case varies one option alone when no other name is here.
        differences = {
            index: {
                name
                for name in option_names
                if (name in cases[index].options) != (name in reference.options)
                or not _same_value(cases[index].options.get(name), reference.options.get(name))
            }
            for index in derived
        }
        for option_name in option_names:
            reference_value = _numeric_scalar(reference.options.get(option_name))
            if reference_value is None:
                continue
            related = [
                index
                for index in (reference_index, *derived)
                if _numeric_scalar(cases[index].options.get(option_name)) is not None
            ]
            related.sort(key=lambda index: _required_numeric(cases[index].options[option_name]))
            individual = [reference_index]
            individual.extend(
                index
                for index in derived
                if not _same_value(
                    cases[index].options.get(option_name),
                    reference.options.get(option_name),
                )
                and differences[index] <= {option_name}
                and _numeric_scalar(cases[index].options.get(option_name)) is not None
            )
            individual.sort(key=lambda index: _required_numeric(cases[index].options[option_name]))

            def values(selected: Sequence[int], name: str) -> tuple[np.ndarray, ...]:
                """Return the option values and the three final metrics of selected runs.

                Parameters
                ----------
                selected : sequence of int
                    Case positions.
                name : str
                    Option name.

                Returns
                -------
                tuple of numpy.ndarray
                    Option values, last measures, total evaluations, and last purities.
                """
                return (
                    np.asarray(
                        [_required_numeric(cases[index].options[name]) for index in selected]
                    ),
                    np.asarray([measure(metrics[index]) for index in selected]),
                    np.asarray(
                        [
                            _last(metrics[index].cumulative_evaluations, "evaluations")
                            for index in selected
                        ]
                    ),
                    np.asarray([_last(metrics[index].purity, "purity") for index in selected]),
                )

            all_values = values(related, option_name)
            individual_values = values(individual, option_name)
            reference_values = values([reference_index], option_name)
            figure, axes = _new_figure(3, size=(6.4, 6.8), height_ratios=(1.5, 1.0, 0.8))
            figures.append(figure)
            # Context runs are small grey dots: an open marker means a last sample purity
            # below 1 in every batch view.
            all_style: dict[str, Any] = {
                "linestyle": "none",
                "marker": "o",
                "markersize": 4.5,
                "color": _CONTEXT_COLOR,
                "markeredgecolor": "#888888",
                "markeredgewidth": 0.6,
                "zorder": 2.0,
                **all_options,
            }
            individual_style: dict[str, Any] = {
                "linestyle": "-",
                "linewidth": 1.4,
                "marker": "o",
                "markersize": 5.5,
                "color": item_color(0),
                "zorder": 3.0,
                **individual_options,
            }
            reference_style: dict[str, Any] = {
                "linestyle": "none",
                "marker": "D",
                "markersize": 6.0,
                "color": _REFERENCE_RUN_COLOR,
                "zorder": 3.5,
            }
            ylabels = (measure_label, "total\nevaluations", "last sample\npurity")
            below = individual_values[3] < 1.0
            context_below = all_values[3] < 1.0
            for row, (axis, ylabel) in enumerate(zip(axes, ylabels, strict=True)):
                axis.plot(all_values[0], all_values[row + 1], **all_style)
                if np.any(context_below):
                    axis.plot(
                        all_values[0][context_below],
                        all_values[row + 1][context_below],
                        **{**all_style, "markerfacecolor": "white", "zorder": 2.1},
                    )
                axis.plot(individual_values[0], individual_values[row + 1], **individual_style)
                if np.any(below):
                    # Runs below purity 1 get an open marker over the filled one.
                    axis.plot(
                        individual_values[0][below],
                        individual_values[row + 1][below],
                        linestyle="none",
                        marker="o",
                        markersize=individual_style["markersize"],
                        markerfacecolor="white",
                        markeredgecolor=individual_style["color"],
                        markeredgewidth=1.2,
                        zorder=3.2,
                    )
                axis.plot(
                    reference_values[0],
                    reference_values[row + 1],
                    **{
                        **reference_style,
                        "markerfacecolor": "white"
                        if reference_values[3][0] < 1.0
                        else _REFERENCE_RUN_COLOR,
                        "markeredgewidth": 1.2,
                    },
                )
                axis.set_ylabel(ylabel)
            if measure_reference is not None:
                axes[0].axhline(
                    measure_reference[0], color=NEUTRAL_COLOR, linestyle=":", linewidth=1.0
                )
            axes[0].margins(y=0.15)
            _minimum_span(
                axes[0],
                [
                    *all_values[1],
                    *(() if measure_reference is None else (measure_reference[0],)),
                ],
            )
            axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5, steps=_TICK_STEPS))
            if measure_reference is not None:
                # The reference line is named where it ends, not in the legend.
                axes[0].annotate(
                    measure_reference[1],
                    xy=(1.0, measure_reference[0]),
                    xycoords=("axes fraction", "data"),
                    xytext=(-3.0, 3.0),
                    textcoords="offset points",
                    ha="right",
                    va="bottom",
                    fontsize=10.0,
                    color=NEUTRAL_COLOR,
                    path_effects=[patheffects.withStroke(linewidth=2.0, foreground="white")],
                )
            axes[1].set_ylim(0.0, 1.15 * max(float(np.nanmax(all_values[2])), 1.0))
            axes[1].yaxis.set_major_locator(MaxNLocator(nbins=4, steps=_TICK_STEPS, integer=True))
            _fraction_axis(axes[2])
            _log_if_wide(axes[2], [all_values[0]], "x")
            axes[2].margins(x=0.06)
            axes[2].set_xlabel(f"option {_identifier(option_name)}")
            tested = np.unique(all_values[0])
            spread = float(np.ptp(tested)) if tested.size > 1 else 0.0
            if (
                1 < tested.size <= 8
                and axes[2].get_xscale() == "linear"
                and float(np.diff(tested).min()) >= 0.08 * spread
            ):
                # Ticks at the tested values only, when they are far enough apart to read:
                # no tick then suggests an untested setting.
                axes[2].set_xticks(tested, [f"{float(value):g}" for value in tested])
            # A sampled purity below 1 is hard to tell from 1 at this scale: write it.
            for option_value, purity in zip(
                individual_values[0], individual_values[3], strict=True
            ):
                if purity < 1.0:
                    axes[2].annotate(
                        f"{purity:.3f}",
                        xy=(float(option_value), float(purity)),
                        xytext=(0.0, -9.0),
                        textcoords="offset points",
                        ha="center",
                        va="top",
                        fontsize=9.5,
                        color="#222222",
                        path_effects=[patheffects.withStroke(linewidth=2.0, foreground="white")],
                    )
            figure.align_ylabels(axes)
            _legend_above(
                figure,
                [
                    Line2D(
                        [],
                        [],
                        **{
                            **individual_style,
                            "label": f"only {_identifier(option_name)} changed",
                        },
                    ),
                    Line2D(
                        [],
                        [],
                        **{
                            **reference_style,
                            "label": f"reference run {_identifier(reference.id)}",
                        },
                    ),
                    Line2D(
                        [],
                        [],
                        **{
                            **all_style,
                            "label": "other runs (other options differ)",
                        },
                    ),
                    *(
                        (_open_key(),)
                        if bool(np.any(below))
                        or bool(np.any(context_below))
                        or float(reference_values[3][0]) < 1.0
                        else ()
                    ),
                ],
                notes,
            )
            _retain_figure(
                figures,
                figure,
                save_folder,
                f"OptionSensitivity/{_export_component(option_name)}/"
                f"{_export_component(reference.id)}/Sensitivity",
                False,
                save_options,
            )
    return figures


def _comparison_figures(
    cases: Sequence[BatchCase],
    metrics: Sequence[BoxRunMetrics],
    *,
    measure: Callable[[BoxRunMetrics], np.ndarray],
    measure_label: str,
    final_label: str,
    notes: Sequence[str] = (),
    box_run: BoxRunMetrics | None = None,
    collated_options: PlotOptions,
    scatter_options: PlotOptions,
    save_folder: Path | None,
    save_options: PlotOptions,
) -> list[Figure]:
    """Create the unmanaged cross-run comparison figures of a batch.

    The figures are ``PerformanceComparison-Evaluations`` (the measure and the sample
    purity over the total evaluations), ``PerformanceComparison-Cost`` (the last measure
    against the total evaluations, one labeled point per run), and
    ``PerformanceComparisonFinal`` (the last measure, the last purity, and the total
    evaluations of each run, one row per run).

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases.
    metrics : Sequence[BoxRunMetrics]
        Metrics aligned with ``cases``.
    measure : Callable[[BoxRunMetrics], numpy.ndarray]
        Measure series of one run.
    measure_label, final_label : str
        Axis labels of the measure series and of the last measure.
    notes : Sequence[str], default=()
        Caption lines, for example the definition of a normalization.
    box_run : BoxRunMetrics or None, default=None
        Box run drawn as a neutral reference before the cases.
    collated_options, scatter_options : PlotOptions
        Line properties that override the history lines and the final-value markers.
    save_folder : Path | None
        Export root, or ``None``.
    save_options : PlotOptions
        Save options, as in :func:`designoptpy.sso._figure_export._retain_figure`.

    Returns
    -------
    list[Figure]
        Unmanaged figures in creation order.
    """
    figures: list[Figure] = []
    styles, run_handles = _history_styles(
        cases, [item.purity.size for item in metrics], collated_options
    )
    runs: list[tuple[BoxRunMetrics, dict[str, Any]]] = []
    handles: list[Artist] = []
    if box_run is not None:
        runs.append((box_run, _box_run_style(box_run.purity.size)))
        handles.append(Line2D([], [], **{**runs[0][1], "markevery": None}))
    runs.extend(zip(metrics, styles, strict=True))
    handles.extend(run_handles)

    # The measure and the purity over the cost of the runs.
    figure, (top, bottom) = _new_figure(2, height_ratios=(1.6, 1.0))
    figures.append(figure)
    any_open = False
    for item, style in runs:
        top.plot(item.cumulative_evaluations, measure(item), **style)
        bottom.plot(item.cumulative_evaluations, item.purity, **style)
        any_open |= _mark_open_end(
            top, item.cumulative_evaluations, measure(item), item.purity, style
        )
        _mark_open_end(bottom, item.cumulative_evaluations, item.purity, item.purity, style)
    top.set_ylabel(measure_label)
    _log_if_wide(top, _last_values([measure(item) for item, _ in runs]))
    bottom.set_ylabel("sample purity")
    _fraction_axis(bottom)
    bottom.set_xlabel("total evaluations")
    bottom.set_xlim(left=0.0)
    figure.align_ylabels([top, bottom])
    _legend_above(figure, [*handles, *((_open_key(),) if any_open else ())], notes)
    _retain_figure(
        figures, figure, save_folder, "PerformanceComparison-Evaluations", False, save_options
    )

    final = _final_values(metrics, lambda item: _last(measure(item), "measure"))
    box_final = (
        None
        if box_run is None
        else _final_values((box_run,), lambda item: _last(measure(item), "measure"))
    )
    figures.append(_cost_figure(cases, final, box_final, final_label, notes, scatter_options))
    _retain_figure(
        figures, figures[-1], save_folder, "PerformanceComparison-Cost", False, save_options
    )
    figures.append(
        _final_values_figure(cases, final, box_final, final_label, notes, scatter_options)
    )
    _retain_figure(
        figures, figures[-1], save_folder, "PerformanceComparisonFinal", False, save_options
    )
    return figures


def _final_values(
    metrics: Sequence[BoxRunMetrics],
    measure: Callable[[BoxRunMetrics], float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the last measure, the last sample purity, and the total evaluations of each run.

    Parameters
    ----------
    metrics : Sequence[BoxRunMetrics]
        Run metrics.
    measure : Callable[[BoxRunMetrics], float]
        Last measure of one run.

    Returns
    -------
    tuple of three numpy.ndarray
        One value per run each.

    Raises
    ------
    ValueError
        If a required series is empty.
    """
    return (
        np.asarray([measure(item) for item in metrics], dtype=float),
        np.asarray([_last(item.purity, "purity") for item in metrics], dtype=float),
        np.asarray(
            [_last(item.cumulative_evaluations, "evaluations") for item in metrics], dtype=float
        ),
    )


def _run_markers(
    cases: Sequence[BatchCase], purity: np.ndarray, scatter_options: PlotOptions
) -> list[tuple[list[int], dict[str, Any], str]]:
    """Return the marker groups of the final-value views: plain and reference runs.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases.
    purity : numpy.ndarray
        Last sample purity of each run.
    scatter_options : PlotOptions
        Line properties that override the markers.

    Returns
    -------
    list of (list of int, dict, str)
        Run positions, line settings, and legend label of each nonempty group; the groups
        below purity 1 have an empty label and share one key (see :func:`_run_marker_keys`).

    Notes
    -----
    Runs are blue circles and reference runs dark diamonds. A run whose last sample purity
    is below 1 has an open marker, so the reader sees at once which runs did not reach full
    sample purity.
    """
    references = set(_reference_indices(cases))
    below = purity < 1.0
    groups: list[tuple[list[int], dict[str, Any], str]] = []
    for is_reference, is_below, marker, color, label in (
        (False, False, "o", item_color(0), "run"),
        (False, True, "o", item_color(0), ""),
        (True, False, "D", _REFERENCE_RUN_COLOR, "reference run"),
        (True, True, "D", _REFERENCE_RUN_COLOR, ""),
    ):
        members = [
            index
            for index in range(len(cases))
            if (index in references) == is_reference and bool(below[index]) == is_below
        ]
        if not members:
            continue
        style: dict[str, Any] = {
            "linestyle": "none",
            "marker": marker,
            "markersize": 6.0 if marker == "o" else 5.5,
            "color": color,
            "markeredgecolor": color,
            "markeredgewidth": 1.2,
            "markerfacecolor": "none" if is_below else color,
            "zorder": 3.5 if is_reference else 3.0,
            **scatter_options,
        }
        groups.append((members, style, label))
    return groups


def _open_key() -> Line2D:
    """Return the legend key of an open marker: a last sample purity below 1.

    No inputs.

    Returns
    -------
    Line2D
        Neutral open circle with the label "open: last sample purity below 1".
    """
    return Line2D(
        [],
        [],
        linestyle="none",
        marker="o",
        markersize=6.0,
        markerfacecolor="none",
        markeredgecolor=NEUTRAL_COLOR,
        markeredgewidth=1.2,
        label="open: last sample purity below 1",
    )


def _mark_open_end(
    axis: Axes, x: np.ndarray, y: np.ndarray, purity: np.ndarray, style: Mapping[str, Any]
) -> bool:
    """Draw an open end marker over a history whose last sample purity is below 1.

    Parameters
    ----------
    axis : Axes
        Axes of the history.
    x, y : numpy.ndarray
        Plotted coordinates of the history.
    purity : numpy.ndarray
        Sample purity of each iteration of the run.
    style : Mapping[str, Any]
        Line settings of the history; its marker, size, color, and layer are reused.

    Returns
    -------
    bool
        Whether a marker was drawn. An open marker means a last sample purity below 1 in
        every batch view.
    """
    if not (len(x) and len(y) and purity.size and float(purity[-1]) < 1.0):
        return False
    if not np.isfinite(float(np.asarray(y)[-1])):
        # A history that ends in a gap has no last point to mark.
        return False
    color = style.get("color", NEUTRAL_COLOR)
    marker = style.get("marker", "o")
    axis.plot(
        np.asarray(x)[-1:],
        np.asarray(y)[-1:],
        linestyle="none",
        marker="o" if marker in (None, "none", "") else marker,
        markersize=max(1.4 * float(style.get("markersize", 4.5)), 6.5),
        markerfacecolor="white",
        markeredgecolor=style.get("markeredgecolor", color),
        markeredgewidth=1.2,
        zorder=float(style.get("zorder", 3.0)) + 0.1,
        label="_nolegend_",
    )
    return True


def _thousands_axis(axis: Axes, largest: float, label: str) -> None:
    """Label a narrow count axis in thousands when its values reach 10 000.

    Parameters
    ----------
    axis : Axes
        Axes whose horizontal coordinate is a count.
    largest : float
        Largest plotted count.
    label : str
        Axis label without unit.

    Returns
    -------
    None
        No return value. Five-digit tick labels would touch in a narrow panel, so the
        ticks show thousands (10, 20, 30) and the label says so.
    """
    axis.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=_TICK_STEPS, integer=True))
    if largest >= 1e4:
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}"))
        axis.set_xlabel(f"{label}\n(thousands)")
    else:
        axis.set_xlabel(label)


def _run_marker_keys(groups: Sequence[tuple[list[int], dict[str, Any], str]]) -> list[Artist]:
    """Return the legend keys of the final-value marker groups.

    Parameters
    ----------
    groups : sequence of (list of int, dict, str)
        Marker groups of :func:`_run_markers`.

    Returns
    -------
    list of Artist
        One filled key per labeled group, such as "run" and "reference run", and one open
        key "open: last sample purity below 1" when any run is below purity 1, so the open
        marker reads the same for runs and reference runs.
    """
    keys: list[Artist] = []
    for marker, label in (("o", "run"), ("D", "reference run")):
        styles = [style for _, style, _ in groups if style["marker"] == marker]
        if styles:
            filled = next((style for _, style, name in groups if name == label), styles[0])
            keys.append(
                Line2D(
                    [],
                    [],
                    **{**filled, "markerfacecolor": filled["markeredgecolor"], "label": label},
                )
            )
    if any(not label for _, _, label in groups):
        keys.append(_open_key())
    return keys


def _cost_figure(
    cases: Sequence[BatchCase],
    final: tuple[np.ndarray, np.ndarray, np.ndarray],
    box_final: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    measure_label: str,
    notes: Sequence[str],
    scatter_options: PlotOptions,
) -> Figure:
    """Create the cost view: the last measure of each run against its total evaluations.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases.
    final : tuple of three numpy.ndarray
        Last measure, last purity, and total evaluations of each run.
    box_final : tuple of three numpy.ndarray or None
        The same values for the box run, or ``None``.
    measure_label : str
        Axis label of the last measure.
    notes : Sequence[str]
        Caption lines.
    scatter_options : PlotOptions
        Line properties that override the markers.

    Returns
    -------
    Figure
        Unmanaged figure.

    Notes
    -----
    A run is non-dominated when no other run has a larger or equal last measure for fewer or
    equal evaluations, with at least one strict; the caption states this rule. A grey ring marks
    each non-dominated run, also when one run dominates all others; with two or more, a
    thin grey step line joins them
    into the front of the largest measure for a given cost. Points are labeled with their
    case IDs where the labels fit (see :func:`_label_points`); the reference and
    non-dominated runs come first.
    """
    measure, purity, evaluations = final
    figure, (axis,) = _new_figure()
    # A run without a finite measure or cost has no place in the cost plane; the final-value
    # view still lists it.
    finite = np.isfinite(measure) & np.isfinite(evaluations)
    order = [index for index in np.lexsort((-measure, evaluations)) if finite[index]]
    front: list[int] = []
    best = -np.inf
    for index in order:
        if measure[index] > best:
            front.append(int(index))
            best = float(measure[index])
    groups = _run_markers(cases, purity, scatter_options)
    for members, style, _ in groups:
        axis.plot(evaluations[members], measure[members], **style)
    handles = _run_marker_keys(groups)
    ring: dict[str, Any] = {
        "linestyle": "-" if len(front) > 1 else "none",
        "linewidth": 1.0,
        "color": NEUTRAL_COLOR,
        "marker": "o",
        "markersize": 12.0,
        "markerfacecolor": "none",
        "markeredgecolor": "#888888",
        "markeredgewidth": 1.0,
        "zorder": 2.0,
    }
    front_x = np.repeat(evaluations[front], 2)[1:]
    front_y = np.repeat(measure[front], 2)[:-1]
    axis.plot(front_x, front_y, **{**ring, "marker": "none"})
    axis.plot(evaluations[front], measure[front], **{**ring, "linestyle": "none"})
    handles.append(Line2D([], [], **{**ring, "label": "non-dominated run"}))
    if box_final is not None:
        box_style: dict[str, Any] = {
            "linestyle": "none",
            "marker": "s",
            "markersize": 6.0,
            "color": NEUTRAL_COLOR,
            "zorder": 3.0,
        }
        if float(box_final[1][0]) < 1.0:
            # The open marker means a last sample purity below 1 here too.
            box_style["markerfacecolor"] = "white"
        axis.plot(box_final[2], box_final[0], **box_style)
        handles.append(
            Line2D([], [], **{**box_style, "markerfacecolor": NEUTRAL_COLOR, "label": "box run"})
        )
        if float(box_final[1][0]) < 1.0 and not bool(np.any(purity < 1.0)):
            # The runs drew no open marker, so the box run alone needs the key.
            handles.append(_open_key())
    axis.set(xlabel="total evaluations", ylabel=measure_label)
    costs = [*evaluations[finite], *(() if box_final is None else box_final[2])]
    largest_cost = max([1.0, *(float(cost) for cost in costs if np.isfinite(cost))])
    axis.set_xlim(0.0, 1.1 * largest_cost)
    axis.margins(y=0.12)
    _minimum_span(axis, [*measure, *(() if box_final is None else box_final[0])])
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=_TICK_STEPS))
    _legend_above(
        figure,
        handles,
        (
            *notes,
            "non-dominated run: no other run has an equal or larger measure for equal or fewer "
            "evaluations (one of them strictly)",
        ),
    )
    # The labels need the final axes position, which the layout sets when it draws.
    figure.draw_without_rendering()
    references = _reference_indices(cases)
    references = [index for index in references if finite[index]]
    priority = [
        *references,
        *(index for index in front if index not in references),
        *(
            index
            for index in range(len(cases))
            if finite[index] and index not in references and index not in front
        ),
    ]
    marked = _label_points(
        axis,
        [float(evaluations[index]) for index in priority],
        [float(measure[index]) for index in priority],
        [_identifier(cases[index].id) for index in priority],
        ()
        if box_final is None or not (np.isfinite(box_final[2][0]) and np.isfinite(box_final[0][0]))
        else ((float(box_final[2][0]), float(box_final[0][0])),),
        _sample_path(front_x, front_y) if len(front) > 1 else (),
        [bool(purity[index] < 1.0) for index in priority],
        len(references),
    )
    if marked:
        # The degree sign is explained only when a label uses it.
        _caption(
            figure,
            (
                *notes,
                "non-dominated run: no other run has an equal or larger measure for equal or "
                "fewer evaluations (one of them strictly)",
                r"in labels of overlapping points, $^{\circ}$ marks a last sample purity below 1",
            ),
        )
    return figure


def _sample_path(x: np.ndarray, y: np.ndarray) -> list[tuple[float, float]]:
    """Return points spaced along a polyline, for label collision checks.

    Parameters
    ----------
    x, y : numpy.ndarray
        Vertices of the polyline in data coordinates.

    Returns
    -------
    list of (float, float)
        Forty points on each segment, ends included.
    """
    samples: list[tuple[float, float]] = []
    for start in range(len(x) - 1):
        for fraction in np.linspace(0.0, 1.0, 40):
            samples.append(
                (
                    float(x[start] + fraction * (x[start + 1] - x[start])),
                    float(y[start] + fraction * (y[start + 1] - y[start])),
                )
            )
    return samples


def _final_values_figure(
    cases: Sequence[BatchCase],
    final: tuple[np.ndarray, np.ndarray, np.ndarray],
    box_final: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    measure_label: str,
    notes: Sequence[str],
    scatter_options: PlotOptions,
) -> Figure:
    """Create a dot chart with one row per run: last measure, last purity, total evaluations.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases, one row each, in case order from top to bottom.
    final : tuple of three numpy.ndarray
        Last measure, last purity, and total evaluations of each run.
    box_final : tuple of three numpy.ndarray or None
        The same values for the box run, drawn as dotted lines, or ``None``.
    measure_label : str
        Axis label of the last measure.
    notes : Sequence[str]
        Caption lines.
    scatter_options : PlotOptions
        Line properties that override the markers of the runs.

    Returns
    -------
    Figure
        Unmanaged figure with three panels that share the rows.

    Notes
    -----
    A dot chart names every run on the vertical axis, so it stays readable for many runs,
    where colors cannot identify runs. Reference runs have a dark diamond; runs whose last
    sample purity is below 1 have an open marker and their purity written beside it. A
    dotted line marks the values of the box run, or of the reference run when the batch has
    exactly one and no box run.
    """
    rows = len(cases)
    references = _reference_indices(cases)
    positions = np.arange(rows, dtype=float)[::-1]
    label_size = 11.0 if rows <= 30 else max(6.0, 11.0 * 30.0 / rows)
    figure, axes = _new_figure(
        1,
        3,
        size=(7.2, max(3.4, 1.6 + 0.24 * rows)),
        sharex=False,
        sharey=True,
    )
    line_values: tuple[float, ...] | None = None
    line_label = ""
    if box_final is not None:
        line_values = tuple(float(values[0]) for values in box_final)
        line_label = "box run"
    elif len(references) == 1:
        line_values = tuple(float(values[references[0]]) for values in final)
        line_label = f"values of reference run {_identifier(cases[references[0]].id)}"
    groups = _run_markers(cases, final[1], scatter_options)
    for column, (axis, values, xlabel) in enumerate(
        zip(
            axes,
            final,
            (measure_label, "last sample purity", "total evaluations"),
            strict=True,
        )
    ):
        if line_values is not None:
            axis.axvline(line_values[column], color=NEUTRAL_COLOR, linestyle=":", linewidth=1.1)
        for members, style, _ in groups:
            axis.plot(values[members], positions[members], **style)
        axis.set_xlabel(xlabel)
        # Faint row guides help the eye follow one run across the three panels.
        axis.grid(visible=True, axis="y", alpha=0.15)
        axis.grid(visible=True, axis="x")
        axis.tick_params(axis="y", length=0)
    axes[0].set_yticks(positions, [_identifier(case.id) for case in cases])
    axes[0].tick_params(axis="y", labelsize=label_size)
    axes[0].set_ylim(-0.7, rows - 0.3)
    _log_if_wide(axes[0], [final[0]], "x")
    axes[0].margins(x=0.1)
    _minimum_span(axes[0], [*final[0], *(() if line_values is None else (line_values[0],))], "x")
    if axes[0].get_xscale() == "linear":
        axes[0].xaxis.set_major_locator(MaxNLocator(nbins=6, steps=_TICK_STEPS))
    _fraction_axis(axes[1], "x")
    for row, purity in enumerate(final[1]):
        if purity < 1.0:
            axes[1].annotate(
                f"{purity:.3f}",
                xy=(float(purity), float(positions[row])),
                xytext=(-7.0, 0.0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=9.5,
                color="#222222",
                path_effects=[patheffects.withStroke(linewidth=2.0, foreground="white")],
            )
    # Evaluations are counts: the axis starts at zero, with room for the largest marker.
    largest = max([float(np.nanmax(final[2])), *(line_values[2:3] if line_values else ())])
    axes[2].set_xlim(0.0, 1.1 * largest if largest > 0.0 else 1.0)
    _thousands_axis(axes[2], largest, "total evaluations")
    handles = _run_marker_keys(groups)
    if line_values is not None:
        handles.append(
            Line2D([], [], color=NEUTRAL_COLOR, linestyle=":", linewidth=1.1, label=line_label)
        )
    _legend_above(figure, handles, notes)
    return figure


def plot_batch_box_metrics(
    cases: Sequence[BatchCase],
    results: Sequence[BoxMetricsInput],
    *,
    save_folder: str | Path | None = None,
    close_after_saving: bool = True,
    save_options: PlotOptions | None = None,
    include_run_views: bool = True,
    individual_options: PlotOptions | None = None,
    collated_options: PlotOptions | None = None,
    scatter_options: PlotOptions | None = None,
    sensitivity_all_options: PlotOptions | None = None,
    sensitivity_individual_options: PlotOptions | None = None,
) -> tuple[Figure, ...]:
    """Plot the runs of a box batch side by side, and the effect of each numeric option.

    The function draws, in this order:

    - with ``include_run_views``, the single-run views of :func:`plot_box_metrics` for each
      case, saved in the folder ``<case ID>``;
    - ``PerformanceComparison-Evaluations``: the measure before trimming and the sample
      purity of every run over its total evaluations;
    - ``PerformanceComparison-Cost``: the last measure of every run against its total
      evaluations, labeled with the case IDs, with the non-dominated runs (the largest
      measure for a given cost) joined by a dotted step line;
    - ``PerformanceComparisonFinal``: one row per run with its last measure, last sample
      purity, and total evaluations;
    - ``OptionSensitivity/<option>/<reference ID>/Sensitivity``: for each reference case and
      each option with a numeric reference value, the last measure, the total evaluations,
      and the last sample purity against the option value.

    Reference runs are dark grey with diamonds in every view. Up to six runs, each other
    run has its own color, line style, and marker. With more runs, the other runs become
    thin grey context lines; the cost and final-value views name every run. In every view,
    an open marker flags a run whose last sample purity is below 1.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases in execution and output order.
    results : Sequence[BoxMetricsInput]
        Optimization results aligned with the supplied batch cases.
    save_folder : str | Path | None
        Trusted output root; case IDs and option names are encoded as portable
        components below this root. ``None`` disables saving.
    close_after_saving : bool
        Close the per-run metric figures, which pyplot manages, after saving succeeds.
        The comparison and sensitivity figures are unmanaged and need no closing; see Notes.
    save_options : PlotOptions | None
        Keyword options forwarded to the figure save operation. A
        ``"formats"`` entry (iterable of suffixes, or one suffix) saves
        one file per requested format; it defaults to ``("png",)`` and is
        not forwarded to :meth:`Figure.savefig`.
    include_run_views : bool, default=True
        Also draw the single-run views of every case. Each run adds about ten pyplot
        figures; False draws only the cross-run figures, for example to inspect a large
        batch without saving.
    individual_options : PlotOptions | None
        Keyword options applied to each individual-run metric plot.
    collated_options : PlotOptions | None
        Matplotlib line options that override the history lines of the comparison figures.
    scatter_options : PlotOptions | None
        Matplotlib line options that override the markers of the final-value figure.
    sensitivity_all_options : PlotOptions | None
        Matplotlib line options that override the series of all runs of a reference.
    sensitivity_individual_options : PlotOptions | None
        Matplotlib line options that override the series of the runs that change only the
        selected option.

    Returns
    -------
    tuple[Figure, ...]
        Figures in creation order: per-run, comparison, and sensitivity figures.

    Notes
    -----
    The per-run figures are pyplot figures, so ``plt.show`` displays them; a failure
    closes the ones that this call created. The comparison and sensitivity figures are
    unmanaged ``Figure`` objects that pyplot does not register. Pyplot does not show them;
    save them with ``save_folder`` or with ``Figure.savefig``.

    Sensitivity plots group cases by an existing reference case. Only finite
    numeric option values are plotted. All includes related cases even when
    other options change. Individual includes the reference and cases changing
    the selected option while all other recorded option values and presence match.
    Groups without their reference case are omitted.

    These comparisons use the last sampled pre-trim measure, last sampled
    purity, and total evaluated-design count. Individual controls other
    recorded options; All can mix their effects. Interpretation also depends
    on matching unrecorded problem inputs. The plots compare executed runs,
    not an exact response curve or the independently measured returned geometry.
    The purity is the fraction of good samples of one iteration, an estimate from samples.
    """

    _require_lengths(cases, results)
    metrics = tuple(_box_metrics(item) for item in results)
    folder = None if save_folder is None else Path(save_folder)
    _preflight_export_paths(cases, folder)
    save_style = {} if save_options is None else save_options
    figures: list[Figure] = []
    try:
        from .plotting import plot_box_metrics

        if include_run_views:
            for case, item in zip(cases, metrics, strict=True):
                figures.extend(
                    plot_box_metrics(
                        item,
                        line_options=individual_options,
                        save_folder=None if folder is None else folder / _export_component(case.id),
                        close_after_saving=close_after_saving,
                        save_options=save_style,
                    )
                )
        with plt.rc_context(figure_style()):
            figures.extend(
                _comparison_figures(
                    cases,
                    metrics,
                    measure=lambda item: item.measure_before_trim,
                    measure_label="measure $V$",
                    final_label="last measure $V$",
                    notes=(_MEASURE_NOTE,),
                    collated_options=_plot_options(collated_options, {}),
                    scatter_options=_plot_options(scatter_options, {}),
                    save_folder=folder,
                    save_options=save_style,
                )
            )
            figures.extend(
                _sensitivity_figures(
                    cases,
                    metrics,
                    measure=lambda item: _last(item.measure_before_trim, "measure"),
                    measure_label="last measure $V$",
                    notes=(_MEASURE_NOTE,),
                    measure_reference=None,
                    save_folder=folder,
                    save_options=save_style,
                    all_options=_plot_options(sensitivity_all_options, {}),
                    individual_options=_plot_options(sensitivity_individual_options, {}),
                )
            )
        return tuple(figures)

    except BaseException:
        for figure in figures:
            plt.close(figure)
        raise


def plot_batch_component_metrics(
    cases: Sequence[BatchCase],
    results: Sequence[ComponentMetricsInput],
    *,
    save_folder: str | Path | None = None,
    close_after_saving: bool = True,
    save_options: PlotOptions | None = None,
    include_run_views: bool = True,
    individual_options: PlotOptions | None = None,
    collated_options: PlotOptions | None = None,
    scatter_options: PlotOptions | None = None,
    sensitivity_all_options: PlotOptions | None = None,
    sensitivity_individual_options: PlotOptions | None = None,
    box_measure_comparison: float | None = None,
    box_result: BoxMetricsInput | None = None,
    box_measure_stage: str = "last_sampled_before_trim",
) -> tuple[Figure, ...]:
    """Plot the runs of a component batch side by side, optionally relative to a box run.

    The figures are those of :func:`plot_batch_box_metrics`, with the single-run views of
    :func:`plot_component_metrics`. With a box measure (``box_result`` or
    ``box_measure_comparison``), every measure is divided by it, so 1 means "as large as
    the box". A ``box_result`` also appears as a dotted reference run.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases in execution and output order.
    results : Sequence[ComponentMetricsInput]
        Optimization results aligned with the supplied batch cases.
    save_folder : str | Path | None
        Trusted output root; case IDs and option names are encoded as portable
        components below this root. ``None`` disables saving.
    close_after_saving : bool
        Close the per-run metric figures, which pyplot manages, after saving succeeds.
        The comparison and sensitivity figures are unmanaged and need no closing; see Notes.
    save_options : PlotOptions | None
        Keyword options forwarded to the figure save operation. A
        ``"formats"`` entry (iterable of suffixes, or one suffix) saves
        one file per requested format; it defaults to ``("png",)`` and is
        not forwarded to :meth:`Figure.savefig`.
    include_run_views : bool, default=True
        Also draw the single-run views of every case. Each run adds about ten pyplot
        figures; False draws only the cross-run figures.
    individual_options : PlotOptions | None
        Keyword options applied to each individual-run metric plot.
    collated_options : PlotOptions | None
        Matplotlib line options that override the history lines of the comparison figures.
    scatter_options : PlotOptions | None
        Matplotlib line options that override the markers of the final-value figure.
    sensitivity_all_options : PlotOptions | None
        Matplotlib line options that override the series of all runs of a reference.
    sensitivity_individual_options : PlotOptions | None
        Matplotlib line options that override the series of the runs that change only the
        selected option.
    box_measure_comparison : float | None
        Geometric or sampled candidate-space measure in the underlying design units.
    box_result : BoxMetricsInput | None
        Optional box-run result whose sampled histories are overlaid.
    box_measure_stage : str
        ``"last_sampled_before_trim"`` (default) normalizes by the last sampled
        box's pre-trim measure; ``"final_returned"`` requires its independently
        retained final measure. An explicit ``box_measure_comparison`` overrides
        the selected denominator. Purity remains associated with sampled geometry.

    Returns
    -------
    tuple[Figure, ...]
        Figures in creation order: per-run, comparison, and sensitivity figures.

    Raises
    ------
    ValueError
        If ``box_measure_stage`` is unknown, the selected box measure is unavailable, or
        the box measure is not finite and positive.

    Notes
    -----
    The per-run figures are pyplot figures, so ``plt.show`` displays them; a failure
    closes the ones that this call created. The comparison and sensitivity figures are
    unmanaged ``Figure`` objects that pyplot does not register. Pyplot does not show them;
    save them with ``save_folder`` or with ``Figure.savefig``.

    Sensitivity plots group cases by an existing reference case. Only finite
    numeric option values are plotted. All includes related cases even when
    other options change. Individual includes the reference and cases changing
    the selected option while all other recorded option values and presence match.
    Groups without their reference case are omitted.

    These comparisons use the last sampled pre-trim measure, last sampled
    purity, and total evaluated-design count. Individual controls other
    recorded options; All can mix their effects. Interpretation also depends
    on matching unrecorded problem inputs. The plots compare executed runs,
    not an exact response curve or the independently measured returned geometry.
    The purity is the fraction of good samples of one iteration, an estimate from samples.
    """

    _require_lengths(cases, results)
    metrics = tuple(_component_metrics(item) for item in results)
    box_metrics = None if box_result is None else _box_metrics(box_result)
    if box_measure_stage not in {"last_sampled_before_trim", "final_returned"}:
        raise ValueError("box_measure_stage must select sampled or returned geometry")
    source = ""
    if box_measure_comparison is None:
        if box_metrics is None:
            if box_measure_stage == "final_returned":
                raise ValueError("final returned box measure is unavailable; supply box_result")
            normalization = 1.0
        elif box_measure_stage == "last_sampled_before_trim":
            normalization = _last(box_metrics.measure_before_trim, "box measure")
            source = "last sampled box measure before trimming"
        else:
            if box_metrics.final_measure is None:
                raise ValueError(
                    "final returned box measure is unavailable; supply box_measure_comparison"
                )
            normalization = box_metrics.final_measure
            source = "returned box measure"
    else:
        normalization = float(box_measure_comparison)
        source = "given box measure"
    if not np.isfinite(normalization) or normalization <= 0:
        raise ValueError("box_measure_comparison must be finite and positive")
    if source:
        history_label = r"$V / V_\mathrm{box}$"
        final_label = r"last $V / V_\mathrm{box}$"
        notes: tuple[str, ...] = (
            _MEASURE_NOTE,
            rf"$V_\mathrm{{box}}$: {source}, {_number(normalization)}",
        )
        measure_reference: tuple[float, str] | None = (1.0, r"$V = V_\mathrm{box}$")
    else:
        history_label = "measure $V$"
        final_label = "last measure $V$"
        notes = (_MEASURE_NOTE,)
        measure_reference = None

    folder = None if save_folder is None else Path(save_folder)
    _preflight_export_paths(cases, folder)
    save_style = {} if save_options is None else save_options
    figures: list[Figure] = []
    try:
        from .plotting import plot_component_metrics

        if include_run_views:
            for case, item in zip(cases, metrics, strict=True):
                figures.extend(
                    plot_component_metrics(
                        item,
                        line_options=individual_options,
                        save_folder=None if folder is None else folder / _export_component(case.id),
                        close_after_saving=close_after_saving,
                        save_options=save_style,
                    )
                )
        with plt.rc_context(figure_style()):
            figures.extend(
                _comparison_figures(
                    cases,
                    metrics,
                    measure=lambda item: item.measure_before_trim / normalization,
                    measure_label=history_label,
                    final_label=final_label,
                    notes=notes,
                    box_run=box_metrics,
                    collated_options=_plot_options(collated_options, {}),
                    scatter_options=_plot_options(scatter_options, {}),
                    save_folder=folder,
                    save_options=save_style,
                )
            )
            figures.extend(
                _sensitivity_figures(
                    cases,
                    metrics,
                    measure=lambda item: _last(item.measure_before_trim, "measure") / normalization,
                    measure_label=final_label,
                    notes=notes,
                    measure_reference=measure_reference,
                    save_folder=folder,
                    save_options=save_style,
                    all_options=_plot_options(sensitivity_all_options, {}),
                    individual_options=_plot_options(sensitivity_individual_options, {}),
                )
            )
        return tuple(figures)

    except BaseException:
        for figure in figures:
            plt.close(figure)
        raise


def _series_styles(
    count: int,
    family: int,
    labels: Sequence[str] | None,
    default_label: str,
    colors: Sequence[object] | None,
    markers: Sequence[str] | str | None,
    line_styles: Sequence[str] | str | None,
    common: PlotOptions,
) -> tuple[dict[str, Any], ...]:
    """Replicate shared styles and validate settings for each series of one run family.

    A shared marker or line-style string is explicitly repeated for every series. This is
    replication. Supplied per-series sequences must already have the required length.

    Parameters
    ----------
    count : int
        Number of series.
    family : int
        0 for box runs and 1 for component runs; it selects the default line styles.
    labels : Sequence[str] | None
        Legend labels, or ``None`` for ``"<default_label> 1"``, ``"<default_label> 2"``,
        and so on.
    default_label : str
        Name of the run family in default labels, such as ``"box"``.
    colors : Sequence[object] | None
        One color per series, or ``None`` for the item colors in run order. Both families
        start at the first item color, so the n-th box run and the n-th component run share
        a color and differ in line style and marker.
    markers, line_styles : Sequence[str] | str | None
        Shared or per-series markers and line styles. ``None`` selects solid lines for box
        runs and dashed lines for component runs, and one marker per run position (box:
        square, diamond, plus, cross; component: circle, triangle up, triangle down,
        hexagon); runs beyond the four item colors take dash-dot (box) or dotted
        (component) lines.
    common : PlotOptions
        Line properties shared by every series.

    Returns
    -------
    tuple[dict[str, Any], ...]
        One line-property mapping per series.

    Raises
    ------
    ValueError
        If a per-series sequence has the wrong length.
    """
    shown_labels = (
        tuple(f"{default_label} {index + 1}" for index in range(count))
        if labels is None
        else tuple(labels)
    )
    shown_colors: tuple[object, ...] = (
        tuple(item_color(index) for index in range(count)) if colors is None else tuple(colors)
    )
    shown_markers = (
        (markers,) * count
        if isinstance(markers, str)
        else (
            tuple(
                _FAMILY_MARKERS[family][index % len(_FAMILY_MARKERS[family])]
                for index in range(count)
            )
            if markers is None
            else tuple(markers)
        )
    )
    shown_lines = (
        (line_styles,) * count
        if isinstance(line_styles, str)
        else (
            tuple(
                _FAMILY_LINE_STYLES[family][(index // len(ITEM_COLORS)) % 2]
                for index in range(count)
            )
            if line_styles is None
            else tuple(line_styles)
        )
    )
    if not all(
        len(values) == count for values in (shown_labels, shown_colors, shown_markers, shown_lines)
    ):
        raise ValueError("labels, colors, markers, and line styles must match run count")
    output: list[dict[str, Any]] = []
    for label, color, marker, line_style in zip(
        shown_labels,
        shown_colors,
        shown_markers,
        shown_lines,
        strict=True,
    ):
        style: dict[str, Any] = {
            "label": label,
            "color": color,
            "marker": marker,
            "markersize": _MARKER_SIZES.get(marker, 5.0) * 0.8,
            "linestyle": line_style,
            **common,
        }
        if isinstance(color, str) and is_light_color(color) and "markeredgecolor" not in common:
            style["markeredgecolor"] = darker_color(color, 0.6)
        output.append(style)
    return tuple(output)


def _consolidation_start(metrics: BoxRunMetrics) -> int | None:
    """Return the one-based first consolidation iteration of a run.

    Parameters
    ----------
    metrics : BoxRunMetrics
        Run metrics with one phase label per iteration.

    Returns
    -------
    int | None
        First iteration whose phase is consolidation, or ``None`` without one.
    """
    for index, phase in enumerate(metrics.phase):
        if OptimizationPhase(phase) is OptimizationPhase.CONSOLIDATION:
            return index + 1
    return None


def plot_sso_comparison_box_component_metrics(
    box_results: Sequence[BoxMetricsInput],
    component_results: Sequence[ComponentMetricsInput],
    *,
    save_folder: str | Path | None = None,
    save_options: PlotOptions | None = None,
    box_labels: Sequence[str] | None = None,
    component_labels: Sequence[str] | None = None,
    box_colors: Sequence[object] | None = None,
    component_colors: Sequence[object] | None = None,
    box_markers: Sequence[str] | str | None = None,
    component_markers: Sequence[str] | str | None = None,
    box_line_styles: Sequence[str] | str | None = None,
    component_line_styles: Sequence[str] | str | None = None,
    general_options: PlotOptions | None = None,
    box_options: PlotOptions | None = None,
    component_options: PlotOptions | None = None,
) -> tuple[Figure, ...]:
    """Create the eight comparison views of box and component runs.

    The views, in order, are:

    - ``Measure``: the measure before trimming over the iterations;
    - ``NormalizedMeasure``: the measure after trimming divided by the design-space
      measure, :math:`V_\\mathrm{after} / V_\\mathrm{ds}`;
    - ``GrowthRate``: the growth rate over the iterations;
    - ``NumberSamples``: the samples evaluated in each iteration;
    - ``TotalTime``: the cumulative wall-clock time;
    - ``MeasureRatioPurity``: the ratio of consecutive measures before trimming, with the
      sample purity in a panel below; a ratio above 2 is marked on the top edge;
    - ``PurityNormalizedMeasure``: for each run, an arrow in the purity-normalized-measure
      plane from the state at the end of exploration to the last state (a run without both
      phases shows its last state only); up to four runs also show their full path faintly;
    - ``EvaluationsPurityNormalizedMeasure``: the normalized measure and the sample purity
      over the total evaluations, in two panels.

    By default, the method is the line style: box runs are solid lines and component runs
    dashed lines. The color and the marker give the position in each family (box: square,
    diamond, plus, cross; component: circle, triangle up, triangle down, hexagon), so runs
    of one method differ also without color, and passing the same variants in the same
    order to both families gives each variant one color. Over more than 40 iterations, only
    the last point of a run keeps its marker. The views over the iterations share one
    iteration range, and shade the consolidation phase when all runs start it in the same
    iteration.

    Parameters
    ----------
    box_results : Sequence[BoxMetricsInput]
        Box metrics or optimization results in plotted run order.
    component_results : Sequence[ComponentMetricsInput]
        Component metrics or optimization results in plotted run order.
    save_folder : str | Path | None
        Trusted output root; the views are saved under their names below this root.
        ``None`` disables saving.
    save_options : PlotOptions | None
        Keyword options forwarded to the figure save operation. A
        ``"formats"`` entry (iterable of suffixes, or one suffix) saves
        one file per requested format; it defaults to ``("png",)`` and is
        not forwarded to :meth:`Figure.savefig`.
    box_labels : Sequence[str] | None
        Legend labels of the box runs; ``None`` gives ``"box 1"``, ``"box 2"``, and so on.
    component_labels : Sequence[str] | None
        Legend labels of the component runs; ``None`` gives ``"component 1"`` and so on.
    box_colors : Sequence[object] | None
        One Matplotlib color per box run; ``None`` uses the item colors in run order.
    component_colors : Sequence[object] | None
        One Matplotlib color per component run; ``None`` uses the item colors in run order.
    box_markers : Sequence[str] | str | None
        One marker for all box runs or one per run; ``None`` gives square, diamond, plus,
        and cross in run order.
    component_markers : Sequence[str] | str | None
        One marker for all component runs or one per run; ``None`` gives circle, triangle
        up, triangle down, and hexagon in run order.
    box_line_styles : Sequence[str] | str | None
        One line style for all box runs or one per run; ``None`` gives solid lines, then
        dash-dot lines beyond four runs.
    component_line_styles : Sequence[str] | str | None
        One line style for all component runs or one per run; ``None`` gives dashed lines,
        then dotted lines beyond four runs.
    general_options : PlotOptions | None
        Matplotlib line options shared by the box and component series.
    box_options : PlotOptions | None
        Matplotlib line options of the box series; they override ``general_options``.
    component_options : PlotOptions | None
        Matplotlib line options of the component series; they override
        ``general_options``.

    Returns
    -------
    tuple[Figure, ...]
        The eight views in the order above.

    Raises
    ------
    ValueError
        If no run is supplied, or a per-run sequence does not match the run count.

    Notes
    -----
    Every figure is an unmanaged ``matplotlib.figure.Figure``. Pyplot does not register
    it, so it needs no closing and ``plt.show`` does not display it. Save it with
    ``save_folder`` or with ``Figure.savefig``. A normalized measure that a run did not
    record draws nothing for that run. The sample purity is the fraction of good samples of
    one iteration, an estimate from samples.
    """

    boxes = tuple(_box_metrics(item) for item in box_results)
    components = tuple(_component_metrics(item) for item in component_results)
    if not boxes and not components:
        raise ValueError("at least one box or component result is required")
    longest_run = max(item.purity.size for item in (*boxes, *components))
    dense = longest_run > _DENSE_POINTS
    general = {
        "linewidth": 1.2 if dense else 1.6,
        "markevery": [-1] if dense else None,
        **({} if general_options is None else general_options),
    }
    box_style = _series_styles(
        len(boxes),
        0,
        box_labels,
        "box",
        box_colors,
        box_markers,
        box_line_styles,
        {**general, **({} if box_options is None else box_options)},
    )
    component_style = _series_styles(
        len(components),
        1,
        component_labels,
        "component",
        component_colors,
        component_markers,
        component_line_styles,
        {**general, **({} if component_options is None else component_options)},
    )
    series = (
        *((item, style) for item, style in zip(boxes, box_style, strict=True)),
        *((item, style) for item, style in zip(components, component_style, strict=True)),
    )
    handles: list[Artist] = [Line2D([], [], **{**style, "markevery": None}) for _, style in series]
    folder = None if save_folder is None else Path(save_folder)
    save_style = {} if save_options is None else save_options
    figures: list[Figure] = []
    x_pad = max(0.5, 0.012 * longest_run)
    starts = {_consolidation_start(item) for item, _ in series}
    shared_start = next(iter(starts)) if len(starts) == 1 else None

    def normalized_series(item: BoxRunMetrics) -> np.ndarray:
        """Return the normalized measures, with NaN entries for an unavailable normalization.

        Parameters
        ----------
        item : BoxRunMetrics
            Metrics of one run.

        Returns
        -------
        numpy.ndarray
            One value per iteration. NaN entries draw nothing.
        """
        if item.normalized_measure is None:
            return np.full(item.purity.size, np.nan)
        return np.asarray(item.normalized_measure, dtype=float)

    def iterations(item: BoxRunMetrics) -> np.ndarray:
        """Return the one-based iteration numbers of a run.

        Parameters
        ----------
        item : BoxRunMetrics
            Metrics of one run.

        Returns
        -------
        numpy.ndarray
            ``1, 2, ..., n`` for ``n`` recorded iterations.
        """
        return np.arange(1, item.purity.size + 1)

    def iteration_axis(axis: Axes, *, label: bool = True) -> list[Artist]:
        """Set the shared iteration range and integer ticks, and shade consolidation.

        Parameters
        ----------
        axis : Axes
            Axes whose horizontal coordinate is the iteration.
        label : bool, default=True
            Whether to write the axis label (the bottom axes of a stacked figure only).

        Returns
        -------
        list of Artist
            The legend entry of the consolidation shading, or nothing without shading.
        """
        axis.set_xlim(1.0 - x_pad, longest_run + x_pad)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        if label:
            axis.set_xlabel("iteration $k$")
        if shared_start is None:
            return []
        axis.axvspan(
            shared_start - 0.5,
            longest_run + x_pad,
            color=PHASE_COLOR,
            alpha=0.25,
            linewidth=0.0,
            zorder=0,
        )
        axis.axvline(shared_start - 0.5, color=_PHASE_EDGE_COLOR, linewidth=0.8, zorder=0.5)
        return [
            Patch(
                facecolor=to_rgba(PHASE_COLOR, 0.25),
                edgecolor=_PHASE_EDGE_COLOR,
                linewidth=0.8,
                label="consolidation phase",
            )
        ]

    def finish(
        figure: Figure,
        name: str,
        notes: Sequence[str] = (),
        extra: Sequence[Artist] = (),
        opened: bool = False,
    ) -> None:
        """Add the legend above the axes and the caption below, then save and retain.

        Parameters
        ----------
        figure : Figure
            Completed comparison figure.
        name : str
            View name, used as the file name when saved.
        notes : sequence of str, default=()
            Caption lines below the axes.
        extra : sequence of Artist, default=()
            Phase shading of the view, if any; the caption explains it.
        opened : bool, default=False
            Whether the view drew an open end marker; only then the caption explains it.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The legend holds only the runs: the box runs and the component runs each fill their
        own columns. The shading and the open end markers are explained in the caption, so
        the legend stays within about three rows.
        """
        figure.align_ylabels(figure.axes)
        _grouped_legend(
            figure,
            (handles[: len(boxes)], handles[len(boxes) :]),
            (
                *notes,
                *(("shaded: consolidation phase",) if extra else ()),
                *(("open end marker: last sample purity below 1",) if opened else ()),
            ),
        )
        _retain_figure(figures, figure, folder, name, False, save_style)

    def round_ticks(axis: Axes) -> None:
        """Give a linear vertical axis five to eight ticks on round steps.

        Parameters
        ----------
        axis : Axes
            Axes to adjust; a logarithmic axis keeps its ticks.

        Returns
        -------
        None
            No return value.
        """
        if axis.get_yscale() == "linear":
            axis.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=_TICK_STEPS))

    longest = max(
        (float(np.nanmax(item.cumulative_time)) for item, _ in series if item.cumulative_time.size),
        default=0.0,
    )
    factor, unit = _time_unit(longest)
    normalized_label = r"normalized measure $V_\mathrm{after} / V_\mathrm{ds}$"
    normalized_note = (
        r"$V_\mathrm{after}$: measure after trimming; $V_\mathrm{ds}$: design-space measure"
    )
    growth_note = (
        ("gaps: iterations without a recorded growth rate, such as consolidation iterations",)
        if any(
            item.growth_rate.size < item.purity.size
            or not bool(np.all(np.isfinite(item.growth_rate)))
            for item, _ in series
        )
        else ()
    )
    sample_counts = {
        float(value) for item, _ in series for value in np.asarray(item.evaluations, dtype=float)
    }
    samples_note: tuple[str, ...] = (
        (f"all runs: {next(iter(sample_counts)):g} samples in every iteration",)
        if len(sample_counts) == 1
        else ()
    )
    levels: dict[float, list[str]] = {}
    for item, style in series:
        counts = np.unique(np.asarray(item.evaluations, dtype=float))
        if counts.size == 1:
            levels.setdefault(float(counts[0]), []).append(str(style["label"]))
    if len(sample_counts) > 1 and sum(len(names) for names in levels.values()) == len(series):
        # Constant histories overlap; the caption names the runs on each level.
        samples_note = tuple(
            f"{value:g} samples per iteration: {', '.join(names)}"
            for value, names in sorted(levels.items())
        )
    iteration_views: tuple[
        tuple[str, str, Callable[[BoxRunMetrics], np.ndarray], bool, Sequence[str]], ...
    ] = (
        (
            "Measure",
            "measure before trimming $V$",
            lambda item: item.measure_before_trim,
            False,
            (_MEASURE_NOTE,),
        ),
        ("NormalizedMeasure", normalized_label, normalized_series, False, (normalized_note,)),
        ("GrowthRate", "growth rate", lambda item: item.growth_rate, True, growth_note),
        (
            "NumberSamples",
            "samples per iteration",
            lambda item: item.evaluations,
            True,
            samples_note,
        ),
        (
            "TotalTime",
            f"cumulative time ({unit})",
            lambda item: item.cumulative_time * factor,
            True,
            ("wall-clock time of the machine that ran the optimization",),
        ),
    )
    with plt.rc_context(figure_style()):
        for name, ylabel, values, from_zero, notes in iteration_views:
            figure, (axis,) = _new_figure()
            figures.append(figure)
            opened = False
            for item, style in series:
                series_values = values(item)
                steps_k = np.arange(1, series_values.size + 1)
                axis.plot(steps_k, series_values, **style)
                opened |= _mark_open_end(axis, steps_k, series_values, item.purity, style)
            axis.set_ylabel(ylabel)
            phase = iteration_axis(axis)
            if from_zero:
                axis.set_ylim(bottom=0.0)
            else:
                _log_if_wide(axis, _last_values([values(item) for item, _ in series]))
            round_ticks(axis)
            finish(figure, name, notes, phase, opened)

        # Measure ratio over purity: the ratio approaches 1 as a run settles.
        figure, (top, bottom) = _new_figure(2, height_ratios=(1.4, 1.0))
        figures.append(figure)
        top.axhline(1.0, color=NEUTRAL_COLOR, linestyle=":", linewidth=1.0, zorder=1)
        largest_ratio = 0.0
        ratio_notes = [r"$V_k$: measure before trimming in iteration $k$; dotted: $V_k = V_{k-1}$"]
        opened = False
        ratios: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]] = []
        for item, style in series:
            ratio = np.divide(
                item.measure_before_trim[1:],
                item.measure_before_trim[:-1],
                out=np.full(max(0, item.measure_before_trim.size - 1), np.nan),
                where=item.measure_before_trim[:-1] != 0,
            )
            steps = np.arange(2, item.measure_before_trim.size + 1)
            ratios.append((steps, ratio, style))
            top.plot(steps, ratio, **style)
            bottom.plot(iterations(item), item.purity, **style)
            opened |= _mark_open_end(top, steps, ratio, item.purity, style)
            opened |= _mark_open_end(bottom, iterations(item), item.purity, item.purity, style)
            if np.any(np.isfinite(ratio)):
                largest_ratio = max(largest_ratio, float(np.nanmax(ratio)))
        if largest_ratio > _RATIO_CAP:
            # The first growth steps multiply the measure many times; the cap keeps the
            # later ratios, near 1, readable. Off-scale steps are marked on the top edge.
            top.set_ylim(0.0, _RATIO_CAP)
            for steps, ratio, style in ratios:
                above = np.isfinite(ratio) & (ratio > _RATIO_CAP)
                if np.any(above):
                    top.plot(
                        steps[above],
                        np.full(int(np.count_nonzero(above)), _RATIO_CAP),
                        linestyle="none",
                        # A caret, not a triangle: triangles identify runs.
                        marker=6,
                        markersize=8.0,
                        color=style["color"],
                        markeredgecolor=style["color"],
                        clip_on=False,
                        zorder=5,
                    )
            ratio_notes.append(
                f"carets on the top edge: ratios above {_number(_RATIO_CAP)} "
                f"(largest {_number(largest_ratio)})"
            )
        else:
            top.set_ylim(bottom=0.0)
        round_ticks(top)
        top.set_ylabel(r"$V_k / V_{k-1}$")
        bottom.set_ylabel("sample purity")
        _fraction_axis(bottom)
        iteration_axis(top, label=False)
        phase = iteration_axis(bottom)
        finish(
            figure,
            "MeasureRatioPurity",
            ratio_notes,
            phase,
            opened,
        )

        # Consolidation trades measure for purity. Each run is an arrow from its last
        # exploration iteration to its last iteration; up to four runs also show their full
        # path faintly. More paths would hide the arrows.
        figure, (axis,) = _new_figure()
        figures.append(figure)
        show_paths = len(series) <= 4
        for item, style in series:
            normalized = normalized_series(item)
            if show_paths:
                axis.plot(
                    item.purity,
                    normalized,
                    **{**style, "marker": "none", "alpha": 0.3, "linewidth": 0.8},
                )
            if not item.purity.size:
                continue
            start = _consolidation_start(item)
            # Without both phases there is no end of exploration to start the arrow; the last
            # state alone is marked.
            first = item.purity.size - 1 if start is None or start < 2 else start - 2
            if first < item.purity.size - 1:
                axis.annotate(
                    "",
                    xy=(float(item.purity[-1]), float(normalized[-1])),
                    xytext=(float(item.purity[first]), float(normalized[first])),
                    arrowprops={
                        # An open head, so it is not read as a triangle marker.
                        "arrowstyle": "->",
                        "color": style["color"],
                        "linestyle": style["linestyle"],
                        "linewidth": 1.4,
                        "mutation_scale": 12,
                        "shrinkA": 3.0,
                        "shrinkB": 4.0,
                    },
                    zorder=4,
                )
            axis.plot(
                item.purity[first : first + 1],
                normalized[first : first + 1],
                **{**style, "linestyle": "none", "markevery": None, "label": "_nolegend_"},
            )
            axis.plot(
                item.purity[-1:],
                normalized[-1:],
                **{
                    **style,
                    "linestyle": "none",
                    "markevery": None,
                    "markerfacecolor": "white" if item.purity[-1] < 1.0 else style["color"],
                    "label": "_nolegend_",
                    "zorder": 5,
                },
            )
        _fraction_axis(axis, "x")
        _log_if_wide(axis, _last_values([normalized_series(item) for item, _ in series]))
        round_ticks(axis)
        axis.set(xlabel="sample purity", ylabel=normalized_label)
        finish(
            figure,
            "PurityNormalizedMeasure",
            (
                normalized_note,
                ("faint: full path; " if show_paths else "")
                + "arrow: joins the state at the end of exploration to the last state "
                "(not a recorded path)",
            ),
            (),
            any(item.purity.size and float(item.purity[-1]) < 1.0 for item, _ in series),
        )

        figure, (top, bottom) = _new_figure(2, height_ratios=(1.6, 1.0))
        figures.append(figure)
        opened = False
        for item, style in series:
            top.plot(item.cumulative_evaluations, normalized_series(item), **style)
            bottom.plot(item.cumulative_evaluations, item.purity, **style)
            opened |= _mark_open_end(
                top, item.cumulative_evaluations, normalized_series(item), item.purity, style
            )
            opened |= _mark_open_end(
                bottom, item.cumulative_evaluations, item.purity, item.purity, style
            )
        top.set_ylabel(r"$V_\mathrm{after} / V_\mathrm{ds}$")
        _log_if_wide(top, _last_values([normalized_series(item) for item, _ in series]))
        round_ticks(top)
        bottom.set_ylabel("sample purity")
        _fraction_axis(bottom)
        bottom.set_xlabel("total evaluations")
        bottom.set_xlim(left=0.0)
        finish(figure, "EvaluationsPurityNormalizedMeasure", (normalized_note,), (), opened)
    return tuple(figures)
