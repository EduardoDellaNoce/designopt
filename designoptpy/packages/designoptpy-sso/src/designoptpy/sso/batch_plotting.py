# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Plot the runs of a solution space batch side by side.

A batch runs one problem once per :class:`~designoptpy.sso.batch.BatchCase`, each case with
its own option settings. The views of this module compare the runs, so that a user can see
which settings give a large region, full sample purity, and a low cost:

- :func:`plot_batch_box_metrics` and :func:`plot_batch_component_metrics` draw a batch of box
  or component runs in three figure families (:class:`~designoptpy.sso.batch.BatchPlotFamily`):
  the single-run views of each case, the comparison views across the runs, and the option
  sensitivity views.
- :func:`plot_sso_comparison_box_component_metrics` compares box runs with component runs
  over the iterations.

:func:`~designoptpy.sso.batch.batch_box_metric_series` and
:func:`~designoptpy.sso.batch.batch_component_metric_series` return the drawn data without a
figure.

The views compare three recorded quantities of each run:

- The measure before trimming, :math:`V`: the measure of the sampled candidate region, in the
  units of the design space.
- The sample purity: the fraction of acceptable samples in one iteration
  (:mod:`designoptpy.sso.models` defines acceptable). It is an estimate from
  samples, not a guarantee for every design of the region.
- The total evaluations: the cumulative count of evaluated designs, the cost of the run.

The views show the values that the runs recorded. They do not measure the returned geometry
again.

A reference run is a case that a case names in its ``reference_id``. IDs compare exactly, as
the batch runner compares them. A run is non-dominated when no other run has at least its
last measure for no more evaluations, with one of the two strictly better. The non-dominated
runs form the front of the largest measure for a given cost. This front ignores the sample
purity.

A sensitivity view shows the effect of one numeric option against one reference run. Its runs
are a selection of :func:`~designoptpy.sso.batch.sensitivity_selections`. The ``Individual``
runs differ from the reference in this option alone, so they show its effect with the other
recorded options held fixed. The ``All`` runs can also change other options, so they can mix
the effects of several options; they give the context. Executed option values attribute an
effect only to settings that ran: when case limits make two declared values run alike, both
runs get the same executed value. A sensitivity view compares executed runs; it is not an
exact response curve. A conclusion also assumes that the problem inputs that the cases do not
record are equal for all cases.

All views use one visual language:

- An open marker, or a degree sign after a name, means a last sample purity below 1.
- Reference runs are dark grey, with diamonds.
- Dashed lines mark box runs. In the batch views, only the box run of a component batch is
  dashed, with a square.
- In a small batch, each run has its own color, line style, and marker, so that runs differ
  also in grayscale. In a large batch, colors can no longer identify runs: most runs become
  thin grey context lines, and the cost and final-value views name every run.
- Direct labels name each history at its end, spread so that no names overlap. They identify
  runs whose end markers coincide.
- Axis break: when a few start values lie far above the settled values, one axis would press
  the settled values into a thin band. The axis then breaks. The main panel shows the settled
  values, and a short panel above it shows the high values on a scale of its own. A single
  high value gets an edge mark instead: an upward arrow at the top edge, with the value above
  it.
- A count axis with large values shows thousands, and its label says so.
- The caption explains each symbol that its figure uses. The caption of a comparison view
  also names each run that the view leaves out or cannot label.

The views use the shared DesignOptPy style (:func:`designoptpy.core.plotting.style.figure_style`):
the Computer Modern font and colorblind-safe item colors. Case IDs and option names appear
exactly as typed. The ``column`` option of each public function selects the print width (see
:data:`designoptpy.core.plotting.style.COLUMN_LAYOUTS`).

The comparison and sensitivity views are unmanaged ``matplotlib.figure.Figure`` objects.
Pyplot does not register them, so a large batch does not fill the pyplot figure list, and
Python frees each one when the caller drops it. They need no closing, and ``plt.show`` does
not display them: save them with ``save_folder`` or ``Figure.savefig``. The single-run views
come from :func:`designoptpy.sso.plotting.plot_box_metrics` and
:func:`designoptpy.sso.plotting.plot_component_metrics`, which create pyplot figures for
interactive display.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import quote
from weakref import WeakSet

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex, to_rgba
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerLine2D
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator, NullFormatter
from matplotlib.transforms import (
    Bbox,
    BboxBase,
    BboxTransformTo,
    ScaledTranslation,
)
from matplotlib.typing import LineStyleType
from numpy.typing import ArrayLike

from designoptpy.core.choices import parse_choice
from designoptpy.core.plotting.figures import (
    TICK_STEPS,
    DecadeLocator,
    ItemCount,
    omission_note,
    tick_locator,
    use_exact_decimal_ticks,
)
from designoptpy.core.plotting.style import (
    COLUMN_LAYOUTS,
    ITEM_COLORS,
    MINIMUM_TEXT_SIZE,
    NEUTRAL_COLOR,
    NOTE_LINE_SPACING,
    PHASE_COLOR,
    SHAPE_RATIOS,
    TOL_BRIGHT,
    ColumnLayout,
    FigureColumn,
    column_layout,
    darker_color,
    figure_style,
    is_light_color,
    item_color,
    nearest_shape_size,
    text_color,
    text_size,
)

from ._component_orchestration import postprocess_components
from ._figure_export import _retain_figure
from .batch import (
    BatchCase,
    BatchMetricSeriesResult,
    BatchPlotFamily,
    BatchSeriesStatus,
    OptionValueSource,
    _checked_executed_options,
    _selected_positions,
    batch_box_metric_series,
    batch_component_metric_series,
    sensitivity_selections,
)
from .box import postprocess_box
from .models import (
    BoxOptimizationResult,
    BoxRunMetrics,
    BoxSsoOptions,
    ComponentOptimizationResult,
    ComponentRunMetrics,
    ComponentSsoOptions,
    OptimizationPhase,
    SsoOptimizationResult,
)

type BoxMetricsInput = BoxRunMetrics | BoxOptimizationResult
type ComponentMetricsInput = ComponentRunMetrics | ComponentOptimizationResult
type PlotOptions = Mapping[str, Any]


def _box_metrics(value: BoxMetricsInput) -> BoxRunMetrics:
    """Return box metrics as given, or postprocess an optimization result into metrics."""
    return value if isinstance(value, BoxRunMetrics) else postprocess_box(value)


def _component_metrics(value: ComponentMetricsInput) -> ComponentRunMetrics:
    """Return component metrics as given, or postprocess an optimization result into metrics."""
    return value if isinstance(value, ComponentRunMetrics) else postprocess_components(value)


def _plot_options(
    supplied: PlotOptions | None,
    defaults: Mapping[str, object],
) -> dict[str, object]:
    """Return a new keyword dictionary: ``defaults`` overridden by ``supplied`` (None adds none).

    Neither input mapping is modified.
    """
    return {**defaults, **({} if supplied is None else supplied)}


def _require_lengths(cases: Sequence[BatchCase], metrics: Sequence[object]) -> None:
    """Require a nonempty, one-to-one case/metric pairing.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases with IDs that are unique without regard to letter case.
    metrics : Sequence[object]
        Metrics or results, one per case.

    Raises
    ------
    ValueError
        If there are no cases, the lengths differ, or two IDs are equal without regard to
        letter case.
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
    """Encode a case ID or option name as one portable, distinct filename component.

    Percent-encoding keeps ASCII letters, digits, ``-``, ``_``, and ``~``, and encodes every
    other character, also ``.``, so the name cannot climb directories. A Windows reserved
    device name gets the prefix ``%52``. An encoded name longer than 180 characters becomes
    ``%54``, its first 100 characters, ``-``, and a SHA-256 hash of the identifier, so long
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
        Name between two directory separators that is safe on Windows and POSIX file
        systems.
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
    """Check every encoded export directory against the trusted export root.

    The caller runs the check before it creates any figure, so a rejected destination
    leaves no partial export.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases whose IDs and option names form the export directories.
    folder : Path | None
        Export root, or ``None`` when nothing is saved.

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


def _plot_families(
    value: Collection[BatchPlotFamily | str] | BatchPlotFamily | str,
) -> frozenset[BatchPlotFamily]:
    """Return the selected figure families of a batch plotter.

    Parameters
    ----------
    value : collection of BatchPlotFamily or str, or one BatchPlotFamily or str
        Family members or their texts. A single name is one family.

    Returns
    -------
    frozenset[BatchPlotFamily]
        The selected families; an empty collection gives an empty set.

    Raises
    ------
    TypeError
        If an entry is not a string.
    ValueError
        If an entry names no family under the choice-name rule of
        :mod:`designoptpy.core.choices`. The message names the accepted values.
    """
    entries = (value,) if isinstance(value, str) else tuple(value)
    families: set[BatchPlotFamily] = set()
    for entry in entries:
        if not isinstance(entry, str):
            raise TypeError("plot_families must contain family names")
        families.add(parse_choice(entry, BatchPlotFamily, name="plot family"))
    return frozenset(families)


def _executed_records(
    results: Sequence[object],
    executed_options: Sequence[BoxSsoOptions | ComponentSsoOptions] | None,
) -> tuple[BoxSsoOptions | ComponentSsoOptions, ...] | None:
    """Return the options that each case of a batch ran with, when they are known.

    Parameters
    ----------
    results : sequence
        Runs of the full batch, one per case: metrics or optimization results.
    executed_options : Sequence[BoxSsoOptions | ComponentSsoOptions] or None
        Executed options aligned with the full batch, or ``None``.

    Returns
    -------
    tuple of options records, or None
        ``executed_options`` when given; else ``result.options`` of every run when every run
        is an optimization result; else ``None``, so the sensitivity views read the declared
        case options.

    Notes
    -----
    In a batch run, ``result.options`` holds the executed options after the case limits,
    the record that ``BatchSsoRun.executed_options`` keeps. ``result.effective_options`` is
    not used, because it also clips ``growth_rate``: the views show a clipped start through
    the recorded first exploration growth rate instead.

    Raises
    ------
    ValueError
        If ``executed_options`` does not have one record per case.
    TypeError
        If a record is neither ``BoxSsoOptions`` nor ``ComponentSsoOptions``.
    """
    if executed_options is not None:
        return _checked_executed_options(executed_options, len(results))
    if all(isinstance(item, SsoOptimizationResult) for item in results):
        return tuple(
            cast(BoxSsoOptions | ComponentSsoOptions, cast(SsoOptimizationResult, item).options)
            for item in results
        )
    return None


def _drawn_positions(data: BatchMetricSeriesResult) -> list[int]:
    """Return the positions in ``data.series`` of the runs that are not ``unavailable``.

    A run without retained history has nothing to draw, so the views leave it out and name it
    in the caption (see :func:`_omitted_note`).
    """
    return [
        position
        for position, series in enumerate(data.series)
        if series.status is not BatchSeriesStatus.UNAVAILABLE
    ]


def _omitted_note(data: BatchMetricSeriesResult) -> tuple[str, ...]:
    """Return the caption line that names the selected runs without retained history.

    Parameters
    ----------
    data : BatchMetricSeriesResult
        Series of the selected cases and of the box run.

    Returns
    -------
    tuple[str, ...]
        ``("omitted (no retained history): <ID>, <ID>",)`` with the box run first (named
        ``box run``) and then the cases in case order; empty when every run has a history.
    """
    names = [
        *(
            ("box run",)
            if data.box_series is not None
            and data.box_series.status is BatchSeriesStatus.UNAVAILABLE
            else ()
        ),
        *(
            _identifier(series.id)
            for series in data.series
            if series.status is BatchSeriesStatus.UNAVAILABLE
        ),
    ]
    return (f"omitted (no retained history): {', '.join(names)}",) if names else ()


def _item_count(
    items: str,
    needed: Sequence[ArrayLike],
    on_log: Sequence[ArrayLike] = (),
    *,
    shared: bool = False,
) -> ItemCount:
    """Return the counts of the source items that a view draws and omits.

    Parameters
    ----------
    items : str
        Plural noun of the items, such as ``"records"``.
    needed : Sequence[ArrayLike]
        Each value that a panel needs to draw an item: one array per quantity, with one entry
        per item. An item with a nonfinite value is omitted.
    on_log : Sequence[ArrayLike], default=()
        Values on a logarithmic axis, one array per quantity, with one entry per item. An item
        with a value at or below zero is omitted.
    shared : bool, default=False
        Whether several panels draw the items.

    Returns
    -------
    ItemCount
        The counts.
    """
    finite = [np.isfinite(np.asarray(values, dtype=float).reshape(-1)) for values in needed]
    nonpositive = None
    if on_log:
        with np.errstate(invalid="ignore"):
            nonpositive = np.logical_or.reduce(
                [np.asarray(values, dtype=float).reshape(-1) <= 0.0 for values in on_log]
            )
    return ItemCount.of(items, ~np.logical_and.reduce(finite), nonpositive, shared=shared)


def _omission_lines(counts: Sequence[ItemCount]) -> tuple[str, ...]:
    """Return the omission note of a view as one caption line, or nothing without an omission.

    The note (:func:`~designoptpy.core.plotting.figures.omission_note`) is the last line of
    the caption (:func:`_caption`). So it has the size, color, and wrapping of the caption,
    and a one-column figure grows by its lines.
    """
    note = omission_note(counts)
    return (note,) if note else ()


def _last(values: np.ndarray, name: str) -> float:
    """Return the last value of a metric series; raise ValueError, naming it, if it is empty."""
    if values.size == 0:
        raise ValueError(f"cannot plot batch results with empty {name}")
    return float(values[-1])


# Above this many points per series, a marker per point hides the line: lines lose their
# markers (only the last point keeps one) and get thinner.
_DENSE_POINTS = 40
# Above this many runs, one color per run cannot be told apart: the reference runs keep a
# color, and the other runs become thin grey context lines.
_MANY_RUNS = 6
# Gap in points between the drawn edge of a mark (a run marker or a front ring) and a label
# beside it, so the white halo of the label does not touch the mark.
_LABEL_GAP = 2.5
# Line styles and markers of the colored runs of a batch. Dashed lines and squares are left
# out: they belong to the box run in the component batch views.
_LINE_STYLES: tuple[LineStyleType, ...] = ("-", "-.", ":", (0.0, (5.0, 1.5, 1.0, 1.5, 1.0, 1.5)))
# Line styles and markers of the reference runs, in order. Dashed lines belong to the box
# run. The last-value views mark every reference run with a diamond.
_REFERENCE_LINE_STYLES: tuple[LineStyleType, ...] = ("-", "-.", ":")
_REFERENCE_MARKERS = ("D", "p", "d")
# Channel factor of the line of a light color, such as Tol cyan or yellow: the darker shade
# raises the contrast of a thin line on white and keeps the hue. Markers keep the light
# color inside a darker edge.
_LINE_SHADE = 0.8
_RUN_MARKERS = ("o", "^", "v", "P", "X", "h")
# Default line styles of the box (first) and component (second) runs, one per run position,
# so runs of one method differ also without color. Box runs have dashed patterns, as the box
# run in every batch view; component runs have solid, dotted, and dash-dot-dot patterns.
_FAMILY_LINE_STYLES: tuple[tuple[LineStyleType, ...], tuple[LineStyleType, ...]] = (
    ("--", (0.0, (8.0, 3.0)), "-.", (0.0, (8.0, 2.5, 1.5, 2.5))),
    (
        "-",
        ":",
        (0.0, (5.0, 1.5, 1.0, 1.5, 1.0, 1.5)),
        (0.0, (1.0, 3.0)),
        (0.0, (5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)),
        (0.0, (3.0, 1.0, 1.0, 1.0)),
    ),
)
# Default markers of the box (first) and component (second) runs, one per run position, so
# runs of one method differ also without color.
_FAMILY_MARKERS = (("s", "D", "P", "X", "p", "d"), ("o", "^", "v", "h", "<", ">"))
# Upper limit of the measure-ratio axis; larger ratios are marked on the top edge.
_RATIO_CAP = 2.0
# Boundary line of the consolidation shading.
_PHASE_EDGE_COLOR = "#8c8c8c"
# Marker sizes of equal area: a square, diamond, or triangle of the same nominal size looks
# larger or smaller than a circle.
_MARKER_SIZES = {
    "o": 6.0,
    "s": 5.3,
    "D": 5.0,
    "d": 6.0,
    "^": 6.6,
    "v": 6.6,
    "<": 6.6,
    ">": 6.6,
    "P": 6.0,
    "X": 6.0,
    "h": 6.0,
    "p": 6.2,
}
# Dark grey of a reference run in the final-value views: a run that the others are compared
# to, not a good or bad result.
_REFERENCE_RUN_COLOR = "#222222"
# Role suffixes that the history views add to a case ID in a legend label. The end labels
# remove exactly these, so a case ID that contains " (" keeps its full name.
_REFERENCE_SUFFIX = " (reference)"
_NON_DOMINATED_SUFFIX = " (non-dominated)"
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


def _label_color(style: Mapping[str, Any]) -> str:
    """Return the text color of a run name: a shade of the run color with 4.5:1 contrast on white.

    A light run color keeps its marker face and gets a darker line (``_line_shade``). Text
    needs more contrast than a line, so it starts from a 0.6 shade of a light face, else from
    the line color. :func:`~designoptpy.core.plotting.style.text_color` then darkens it to a
    4.5:1 contrast on white: periwinkle ``#8888EE`` (3.1:1) becomes ``#6363AD``.
    """
    # A style can hold a color name or an RGB tuple; to_hex accepts both.
    face = to_hex(style.get("markerfacecolor", style["color"]))
    red, green, blue, _ = to_rgba(style["color"])
    return text_color(darker_color(face, 0.6) if is_light_color(face) else (red, green, blue))


def _line_shade(color: str) -> str:
    """Return the line color of ``color``: its darker shade (``_LINE_SHADE``) when it is light."""
    return to_hex(darker_color(color, _LINE_SHADE)) if is_light_color(color) else color


def _identifier(text: str) -> str:
    """Return a case ID or option name as figure text that reads exactly as typed.

    The Computer Modern text font (``cmr10``) draws ``_``, ``{``, ``}``, ``~``, ``<``,
    ``>``, ``|``, ``\\``, ``^``, and ``"`` as other glyphs, and ``$`` starts mathematical
    text. The result draws these characters as mathematical text, which has the right
    glyphs, such as ``growth$\\_$rate``. A character that cannot be printed, such as a
    control character, becomes ``?``.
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
        Plain text such as ``"0.466"``, ``"1230"``, or ``"1000"`` (for 999.5) for zero and
        magnitudes from 0.001 to below 10 000; otherwise mathematical text such as
        ``"$2.37 \\times 10^{-5}$"``. ``"nan"`` for a number that is not finite.

    Notes
    -----
    The ``g`` format switches to e notation when the rounded value reaches 1000, also for a
    value from 999.5 to below 1000. The rounded value therefore decides the form: a value
    below 10 000 that rounds to 1000 or more is written as that whole number.
    """
    if not np.isfinite(value):
        return "nan"
    rounded = float(f"{value:.3g}")
    if abs(value) < 1e4 and abs(rounded) >= 1e3:
        # Three significant digits of a value that rounds to 1000 or more, written without e
        # notation.
        return f"{rounded:.0f}"
    if value == 0.0 or 1e-3 <= abs(value) < 1e4:
        return f"{value:#.3g}".rstrip(".")
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"${mantissa} \times 10^{{{int(exponent)}}}$"


def _time_unit(longest: float) -> tuple[float, str]:
    """Return the factor from seconds to a display unit, and the unit, for ``longest`` seconds.

    The unit is microseconds below one millisecond, milliseconds below one second, minutes
    from two minutes on, and seconds otherwise (also for zero or a value that is not finite).
    """
    if np.isfinite(longest) and 0.0 < longest < 1e-3:
        return 1e6, "μs"
    if np.isfinite(longest) and 0.0 < longest < 1.0:
        return 1000.0, "ms"
    if np.isfinite(longest) and longest >= 120.0:
        return 1.0 / 60.0, "min"
    return 1.0, "s"


# Print width of the figures that are being drawn (see _print_width). The default is the
# full width, so a helper called outside a batch function draws its full-width sizes.
_LAYOUT: ContextVar[ColumnLayout] = ContextVar("_LAYOUT", default=COLUMN_LAYOUTS["full"])
# Full-width figures drawn as golden landscapes (see _new_figure): their legends and captions
# take room from the axes, so the saved image keeps its shape.
_FIXED_SHAPES: WeakSet[Figure] = WeakSet()


@contextmanager
def _print_width(column: FigureColumn) -> Iterator[ColumnLayout]:
    """Draw the figures of a block for one print width: style settings and explicit sizes.

    Parameters
    ----------
    column : {"full", "single"}
        Print width (see :data:`designoptpy.core.plotting.style.COLUMN_LAYOUTS`).

    Yields
    ------
    ColumnLayout
        Sizes of the print width. Inside the block, the Matplotlib settings are those of
        ``figure_style(column=column)``, so :func:`designoptpy.core.plotting.style.text_size`
        gives the text sizes of the print width, and :func:`_line`, :func:`_mark`, and
        :func:`_figure_size` scale the explicit sizes of this module to it.

    Raises
    ------
    ValueError
        If ``column`` is neither ``"full"`` nor ``"single"``.

    Notes
    -----
    The style settings (rcParams) scale the text sizes and the sizes that Matplotlib chooses
    itself. Line widths and marker sizes of the batch views are often explicit, for example
    the thin reference lines. The helpers read the active print width from a context
    variable, so every function of the module scales its explicit sizes the same way without
    a layout argument. The block resets the variable when it ends, also after an error.
    """
    layout = column_layout(column)
    token = _LAYOUT.set(layout)
    try:
        with plt.rc_context(figure_style(column=column)):
            yield layout
    finally:
        _LAYOUT.reset(token)


def _one_column() -> bool:
    """Return True inside ``_print_width("single")``; False at the full width or outside a block.

    Layout choices that do not follow from a scale factor, such as fewer panels per row, use it.
    """
    return _LAYOUT.get().width < COLUMN_LAYOUTS["full"].width


def _line(width: float) -> float:
    """Return a full-width line width in points times the scale of the print width."""
    return width * _LAYOUT.get().scale


def _mark(size: float) -> float:
    """Return a full-width marker or arrowhead size in points times the print-width scale."""
    return size * _LAYOUT.get().scale


def _figure_size(
    width: float, height: float, single_height: float, *, minimum_height: float = 0.0
) -> tuple[float, float]:
    """Return the figure size in inches for the active print width.

    Parameters
    ----------
    width, height : float
        Figure size of the full-width view, in inches.
    single_height : float
        Height of the axes of the one-column view with their tick and axis labels, in
        inches. The legend and the caption add their own height (see :func:`_grow`), because
        they take more lines at the narrower width, and their number varies.
    minimum_height : float, default=0.0
        Full-width height in inches below which the content does not fit.

    Returns
    -------
    tuple of float
        At the full width, ``width`` and the height of the figure shape nearest to
        ``(width, height)`` among the shapes at least ``minimum_height`` high (see
        :func:`designoptpy.core.plotting.style.nearest_shape_size`): the rows scale to fill
        that shape. At one column, the one-column width and ``single_height``.
    """
    if _one_column():
        return _LAYOUT.get().width, single_height
    return nearest_shape_size(width, height, minimum_height=minimum_height)


def _panel_label(text: str) -> str:
    """Return the axis label of a narrow side-by-side panel for the active print width.

    Parameters
    ----------
    text : str
        Axis label, possibly with mathematical text such as ``$V / V_\\mathrm{box}$`` and
        line breaks.

    Returns
    -------
    str
        ``text`` unchanged at the full width. At one column, each line wraps at 14
        characters, so a label stays under its panel of about 0.8 inch and does not run
        into the label of the next panel. Mathematical text is never split.
    """
    if not _one_column():
        return text
    lines: list[str] = []
    for line in text.split("\n"):
        # A no-break space inside mathematical text keeps the expression on one line.
        kept = re.sub(r"\$[^$]*\$", lambda match: match.group(0).replace(" ", "\u00a0"), line)
        parts = textwrap.wrap(kept, 14, break_long_words=False, break_on_hyphens=False)
        lines.extend(part.replace("\u00a0", " ") for part in parts or [""])
    return "\n".join(lines)


def _new_figure(
    rows: int = 1,
    columns: int = 1,
    *,
    size: tuple[float, float] | None = None,
    height_ratios: Sequence[float] | None = None,
    width_ratios: Sequence[float] | None = None,
    sharex: bool | Literal["row", "col"] = True,
    sharey: bool | Literal["row", "col"] = False,
    landscape: bool = False,
) -> tuple[Figure, list[Axes]]:
    """Create one unmanaged figure with a grid of axes in the DesignOptPy style.

    Call it inside :func:`_print_width`: the figure and its axes take the font, sizes, and
    constrained layout of that context when they are created. The figure has an Agg canvas,
    so that the legend width can be measured before the figure is saved.

    Parameters
    ----------
    rows, columns : int, default=1
        Grid of axes.
    size : tuple of float or None, default=None
        Figure width and height in inches; ``None`` keeps the default of the print width
        (6.4 by 3.955 inches at the full width). Ignored at the full width when ``landscape``
        is true.
    height_ratios : sequence of float or None, default=None
        Relative row heights from top to bottom; ``None`` gives equal heights.
    width_ratios : sequence of float or None, default=None
        Relative column widths from left to right; ``None`` gives equal widths.
    sharex : bool or {"row", "col"}, default=True
        Whether the axes share the horizontal coordinate.
    sharey : bool or {"row", "col"}, default=False
        Whether the axes share the vertical coordinate.
    landscape : bool, default=False
        At the full width, draw a golden landscape
        (:func:`designoptpy.core.plotting.style.figure_size`) whose size stays fixed: the
        legend and the caption take their room from the axes, so the saved image keeps the
        golden shape. For views with one or two rows of axes. At one column, the figure takes
        ``size`` and grows by its legend and caption (see :func:`_grow`), because a 2.1-inch
        golden frame would leave the axes almost no height.

    Returns
    -------
    tuple of (Figure, list of Axes)
        The figure and its axes in row-major order.
    """
    fixed_shape = landscape and not _one_column()
    layout = _LAYOUT.get()
    figure = Figure(figsize=(layout.width, layout.height) if fixed_shape else size)
    if fixed_shape:
        _FIXED_SHAPES.add(figure)
    FigureCanvasAgg(figure)
    grid = figure.subplots(
        rows,
        columns,
        sharex=sharex,
        sharey=sharey,
        squeeze=False,
        gridspec_kw={
            **({} if height_ratios is None else {"height_ratios": list(height_ratios)}),
            **({} if width_ratios is None else {"width_ratios": list(width_ratios)}),
        },
    )
    axes = [cast(Axes, grid[row, column]) for row in range(rows) for column in range(columns)]
    for axis in axes:
        # Tick labels made after the style context ends copy this font.
        axis.tick_params(labelfontfamily="cmr10")
    return figure, axes


class _MarkerBesideText(HandlerLine2D):
    """Legend handler that draws a marker-only key at the right end of the key, beside its text.

    A legend gives every key one length, which the dash patterns of the other keys need; a
    lone marker in the middle of that length would stand far from its text.
    """

    def get_xdata(
        self,
        legend: Legend,
        xdescent: float,
        ydescent: float,
        width: float,
        height: float,
        fontsize: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the key coordinates, all at the marker, half a font size from the key end.

        The key draws no line, and with one legend point Matplotlib marks the middle of the
        line coordinates, so the line coordinates collapse to the marker position.
        """
        marker = -xdescent + width - 0.5 * fontsize
        return np.asarray([marker, marker]), np.asarray([marker])


def _marker_handlers(handles: Sequence[Artist]) -> dict[Artist, HandlerLine2D]:
    """Return a :class:`_MarkerBesideText` handler for each marker-only key of ``handles``."""
    return {
        handle: _MarkerBesideText()
        for handle in handles
        if isinstance(handle, Line2D)
        and str(handle.get_linestyle()) in ("None", "none", "", " ")
        and str(handle.get_marker()) not in ("None", "none", "", " ")
    }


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

    Notes
    -----
    The legend first takes one row; it loses one column at a time until its drawn width,
    measured with the canvas renderer, fits 97 % of the figure width. Matplotlib fills a
    legend column by column, so the entries are reordered (with blank padding) to read row
    by row, in the given order. When only the plain column order fits a column count, that
    order is kept. A marker-only key stands at the right end of its key, beside its text
    (see :class:`_MarkerBesideText`). The notes form a caption below the axes, so long
    explanations do not widen the legend. At one column, the keys are shorter, and the
    figure grows by the height of the legend and the caption (see :func:`_grow`), so the
    axes keep their height.
    """
    # Long keys show a whole dash pattern on each side of the marker; keys of markers or
    # solid lines alone stay short, so the legend keeps fewer rows. One column has room
    # for shorter keys only; the thinner lines there also have shorter dashes.
    patterned = any(
        isinstance(handle, Line2D)
        and str(handle.get_linestyle()) not in ("-", "None", "none", "", " ")
        for handle in handles
    )
    narrow = _one_column()
    key_length = (2.6 if narrow else 3.4) if patterned else (1.6 if narrow else 2.2)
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
                columnspacing=0.8 if narrow else None,
                handlelength=key_length,
                handler_map=_marker_handlers(ordered),
            )
            if columns == 1 or legend.get_window_extent().width <= 0.97 * figure.bbox.width:
                fitted = True
                break
            legend.remove()
        if fitted:
            _grow(figure, legend.get_window_extent().height / figure.dpi)
            break
    _caption(figure, notes)


def _caption(figure: Figure, notes: Sequence[str]) -> None:
    """Write short notes as a caption below the axes, or replace an earlier caption.

    At one column, the figure grows by the added caption lines (see :func:`_grow`). Empty
    ``notes`` change nothing.

    Parameters
    ----------
    figure : Figure
        Figure to annotate.
    notes : sequence of str
        Explanations, one per line; long notes wrap clause by clause at the figure width
        (about 96 characters at the full width and 64 at one column; see
        :func:`designoptpy.sso.plotting._wrapped`), so the caption never runs past the figure
        edges.
    """
    if notes:
        # The line holds fewer characters on a narrower figure and more with smaller text: a
        # character is about 0.48 text sizes wide.
        size = text_size("note")
        characters = int(72.0 * _LAYOUT.get().width / (0.48 * size))
        from .plotting import _wrapped

        # A no-break space keeps a name and its method, such as "v2 (component)", on one line.
        lines = [
            line.replace("\u00a0", " ")
            for note in notes
            for line in _wrapped(note.replace(" (", "\u00a0("), characters).split("\n")
        ]
        # A caption that replaces an earlier one adds only its extra lines; a new caption
        # also adds the gap above it.
        earlier = figure.get_supxlabel()
        added = len(lines) - (len(earlier.split("\n")) if earlier else 0)
        figure.supxlabel(
            "\n".join(lines), fontsize=size, color=NEUTRAL_COLOR, linespacing=NOTE_LINE_SPACING
        )
        _grow(figure, added * NOTE_LINE_SPACING * size / 72.0, gap=not earlier)


def _grow(figure: Figure, height: float, *, gap: bool = True) -> None:
    """Make a one-column figure taller by the height of a text block above or below the axes.

    A full-width figure keeps its size: its height already includes the room for the legend
    and the caption, or, for a golden landscape (see :func:`_new_figure`), the legend and the
    caption take room from the axes.

    Parameters
    ----------
    figure : Figure
        Figure that has just received the text block, such as a legend or a caption.
    height : float
        Height of the block in inches; negative for a block that lost lines.
    gap : bool, default=True
        Whether to add the layout gap of a new block (0.1 inch).

    Notes
    -----
    The legend and the caption of a one-column figure take more lines than at the full
    width, and their number depends on the run names and notes. The one-column sizes of
    :func:`_figure_size` therefore hold the axes and their labels only, and each text
    block adds its own height. The constrained layout then gives the axes the same height
    for any legend and caption.
    """
    if _one_column():
        added = height + (0.1 if gap else 0.0)
        figure.set_size_inches(figure.get_figwidth(), figure.get_figheight() + added)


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

    Notes
    -----
    The legend first tries one row. Then it tries one row per group, so the box runs read
    as one line and the component runs as the next. Then each extra row lets every group
    fill fewer columns, until the drawn width fits 97 % of the figure width. A group never
    shares a column with another group, so a reader finds all box runs in one block and
    all component runs in the next. Groups that start with a header keep each group in one
    column below its header instead: a group spread over several columns would leave its
    header above only one of them. At one column, side-by-side groups leave most rows
    half empty, so after one row per group the groups stand one above the other: each group
    fills its own rows of a shared column count, which drops by one until the legend fits.
    The keys are shorter there, and the figure grows by the height of the legend and the
    caption (see :func:`_grow`).
    """
    used = [list(group) for group in groups if group]
    tallest = max((len(group) for group in used), default=0)
    blank = Line2D([], [], linestyle="none", label="")
    narrow = _one_column()

    def stacked(columns: int) -> tuple[list[Artist], int]:
        """Return the entries of groups that stand one above the other, in legend order.

        Parameters
        ----------
        columns : int
            Legend columns; each group fills whole rows of this many entries.

        Returns
        -------
        tuple of (list of Artist, int)
            The entries with blank padding, listed column by column, because Matplotlib
            fills a legend column by column; and the column count.

        Notes
        -----
        A group header (an entry without line and marker, such as "box runs:") keeps the
        first column of its group alone, so the entries of a group that takes more than one
        row stand to the right of the header, not below it.
        """
        grid: list[list[Artist]] = []
        for group in used:
            header = (
                isinstance(group[0], Line2D)
                and str(group[0].get_linestyle()) in ("None", "none")
                and str(group[0].get_marker()) in ("None", "none")
                and len(group) > columns
                and columns > 1
            )
            entries = group[1:] if header else group
            width = columns - 1 if header else columns
            for start in range(0, len(entries), width):
                row = [*entries[start : start + width], *([blank] * (start + width - len(entries)))]
                grid.append(([group[0] if start == 0 else blank] if header else []) + row)
        return [grid[row][column] for column in range(columns) for row in range(len(grid))], columns

    headed = any(
        isinstance(group[0], Line2D)
        and str(group[0].get_linestyle()) in ("None", "none")
        and str(group[0].get_marker()) in ("None", "none")
        for group in used
    )
    layouts: list[tuple[list[Artist], int]] = []
    for rows in range(1, tallest + 1):
        if headed and 1 < rows < tallest:
            continue
        ordered: list[Artist] = []
        for group in used:
            span = -(-len(group) // rows)
            ordered.extend(group)
            ordered.extend(blank for _ in range(span * rows - len(group)))
        layouts.append((ordered, sum(-(-len(group) // rows) for group in used)))
        if rows == 1 and len(used) > 1:
            # One row per group: the grid of groups (rows) and positions (columns).
            layouts.append(stacked(tallest))
            if narrow:
                layouts.extend(stacked(columns) for columns in range(tallest - 1, 0, -1))
    for position, (ordered, columns) in enumerate(layouts):
        legend = figure.legend(
            handles=ordered,
            labels=[str(handle.get_label()) for handle in ordered],
            loc="outside upper center",
            ncols=columns,
            frameon=False,
            borderpad=0.1,
            columnspacing=0.6,
            # Long keys show a whole dash pattern on each side of the marker, also for the
            # thicker lines of dense histories, whose dashes scale with the line width.
            handlelength=2.6 if narrow else 3.4,
            handler_map=_marker_handlers(ordered),
        )
        if (
            position == len(layouts) - 1
            or legend.get_window_extent().width <= 0.97 * figure.bbox.width
        ):
            _grow(figure, legend.get_window_extent().height / figure.dpi)
            break
        legend.remove()
    _caption(figure, notes)


def _fraction_axis(axis: Axes, which: str = "y") -> None:
    """Fix a purity axis to ``[0, 1.05]`` with ticks at 0, 0.5, and 1.

    ``which`` names the coordinate to fix: ``"x"`` or ``"y"``.
    """
    if which == "x":
        axis.set_xlim(0.0, 1.05)
        axis.set_xticks((0.0, 0.5, 1.0))
    else:
        axis.set_ylim(0.0, 1.05)
        axis.set_yticks((0.0, 0.5, 1.0))


def _log_if_wide(axis: Axes, values: Sequence[np.ndarray], which: str = "y") -> None:
    """Give the ``"x"`` or ``"y"`` coordinate a logarithmic scale when :func:`_is_wide` holds."""
    if _is_wide(values):
        _set_log_scale(axis, which)


def _set_log_scale(axis: Axes, which: str = "y") -> None:
    """Make the ``"x"`` or ``"y"`` coordinate logarithmic, with decades at one round step.

    The decades are those whose exponents are multiples of a step of 1, 2, or 5 times a power
    of ten (:class:`~designoptpy.core.plotting.figures.DecadeLocator`), as in the point views.
    """
    (axis.set_xscale if which == "x" else axis.set_yscale)("log")
    target = axis.xaxis if which == "x" else axis.yaxis
    target.set_major_locator(DecadeLocator())
    target.set_minor_locator(DecadeLocator(minor=True))


def _is_wide(values: Sequence[np.ndarray]) -> bool:
    """Return whether the finite plotted values are all positive and span over 100 times.

    The largest value then exceeds 100 times the smallest, and a linear axis would press the
    small values onto zero.
    """
    finite = [np.asarray(item, dtype=float) for item in values]
    finite = [item[np.isfinite(item)] for item in finite]
    joined = np.concatenate(finite) if finite else np.empty(0)
    return bool(joined.size and float(joined.min()) > 0.0 and joined.max() / joined.min() > 100.0)


def _last_values(series: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Return, per series, an array with its last finite value (empty without one).

    The scale of a cross-run history follows these values. A run often starts from a tiny
    box, so its first measures are orders of magnitude smaller than the values it reaches.
    """
    output: list[np.ndarray] = []
    for item in series:
        values = np.asarray(item, dtype=float)
        output.append(values[np.isfinite(values)][-1:])
    return output


def _reference_indices(cases: Sequence[BatchCase]) -> list[int]:
    """Return the positions, in case order, of the reference runs (see the module docstring)."""
    named = {case.reference_id for case in cases if case.reference_id}
    return [index for index, case in enumerate(cases) if case.id in named]


def _minimum_span(axis: Axes, values: Sequence[float], which: str = "y") -> None:
    """Widen a linear ``"x"`` or ``"y"`` axis to span at least 10 % of the values' magnitude.

    Without this, a 2 % difference between runs fills the whole axis and looks large. A
    logarithmic axis, or values without a finite entry, change nothing.
    """
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return
    scale_name = axis.get_xscale() if which == "x" else axis.get_yscale()
    if scale_name != "linear":
        return
    low, high = axis.get_xlim() if which == "x" else axis.get_ylim()
    # Halving each end first keeps the sum of two measures near 1e308 finite.
    center = 0.5 * float(finite.min()) + 0.5 * float(finite.max())
    span = 0.10 * max(abs(center), float(np.abs(finite).max()))
    if span <= 0.0 or high - low >= span:
        return
    limits = (center - 0.5 * span, center + 0.5 * span)
    (axis.set_xlim if which == "x" else axis.set_ylim)(*limits)


type Curve = tuple[np.ndarray, np.ndarray, Mapping[str, Any]]


def _peak_break(curves: Sequence[Curve]) -> tuple[float, float] | None:
    """Return where to break a linear history axis so that start peaks stay readable.

    Parameters
    ----------
    curves : sequence of (numpy.ndarray, numpy.ndarray, Mapping)
        Horizontal and vertical coordinates and the line settings of each drawn series.

    Returns
    -------
    tuple of (float, float) or None
        The break value and the largest value, or ``None`` when one axis shows all values
        well.

    Notes
    -----
    The first growth steps of a run can overshoot to several times the measure that the
    run then keeps, for one or two iterations (see the axis break in the module docstring).
    The settled top is the 98th percentile of the values of all series after their first
    tenth (at least the first two values), where these start peaks lie. When the largest
    value exceeds 1.6 times the settled top, the axis breaks in the lowest clear gap between
    two neighboring values at or above the settled top (see :func:`_widest_gap`); the break
    value is the value just below that gap. Dense histories, which mark only their last
    point, break at 1.1 times the 99.5th percentile of the later values instead, because no
    marker needs room there.
    """
    series = [np.asarray(y, dtype=float) for _, y, _ in curves]
    later = [values[max(2, -(-values.size // 10)) :] for values in series]
    later = [values[np.isfinite(values)] for values in later]
    later = [values for values in later if values.size]
    finite = [values[np.isfinite(values)] for values in series]
    finite = [values for values in finite if values.size]
    if not later:
        return None
    # The 98th percentile of the later values: a few late excursions of single runs do not
    # set the scale of all runs; they move to the peak panel and stay visible there.
    pooled = np.concatenate(later)
    settled = float(np.percentile(pooled, 98.0))
    if float(pooled.max()) <= 1.15 * settled:
        # The largest later value is close: the settled band keeps all its values.
        settled = float(pooled.max())
    largest = max(float(values.max()) for values in finite)
    if settled <= 0.0 or largest <= 1.6 * settled:
        return None
    if all(_last_only(style.get("markevery")) for _, _, style in curves):
        # Dense histories mark only their last point, so no marker needs room at the break:
        # it sits just above nearly all later values (99.5th percentile), which keeps their
        # detail and leaves no stubs of ordinary fluctuations in the peak panel.
        top = float(np.percentile(np.concatenate(later), 99.5))
        return (1.1 * top, largest) if largest > 1.6 * top else None
    return _widest_gap(finite, settled), largest


def _last_only(every: object) -> bool:
    """Return whether a ``markevery`` setting marks only the last point.

    Parameters
    ----------
    every : object
        A Matplotlib ``markevery`` value: ``None``, an int, a slice, a float, or a sequence
        or array of indices.

    Returns
    -------
    bool
        True only for the index list ``[-1]``, the setting of dense histories.
    """
    if isinstance(every, (list, tuple, np.ndarray)):
        indices = np.asarray(every).ravel()
        return indices.size == 1 and indices.dtype.kind in "iu" and int(indices[0]) == -1
    return False


def _marked_points(every: object, values: np.ndarray) -> np.ndarray:
    """Return the positions of the points that a ``markevery`` setting marks.

    Parameters
    ----------
    every : object
        A Matplotlib ``markevery`` value.
    values : numpy.ndarray
        Plotted values; points that are not finite carry no marker.

    Returns
    -------
    numpy.ndarray
        Positions in increasing order. ``None`` marks every finite point; ``[-1]`` marks the
        last finite point, so a history that ends in unrecorded values keeps its marker; a
        positive int n marks every n-th point; a sequence of integer indices marks those
        points; any other setting (a slice or a float) marks every finite point.
    """
    finite = np.flatnonzero(np.isfinite(values))
    if every is None:
        return finite
    if _last_only(every):
        return finite[-1:]
    if isinstance(every, (int, np.integer)) and not isinstance(every, bool) and every > 0:
        selected = np.arange(0, values.size, int(every))
    elif isinstance(every, (list, tuple, np.ndarray)) and np.asarray(every).dtype.kind in "iu":
        indices = np.asarray(every, dtype=int).ravel()
        selected = np.unique(
            indices[(indices >= -values.size) & (indices < values.size)] % max(values.size, 1)
        )
    else:
        return finite
    return np.asarray([index for index in selected if np.isfinite(values[index])], dtype=int)


def _widest_gap(values: Sequence[np.ndarray], base: float) -> float:
    """Return the value just below the lowest clear gap between values above a base value.

    Parameters
    ----------
    values : sequence of numpy.ndarray
        Finite plotted values.
    base : float
        Positive smallest value that the break may follow.

    Returns
    -------
    float
        The value below the lowest gap in which the next value is at least 1.25 times the
        one before (a clear gap, with room for whole markers on both sides); the value below
        the widest gap when no such gap exists; ``base`` when fewer than two values lie at
        or above it.

    Notes
    -----
    The lowest clear gap keeps the main panel as short as possible, so the settled values
    keep their detail; a wider gap higher up would stretch the main panel to the peaks.
    """
    upper = np.unique(np.concatenate([np.asarray(item, dtype=float) for item in values]))
    upper = upper[upper >= base]
    if upper.size < 2:
        return base
    ratios = upper[1:] / upper[:-1]
    clear = np.flatnonzero(ratios >= 1.25)
    return float(upper[int(clear[0]) if clear.size else int(np.argmax(ratios))])


def _break_axes(strip: Axes, main: Axes, threshold: float, values: Sequence[np.ndarray]) -> str:
    """Join a short peak panel above a history axis into one broken vertical axis.

    Parameters
    ----------
    strip : Axes
        Short panel above ``main`` that shares its horizontal coordinate and holds the same
        lines.
    main : Axes
        History axes, with its bottom limit already set.
    threshold : float
        Break value: ``main`` shows the values up to it, ``strip`` the values above it.
    values : sequence of numpy.ndarray
        Finite plotted values of every series.

    Returns
    -------
    str
        Caption line that explains the break.

    Notes
    -----
    The limits leave room for whole markers: ``main`` ends a little above its largest value,
    and ``strip`` starts a little below its smallest value, but never at or below the break
    value. So every point keeps its marker in its own panel, also next to the break, and no
    line between two values below the break enters the strip. Both panels have their own
    scale; the strip uses a logarithmic scale when its values span more than a factor of
    ten. Two short diagonal strokes at each end of the broken edge mark the break, the
    usual sign of a broken axis.
    """
    joined = np.concatenate([np.asarray(item, dtype=float) for item in values])
    lower = joined[joined <= threshold]
    upper = joined[joined > threshold]
    largest = float(upper.max())
    bottom = main.get_ylim()[0]
    below_top = float(lower.max()) if lower.size else threshold
    main.set_ylim(top=below_top + 0.05 * (below_top - bottom))
    smallest = float(upper.min())
    if largest > 10.0 * smallest:
        _set_log_scale(strip)
        # Values over a factor of ten apart put a labeled decade in the strip; labels at the
        # minor ticks would crowd the short panel.
        strip.yaxis.set_minor_formatter(NullFormatter())
        strip.set_ylim(max(smallest / 1.3, threshold + 0.5 * (smallest - threshold)), largest * 1.3)
    else:
        spread = largest - smallest if largest > smallest else 0.2 * smallest
        low = max(smallest - 0.15 * spread, threshold + 0.5 * (smallest - threshold))
        top = largest + 0.1 * spread
        strip.set_ylim(low, top)
        # Round ticks (steps of 1, 2, or 5) inside the short panel give it a readable
        # scale. The lowest tick keeps an eighth of the panel height from the bottom, so its
        # label clears the break mark. Labels whose distance is less than about 1.3 text
        # heights would touch: then only the lowest and the highest tick are kept, or the
        # highest alone.
        ticks = MaxNLocator(nbins=4, steps=[1, 2, 5, 10]).tick_values(low, top)
        inside = [
            float(tick)
            for tick in ticks
            if low + 0.12 * (top - low) <= tick <= top - 0.02 * (top - low)
        ]
        figure = cast(Figure, strip.get_figure(root=True))
        # The panel height before the final layout, in points; the layout changes it little.
        figure.draw_without_rendering()
        panel_points = strip.get_window_extent().height * 72.0 / figure.dpi
        label_size = strip.yaxis.get_major_ticks()[0].label1.get_fontsize()
        closest = 1.3 * float(label_size) / max(panel_points, 1.0)
        if len(inside) > 2 and (inside[1] - inside[0]) / (top - low) < closest:
            inside = [inside[0], inside[-1]]
        if len(inside) > 1 and (inside[-1] - inside[0]) / (top - low) < closest:
            inside = inside[-1:]
        strip.set_yticks(inside)
    strip.spines["bottom"].set_visible(False)
    strip.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    main.spines["top"].set_visible(False)
    # A marker of two short parallel diagonal strokes, centered on the spine end, keeps its
    # shape for any panel height. DesignOptRs draws the same mark: strokes 8 by 6 units,
    # 4 units apart, in a 10-unit marker.
    stroke: dict[str, Any] = {
        "marker": MplPath(
            [(-4.0, -1.0), (4.0, 5.0), (-4.0, -5.0), (4.0, 1.0)],
            [MplPath.MOVETO, MplPath.LINETO, MplPath.MOVETO, MplPath.LINETO],
        ),
        "markersize": _mark(7.2),
        "linestyle": "none",
        "color": "#222222",
        "markerfacecolor": "none",
        "markeredgecolor": "#222222",
        "markeredgewidth": _line(0.8),
        "clip_on": False,
        "zorder": 6,
        "label": "_nolegend_",
    }
    # Strokes on both sides mark the break across the whole panel width.
    for side in (0.0, 1.0):
        strip.plot([side], [0.0], transform=strip.transAxes, **stroke)
        main.plot([side], [1.0], transform=main.transAxes, **stroke)
    return (
        f"axis break: values above {_number(threshold)} in the upper panel "
        f"(largest {_number(largest)})"
    )


def _plot_curve(
    axis: Axes,
    x: np.ndarray,
    y: np.ndarray,
    style: Mapping[str, Any],
    *,
    low: float = -np.inf,
    high: float = np.inf,
    taken: set[tuple[float, float]] | None = None,
) -> bool:
    """Draw one history line and mark only the points that lie in a value range.

    Parameters
    ----------
    axis : Axes
        Axes to draw into.
    x, y : numpy.ndarray
        Coordinates of the history.
    style : Mapping[str, Any]
        Line settings, with the optional ``marker`` and ``markevery`` entries.
    low, high : float, default=-inf, inf
        Value range of the panel. Points outside it keep their line but get no marker.
    taken : set of (float, float) or None, default=None
        Points that earlier curves of the panel marked. This curve leaves out every second
        marker on them and adds its own marked points.

    Returns
    -------
    bool
        True when the curve left out a marker on a point of ``taken``; the caption then
        needs :data:`_ALTERNATE_NOTE`.

    Notes
    -----
    Runs with equal values share their points: a marker on top would hide every marker
    below. With ``taken``, the markers of such runs alternate along the shared points, so
    each run shows its marker at every second point. The line is drawn without markers, so
    its legend key and color stay those of ``style``. The markers are drawn on their own at
    the points that ``markevery`` selects.
    ``markevery=[-1]`` (dense histories) selects the last finite point, so a history that
    ends in unrecorded values, such as the growth rate during consolidation, still shows the
    marker of its legend key.
    """
    values = np.asarray(y, dtype=float)
    axis.plot(x, values, **{**style, "marker": "none"})
    marker = style.get("marker")
    if marker in (None, "none", "", " ") or not values.size:
        return False
    selected = np.asarray(
        [
            index
            for index in _marked_points(style.get("markevery"), values)
            if low <= values[index] <= high
        ],
        dtype=int,
    )
    alternated = False
    if taken is not None:
        points = [(float(np.asarray(x)[index]), float(values[index])) for index in selected]
        shared = np.asarray([point in taken for point in points], dtype=bool)
        # The first shared point shows this run, the next one the earlier run, and so on.
        drop = shared & (np.cumsum(shared) % 2 == 0)
        taken.update(points)
        selected = selected[~drop]
        alternated = bool(drop.any())
    if selected.size:
        axis.plot(
            np.asarray(x)[selected],
            values[selected],
            **{**style, "linestyle": "none", "markevery": None, "label": "_nolegend_"},
        )
    return alternated


# A point without a marker could be read as a missing iteration: the caption says it is not.
_ALTERNATE_NOTE = (
    "runs with equal values alternate their markers; an unmarked point is still recorded"
)


_DEGREE_NOTE = r"$^{\circ}$ after a name: last sample purity below 1"


def _open_name(name: str, purity: np.ndarray, *, method_tag: bool = True) -> str:
    """Return a run name with a degree sign when the last sample purity is below 1.

    Parameters
    ----------
    name : str
        Run name, possibly with a method tag in parentheses, such as ``"v1 (comp.)"``.
    purity : numpy.ndarray
        Sample purity of the run in each iteration; an empty history or an unavailable
        (not finite) last purity adds no sign.
    method_tag : bool, default=True
        True when a final part in parentheses is a method tag. False when ``name`` is a whole
        case ID, which can itself end in parentheses; the sign then follows the whole name.

    Returns
    -------
    str
        The name with ``°`` directly after the run name and before a method tag, such as
        ``"v1° (comp.)"``, or the name unchanged.

    Notes
    -----
    The degree sign carries the open-marker meaning into text, so it stays readable when the
    open end marker hides under the marker of another run.
    """
    # An unavailable last purity is not "below 1": it gets no sign.
    if not purity.size or not np.isfinite(purity[-1]) or float(purity[-1]) >= 1.0:
        return name
    tagged = method_tag and name.endswith(")")
    base, separator, tag = name.rpartition(" (") if tagged else (name, "", "")
    return base + r"$^{\circ}$" + separator + tag


def _end_labels(
    axis: Axes,
    entries: Sequence[tuple[float, float, str, str]],
    obstacles: Sequence[tuple[np.ndarray, np.ndarray]] = (),
) -> None:
    """Name each history at its end, spread so that no names overlap.

    Parameters
    ----------
    axis : Axes
        History axes with final limits.
    entries : sequence of (float, float, str, str)
        Last point (horizontal and vertical position), name, and color of each history.
        Points outside the vertical limits are skipped.
    obstacles : sequence of (numpy.ndarray, numpy.ndarray), default=()
        Drawn lines (positions and values) that a name should not cover, such as the named
        histories.

    Notes
    -----
    These are the direct labels of the module docstring. Each name stands just right of its
    history's end, at the height of that end. Names whose ends lie close together (within
    4 % of the axes width, 7.5 % at one column) form a group; within a group, names closer
    than one line are pushed apart, in order of height, and a thin leader joins a moved name
    to its end point. When a name of a group other than the rightmost one would cover a
    point of ``obstacles``, a lone name moves below or above its end where that is free;
    otherwise its group joins the rightmost group and its names stand right of the
    rightmost end there. Light colors are written in a darker shade. A thin white halo
    keeps a name readable over other lines; the line spacing leaves room for it.
    """
    low, high = sorted(axis.get_ylim())
    kept = [entry for entry in entries if np.isfinite(entry[1]) and low <= float(entry[1]) <= high]
    if not kept:
        return
    figure = cast(Figure, axis.get_figure(root=True))
    dpi = figure.dpi
    size = text_size("text")
    # One line of text plus the halo on both sides, so a halo never cuts into the next name;
    # smaller text needs a smaller gap. A superscript, such as the degree sign of a run with
    # a last sample purity below 1, makes a line taller than the text size.
    gap = 1.6 * size * dpi / 72.0
    offset = 7.0 * dpi / 72.0
    to_display = axis.transData
    ends = [to_display.transform((entry[0], entry[1])) for entry in kept]
    frame = axis.get_window_extent()
    renderer = figure.canvas.get_renderer()  # type: ignore[attr-defined]
    widths = [
        Text(text=entry[2], fontsize=size, figure=figure).get_window_extent(renderer).width
        for entry in kept
    ]
    line_height = size * dpi / 72.0
    # Points along the obstacle lines in display coordinates, at most 4 pixels apart.
    samples: list[np.ndarray] = []
    for xs, ys in obstacles:
        points = to_display.transform(
            np.column_stack((np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)))
        )
        for start, stop in pairwise(points):
            if np.all(np.isfinite(start)) and np.all(np.isfinite(stop)):
                steps = int(min(max(np.ceil(np.hypot(*(stop - start)) / 4.0), 1.0), 2000.0))
                fractions = np.linspace(0.0, 1.0, steps + 1)[:, None]
                samples.append(start + fractions * (stop - start))
    sampled = np.vstack(samples) if samples else np.empty((0, 2))
    # Groups of ends that lie close together horizontally: within 4 % of the full-width
    # axes. One-column axes are about half as wide, while the names keep most of their size,
    # so the share grows by the width ratio there (7.5 %). A larger group only stacks more
    # names, which is the safe side.
    reach = 0.04 * (COLUMN_LAYOUTS["full"].width / _LAYOUT.get().width)
    groups: list[list[int]] = []
    for index in sorted(range(len(kept)), key=lambda position: float(ends[position][0])):
        if groups and float(ends[index][0]) - float(ends[groups[-1][-1]][0]) <= reach * frame.width:
            groups[-1].append(index)
        else:
            groups.append([index])

    def spread(group: Sequence[int]) -> dict[int, float]:
        """Return the display height of each name of a group, pushed apart and kept inside."""
        order = sorted(group, key=lambda position: float(ends[position][1]))
        heights = [float(ends[position][1]) for position in order]
        # Push names up until each one is a line above the previous one, then shift the
        # stack down when it leaves the axes at the top.
        for position in range(1, len(heights)):
            heights[position] = max(heights[position], heights[position - 1] + gap)
        overflow = heights[-1] - frame.y1
        if overflow > 0.0:
            heights = [height - overflow for height in heights]
            for position in range(len(heights) - 2, -1, -1):
                heights[position] = min(heights[position], heights[position + 1] - gap)
        return dict(zip(order, heights, strict=True))

    def covers(index: int, left: float, center: float) -> bool:
        """Return whether the box of a name at ``left`` and ``center`` covers an obstacle."""
        if not sampled.size:
            return False
        box = (left - 2.0, center - 0.6 * line_height, left + widths[index] + 2.0)
        top = center + 0.6 * line_height
        return bool(
            np.any(
                (sampled[:, 0] > box[0])
                & (sampled[:, 0] < box[2])
                & (sampled[:, 1] > box[1])
                & (sampled[:, 1] < top)
            )
        )

    # Each name: horizontal anchor position, display height, and alignment
    # ("beside" right of the anchor, "below" or "above" centered on it).
    placed: dict[int, tuple[float, float, str]] = {}
    rightmost = list(groups[-1])
    joined = False
    for group in groups[:-1]:
        heights = spread(group)
        if not any(
            covers(index, float(ends[index][0]) + offset, heights[index]) for index in group
        ):
            placed.update(
                {index: (float(ends[index][0]), heights[index], "beside") for index in group}
            )
            continue
        index = group[0]
        x_end, y_end = float(ends[index][0]), float(ends[index][1])
        shift = line_height + 6.0 * dpi / 72.0
        free = next(
            (
                (where, y_end + sign * shift)
                for where, sign in (("below", -1.0), ("above", 1.0))
                if len(group) == 1
                and frame.y0 < y_end + sign * shift - 0.6 * line_height
                and y_end + sign * shift + 0.6 * line_height < frame.y1
                and not covers(index, x_end - 0.5 * widths[index], y_end + sign * shift)
            ),
            None,
        )
        if free is not None:
            placed[index] = (x_end, free[1], free[0])
        else:
            rightmost.extend(group)
            joined = True
    heights = spread(rightmost)
    anchor = max(float(ends[index][0]) for index in rightmost)
    placed.update(
        {
            index: (anchor if joined else float(ends[index][0]), heights[index], "beside")
            for index in rightmost
        }
    )
    for index, (x_end, y_end, name, color) in enumerate(kept):
        x_anchor, height, where = placed[index]
        shade = (
            to_hex(darker_color(color, 0.6))
            if isinstance(color, str) and is_light_color(color)
            else color
        )
        if where != "beside":
            axis.annotate(
                name,
                xy=(x_end, y_end),
                xycoords="data",
                xytext=(0.0, (height - float(ends[index][1])) * 72.0 / dpi),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=size,
                color=shade,
                path_effects=[patheffects.withStroke(linewidth=_line(2.0), foreground="white")],
                zorder=7,
                annotation_clip=False,
            )
            continue
        # The name stands at an offset in points from its end, so the spacing stays when the
        # layout later changes the axes height.
        shift_x = (x_anchor - float(ends[index][0])) * 72.0 / dpi
        lift = (height - float(ends[index][1])) * 72.0 / dpi
        moved = abs(lift) > 0.5 or shift_x > 0.5
        # A name that would start just inside the right edge of the axes starts just past it,
        # so its white halo does not cut into a shaded region there.
        start = x_anchor + offset
        edge = frame.x1 + (0.5 * _line(2.0) + 0.5) * dpi / 72.0
        push = (edge - start) * 72.0 / dpi if frame.x1 - offset < start < edge else 0.0
        axis.annotate(
            name,
            xy=(x_end, y_end),
            xycoords="data",
            xytext=(offset * 72.0 / dpi + shift_x + push, lift),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=size,
            color=shade,
            arrowprops={
                "arrowstyle": "-",
                "color": "#9a9a9a",
                "linewidth": _line(0.5),
                "shrinkA": 1.0,
                "shrinkB": 3.0,
                "relpos": (0.0, 0.5),
            }
            if moved
            else None,
            # A white halo keeps the name readable where it crosses other lines; the name
            # is drawn above the lines, so a crossing line passes under the halo.
            path_effects=[patheffects.withStroke(linewidth=_line(2.0), foreground="white")],
            zorder=7,
            annotation_clip=False,
        )


type HistoryBlock = tuple[list[Axes], list[Axes], list[int]]


def _range_band(curves: Sequence[Curve]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return the lowest and the highest value of several histories along their drawn lines.

    Parameters
    ----------
    curves : sequence of (numpy.ndarray, numpy.ndarray, Mapping)
        Histories with their own horizontal positions, such as iterations or cumulative
        evaluations.

    Returns
    -------
    tuple of three numpy.ndarray or None
        Positions, lowest values, and highest values, or ``None`` when no history draws a
        line segment. A position can repeat, where the band edge steps vertically. A NaN
        position breaks the band, so the fill and its edges leave a gap open, as the lines
        do.

    Notes
    -----
    Each history counts only where its drawn line exists: on a segment between two
    neighboring recorded points at different positions that both have a value. The grid
    holds every segment end. On each interval between neighboring grid positions, the band
    spans the lowest and the highest of the segments that cover the whole interval, taken at
    both ends and where two of them cross, so the band edges follow the drawn lines. Where
    the covering segments change, such as at the end of a run, the edge steps vertically.
    An interval that no segment covers breaks the band.
    """
    segments: list[tuple[float, float, float, float]] = []
    for x, y, _ in curves:
        xs = np.asarray(x, dtype=float)
        ys = np.asarray(y, dtype=float)
        keep = np.isfinite(xs)
        order = np.argsort(xs[keep], kind="stable")
        xs, ys = xs[keep][order], ys[keep][order]
        for index in range(xs.size - 1):
            x0, x1, y0, y1 = xs[index], xs[index + 1], ys[index], ys[index + 1]
            if x1 > x0 and np.isfinite(y0) and np.isfinite(y1):
                segments.append((float(x0), float(y0), float(x1), float(y1)))
    if not segments:
        return None
    grid = np.unique([end for x0, _, x1, _ in segments for end in (x0, x1)])

    def at(segment: tuple[float, float, float, float], position: float) -> float:
        """Return the value of a segment at a position, by linear interpolation."""
        x0, y0, x1, y1 = segment
        return y0 + (position - x0) / (x1 - x0) * (y1 - y0)

    positions: list[float] = []
    lows: list[float] = []
    highs: list[float] = []
    for left, right in pairwise(grid):
        covering = [s for s in segments if s[0] <= left and s[2] >= right]
        if not covering:
            if lows and np.isfinite(lows[-1]):
                positions.append(0.5 * (left + right))
                lows.append(np.nan)
                highs.append(np.nan)
            continue
        # Breakpoints: both ends and every crossing of two covering segments inside.
        stops = [float(left), float(right)]
        for number, first in enumerate(covering):
            for second in covering[number + 1 :]:
                at_left = at(first, left) - at(second, left)
                at_right = at(first, right) - at(second, right)
                if at_left * at_right < 0.0:
                    stops.append(float(left + at_left / (at_left - at_right) * (right - left)))
        for stop in sorted(stops):
            values = [at(segment, stop) for segment in covering]
            positions.append(stop)
            lows.append(min(values))
            highs.append(max(values))
    while positions and not np.isfinite(lows[-1]):
        positions.pop()
        lows.pop()
        highs.pop()
    return np.asarray(positions), np.asarray(lows), np.asarray(highs)


class _UnionBbox(BboxBase):
    """Smallest box around other boxes, such as axes boxes; it follows them when they move."""

    def __init__(self, *boxes: BboxBase) -> None:
        super().__init__()
        self._boxes = boxes
        self.set_children(*boxes)

    def get_points(self) -> np.ndarray:
        """Return the corners ``[[x0, y0], [x1, y1]]`` of the union of the boxes."""
        # Valid again: the next move of a box invalidates this box and its dependents.
        self._invalid = 0
        return Bbox.union(list(self._boxes)).get_points()


def _broken_axis_label(axes: Sequence[Axes], text: str) -> None:
    """Write one vertical axis label centered on a broken axis.

    Parameters
    ----------
    axes : sequence of Axes
        The panels of one broken axis from top to bottom, such as a peak panel above the
        main panel.
    text : str
        Label text.

    Notes
    -----
    The label names both parts of the axis, so it stands at the middle of their joint
    height. The axis label of the last panel holds as many blank lines: the layout keeps its
    width free and aligns it with the other axis labels, and the text stands at its
    horizontal position.
    """
    main = axes[-1]
    if len(axes) == 1:
        main.set_ylabel(text)
        return
    main.set_ylabel("\n".join(" " for _ in text.split("\n")))
    label = main.yaxis.label
    # Horizontal: the middle of the blank label; vertical: from 0 at the bottom of the
    # lowest panel to 1 at the top of the highest one.
    shown = main.annotate(
        text,
        xy=(0.5, 0.5),
        xycoords=(label, BboxTransformTo(_UnionBbox(*(axis.bbox for axis in axes)))),
        ha="center",
        va="center",
        rotation=90.0,
        fontsize=label.get_fontsize(),
        color=label.get_color(),
        multialignment="center",
        annotation_clip=False,
    )
    shown.set_in_layout(False)


def _history_figure(
    curves: Sequence[Curve],
    below: Sequence[float],
    *,
    scale_values: Sequence[np.ndarray],
    fixed_break: float | None = None,
    allow_break: bool = True,
    groups: Sequence[Sequence[int]] | None = None,
    strip_ratio: float | None = None,
    band_note: str | None = None,
) -> tuple[Figure, list[HistoryBlock], list[str]]:
    """Create a history figure whose top axes hold the curves, with an axis break if needed.

    Parameters
    ----------
    curves : sequence of (numpy.ndarray, numpy.ndarray, Mapping)
        Horizontal and vertical coordinates and the line settings of each series of the
        top axes. This function draws them.
    below : sequence of float
        Height ratio of the top axes, then of each further panel below it, such as a purity
        panel; the caller draws those panels.
    scale_values : sequence of numpy.ndarray
        Values that decide a logarithmic scale (see :func:`_is_wide`), for example the last
        value of each run.
    fixed_break : float or None, default=None
        Value that switches the break on instead of :func:`_peak_break`, for example a
        ratio of 2: when a value exceeds it, the axis breaks in the lowest clear gap between
        the values from 0.75 times it on.
    allow_break : bool, default=True
        Whether the axis may break; counts and times, which start at zero, do not.
    groups : sequence of sequence of int or None, default=None
        Curve positions of each block of panels, for example the box runs and the component
        runs; ``None`` puts every curve into one block.
    strip_ratio : float or None, default=None
        Height ratio of a peak panel, on the scale of ``below``; ``None`` gives
        ``0.6 * below[0] / 1.6``, about a third of the history height.
    band_note : str or None, default=None
        Caption line of the grey range band of several blocks; ``None`` gives a line that
        names the band as the range of the other method's runs.

    Returns
    -------
    tuple of (Figure, list of (list of Axes, list of Axes, list of int), list of str)
        The figure; per block from top to bottom, the axes that hold its curves (a peak
        panel first when the axis is broken), its further panels, and the positions of its
        curves; and the caption lines of the range band, the break, and the alternating
        markers (see :func:`_plot_curve`).

    Notes
    -----
    A logarithmic scale needs no axis break. Otherwise :func:`_peak_break` (or
    ``fixed_break``) decides the break, and :func:`_break_axes` draws it; a single value
    above the break gets an edge mark instead of a peak panel. A linear axis of nonnegative
    values starts at 0. Several blocks stand one above the other in one column, so the
    figure keeps its width and font size when it is scaled to one column of a page. Matching
    panels of the blocks share one vertical scale, so their values compare directly; one
    break and one scale decision hold for all blocks. With several blocks, each block also
    shows the minimum-to-maximum range of the other blocks' runs as a grey band. All panels
    share the horizontal axis, and only the bottom panel writes its tick labels.
    """
    blocks = [list(range(len(curves)))] if groups is None else [list(group) for group in groups]
    finite = [np.asarray(y, dtype=float) for _, y, _ in curves]
    finite = [values[np.isfinite(values)] for values in finite]
    finite = [values for values in finite if values.size]
    wide = fixed_break is None and allow_break and _is_wide(scale_values)
    peaks: tuple[float, float] | None = None
    if not allow_break:
        peaks = None
    elif fixed_break is not None:
        largest = max((float(values.max()) for values in finite), default=-np.inf)
        # The break follows the lowest clear gap near the fixed value, so a value just above
        # it does not sit at the edge of the peak panel.
        peaks = (
            (_widest_gap(finite, 0.75 * fixed_break), largest) if largest > fixed_break else None
        )
    elif not wide:
        peaks = _peak_break(curves)
    # A single value above the break needs no panel: an arrow at the top edge marks it and
    # names its value (an edge mark).
    single: tuple[int, float, float, Mapping[str, Any]] | None = None
    if peaks is not None:
        above = [
            (position, float(xi), float(yi), style)
            for position, (x, y, style) in enumerate(curves)
            for xi, yi in zip(np.asarray(x), np.asarray(y, dtype=float), strict=True)
            if np.isfinite(yi) and yi > peaks[0]
        ]
        if len(above) == 1:
            single = above[0]
            peaks = (peaks[0], peaks[0])
    strip_used = peaks is not None and single is None
    # The peak panel is about a third of the history height: it shows a few start values
    # only, with room for three tick labels.
    strip_height = 0.6 * below[0] / 1.6 if strip_ratio is None else strip_ratio
    ratios = ((strip_height,) if strip_used else ()) + tuple(below)
    count = len(blocks)
    # The peak panel adds height instead of taking it from the history. Stacked blocks
    # are lower than one block alone, so a figure of two blocks stays at most 8.5 inches
    # high and fits a page with its caption. At one column, the height holds the axes only
    # (the legend and the caption add theirs): 1.4 inches per history panel of ratio 1.6.
    height = (
        (5.3 if strip_used else 4.8)
        if count == 1
        else 1.6 + count * (2.0 * sum(below) / 1.6 + (0.45 if strip_used else 0.0))
    )
    single_height = 0.9 + count * (1.4 * sum(below) / 1.6 + (0.35 if strip_used else 0.0))
    # At the full width, a history of one panel is a golden landscape. Stacked panels (the
    # measure above the purity), a peak panel, or more blocks keep a height per row: with the
    # legend of every run and the caption, a 3.955-inch frame leaves them almost no height.
    figure, axes = _new_figure(
        count * len(ratios),
        1,
        size=_figure_size(6.4, height, single_height),
        height_ratios=ratios * count,
        sharex=True,
        landscape=count * len(ratios) == 1,
    )
    if strip_used:
        # The panels stand closer (0.02-inch padding instead of the style's 0.1 inch), so the
        # peak panel and the history below it read as one broken axis.
        engine = figure.get_layout_engine()
        if isinstance(engine, ConstrainedLayoutEngine):
            engine.set(h_pad=0.02)
    # Matching panels of the blocks share their vertical scale.
    for index in range(len(ratios), len(axes)):
        axes[index].sharey(axes[index % len(ratios)])
    layout: list[HistoryBlock] = []
    alternated = False
    for block, members in enumerate(blocks):
        stack = axes[block * len(ratios) : (block + 1) * len(ratios)]
        curve_axes = stack[:2] if strip_used else stack[:1]
        layout.append((curve_axes, stack[len(curve_axes) :], members))
        main = curve_axes[-1]
        # Marked points per panel: runs with equal values alternate their markers.
        taken: list[set[tuple[float, float]]] = [set() for _ in curve_axes]
        for position in members:
            x, y, style = curves[position]
            if single is not None and peaks is not None:
                alternated |= _plot_curve(main, x, y, style, high=peaks[0], taken=taken[-1])
            elif peaks is None:
                alternated |= _plot_curve(main, x, y, style, taken=taken[-1])
            else:
                # Each panel marks the points on its side of the break; the panel limits
                # leave room for the whole marker (see _break_axes).
                alternated |= _plot_curve(
                    curve_axes[0],
                    x,
                    y,
                    style,
                    low=np.nextafter(peaks[0], np.inf),
                    taken=taken[0],
                )
                alternated |= _plot_curve(main, x, y, style, high=peaks[0], taken=taken[-1])
    notes: list[str] = []
    if count > 1:
        # Each block shows the range of the other blocks' runs as a grey band behind its
        # own lines, so the two methods can still be compared within one panel.
        banded = False
        for block_axes, _, members in layout:
            others = [position for position in range(len(curves)) if position not in members]
            band = _range_band([curves[position] for position in others])
            if band is not None:
                banded = True
                grid, low, high = band
                # Both parts of a broken axis show the band; each panel clips it to its
                # limits, so the range continues above the break.
                for target in block_axes:
                    # The band is darker than the consolidation shading, so it stays visible
                    # on top of it.
                    target.fill_between(
                        grid, low, high, color="#bdbdbd", alpha=0.55, linewidth=0.0, zorder=0.6
                    )
                    # Thin edges keep the range visible where it narrows to one run.
                    for edge in (low, high):
                        target.plot(
                            grid,
                            edge,
                            color="#a6a6a6",
                            linewidth=_line(0.8),
                            zorder=0.65,
                            label="_nolegend_",
                        )
        if banded:
            # The caption explains the band only when a band is drawn.
            notes.append(
                band_note
                if band_note is not None
                else "grey band"
                + (" (in the measure panels)" if len(below) > 1 else "")
                + ": minimum-to-maximum range of the other method's runs"
            )
    mains = [block_axes[-1] for block_axes, _, _ in layout]
    for main in mains:
        if wide:
            _set_log_scale(main)
        elif finite and min(float(values.min()) for values in finite) >= 0.0:
            main.set_ylim(bottom=0.0)
        if main.get_yscale() == "linear":
            main.yaxis.set_major_locator(tick_locator(5))
    if single is not None and peaks is not None:
        for main in mains:
            bottom = main.get_ylim()[0]
            main.set_ylim(top=peaks[0] + 0.08 * (peaks[0] - bottom))
        position, peak_x, peak_y, peak_style = single
        main = next(block_axes[-1] for block_axes, _, members in layout if position in members)
        color = peak_style.get("color", NEUTRAL_COLOR)
        # An upward arrow in the series color ends at the top edge; a light color is drawn
        # in a darker shade. The arrowhead is open: a filled triangle could be read as the
        # marker of a run.
        main.annotate(
            "",
            xy=(peak_x, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0.0, -20.0),
            textcoords="offset points",
            arrowprops={
                "arrowstyle": "->",
                "color": darker_color(str(color), 0.6)
                if isinstance(color, str) and is_light_color(color)
                else color,
                "linewidth": _line(1.4),
                "mutation_scale": _mark(11.0),
                "shrinkA": 0.0,
                "shrinkB": 0.0,
            },
            annotation_clip=False,
        )
        # The value stands just above the axes, over the arrow tip, where no data lies;
        # the constrained layout makes room for it. It names its run, so the arrow color
        # need not be matched to the legend.
        label = str(peak_style.get("label", "_"))
        main.annotate(
            _number(peak_y)
            + (f" ({label})" if label.strip() and not label.startswith("_") else ""),
            xy=(peak_x, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0.0, 2.0),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=text_size("text"),
            annotation_clip=False,
        )
        notes.append("arrow at the top edge: one value above the axis, written above the arrow")
    elif peaks is not None:
        break_notes = [
            _break_axes(block_axes[0], block_axes[-1], peaks[0], finite)
            for block_axes, _, _ in layout
        ]
        # With several blocks, each block has its own peak panel.
        notes.append(
            break_notes[0].replace("the upper panel", "the upper panel of each method")
            if len(layout) > 1
            else break_notes[0]
        )
    if alternated:
        notes.append(_ALTERNATE_NOTE)
    return figure, layout, notes


def _non_dominated(measure: np.ndarray, evaluations: np.ndarray) -> list[int]:
    """Return the runs that no other run beats in last measure for equal or less cost.

    Parameters
    ----------
    measure : numpy.ndarray
        Last measure of each run; larger is better.
    evaluations : numpy.ndarray
        Total evaluations of each run; fewer is better.

    Returns
    -------
    list of int
        Positions of the non-dominated runs (see the module docstring), in increasing cost.
        Runs with equal cost and equal measure do not dominate each other, so all of them are
        kept, in case order. Runs without a finite measure or cost are left out.

    Notes
    -----
    The runs are sorted by increasing cost, ties by decreasing measure; the stable sort
    (``numpy.lexsort``) keeps the case order of exact ties. A walk over this order keeps a
    run when its measure exceeds the measure of the last kept run, because no run before it
    has as much measure for no more cost. It also keeps a run with the same measure and the
    same cost as the last kept run: that run is an exact tie, which neither run beats
    strictly. The last kept run has the largest measure of all runs so far, so the walk
    compares each run with that run only.
    """
    finite = np.isfinite(measure) & np.isfinite(evaluations)
    order = [index for index in np.lexsort((-measure, evaluations)) if finite[index]]
    front: list[int] = []
    for index in order:
        if not front or measure[index] > measure[front[-1]]:
            front.append(int(index))
        elif measure[index] == measure[front[-1]] and evaluations[index] == evaluations[front[-1]]:
            # An exact tie with the last kept run: neither run dominates the other.
            front.append(int(index))
    return front


def _label_points(
    axis: Axes,
    x: Sequence[float],
    y: Sequence[float],
    texts: Sequence[str],
    obstacles: Sequence[tuple[float, float]] = (),
    lines: Sequence[tuple[float, float]] = (),
    line_width: float = 0.0,
    below: Sequence[bool] = (),
    short: Sequence[str] | None = None,
    letters: bool = False,
    radii: Sequence[float] = (),
) -> tuple[bool, bool, list[int], list[int], list[tuple[str, list[int]]]]:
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
    line_width : float, default=0.0
        Width in points of the widest line in ``lines``; a label keeps clear of its stroke.
    below : sequence of bool, default=()
        For each point, whether its last sample purity is below 1. In a merged label, such
        a name gets a degree sign, because its open marker can hide under a filled one.
    short : sequence of str or None, default=None
        A short identifier per point, such as a case number. With it, a group of
        overlapping points gets the identifiers instead of the names, in one line, and a
        single point whose name finds no room tries its identifier. The caller lists the
        identifiers with their names (a key).
    letters : bool, default=False
        Whether a group of overlapping points gets a capital letter (a cluster letter)
        instead of a list of names. The letters run from left to right in the plot. The
        caller lists the members of each cluster (a membership key).
    radii : sequence of float, default=()
        For each point, the drawn radius in points of its largest mark: the marker radius
        plus half its edge width, such as a ring around a non-dominated run. An empty
        sequence uses the radius of a run marker for every point.

    Returns
    -------
    tuple of (bool, bool, list of int, list of int, list of (str, list of int))
        Whether a placed label marks a name with a degree sign; whether a placed label
        names more than one point; the positions of the points left without a label; the
        positions of the points labeled by their short identifier; and each placed cluster
        letter with the positions of its points, from the highest point to the lowest.

    Notes
    -----
    Points whose markers overlap share one label with one name per line (or their short
    identifiers in one line, or one cluster letter), ordered from the highest point to the
    lowest. A label first tries the positions beside its point, then above, below, and the
    diagonals, then farther positions with a thin leader line. A label without a leader
    stands above or below its point only when no other point of the same column lies on that
    side; in a vertical stack, the places beside the point come first, so every name stands
    beside its marker. It keeps the first position
    whose box stays inside the axes, covers no marker, overlaps no earlier label, and lies
    closer to its own point than to any other point, so a reader cannot attach it to a
    neighbor: without a leader, twice as near. A label beside its point starts
    :data:`_LABEL_GAP` points outside the drawn radius of the largest mark of its group, and
    every label box keeps that gap from the drawn edge of each mark of its group.
    Beside a point in a vertical stack, a point of the same column counts by its vertical
    distance: the label box reaches at most one third of the way to it. A label without such a
    position is left out and reported. Labels do not take part in the constrained layout, so they
    cannot move the axes.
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
    # Marker radius and diameter of the full-width run markers (6 points), scaled with them.
    radius = _mark(4.0) * dpi / 72.0
    line_points = (
        axis.transData.transform(np.asarray(lines, dtype=float)) if len(lines) else np.empty((0, 2))
    )
    # Half the stroke width: the distance from a sampled center point to the stroke edge.
    stroke = 0.5 * line_width * dpi / 72.0
    # Points whose markers overlap (closer than one marker diameter, chained) share one
    # label, in priority order; a reader cannot tell such points apart anyway. A reference
    # run is no exception: a run under its marker would otherwise get a label of its own
    # that points at the reference marker.
    diameter = _mark(6.0) * dpi / 72.0
    groups: list[list[int]] = []
    for index in range(len(texts)):
        touching = [
            group
            for group in groups
            if any(
                float(np.hypot(*(points[member] - points[index]))) < diameter for member in group
            )
        ]
        merged = [member for group in touching for member in group] + [index]
        groups = [group for group in groups if group not in touching]
        groups.append(sorted(merged))
    groups.sort(key=lambda group: group[0])
    # Cluster letters run from left to right, so a reader finds a letter in the key and in
    # the plot in the same order.
    clustered = sorted(
        (group for group in groups if len(group) > 1),
        key=lambda group: (float(points[group, 0].mean()), -float(points[group, 1].mean())),
    )
    letter_of = {
        tuple(group): chr(ord("A") + number)
        for number, group in enumerate(clustered)
        if number < 26
    }
    # The drawn radius of the run markers, the default of each point.
    run_radius = 0.5 * _mark(6.0) + 0.5 * _line(1.2)
    point_radii = list(radii) if len(radii) else [run_radius] * len(texts)
    far = tuple(
        (reach * step_x, reach * step_y, horizontal, vertical)
        for reach in (18.0, 30.0, 45.0, 60.0, 80.0, 100.0)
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
    any_merged = False
    unlabeled: list[int] = []
    numbered: list[int] = []
    clusters: list[tuple[str, list[int]]] = []
    for group in groups:
        anchor = points[group]
        # The label and its leader start at the center of the group, so a cluster leader
        # points at the cluster and not at one of its markers.
        origin = anchor.mean(axis=0)
        origin_data = (float(np.mean([x[i] for i in group])), float(np.mean([y[i] for i in group])))
        ranked = sorted(group, key=lambda index: -float(y[index]))
        names = [
            texts[index] + (r"$^{\circ}$" if len(group) > 1 and len(below) and below[index] else "")
            for index in ranked
        ]
        # Candidate texts in order of preference: the names, then the short identifiers.
        # A cluster with a letter gets the letter alone: a stack of names beside points that
        # overlap cannot show which name belongs to which point.
        letter = letter_of.get(tuple(group)) if letters else None
        candidates: list[tuple[str, bool]] = (
            [(letter, False)] if letter is not None else [("\n".join(names), False)]
        )
        if short is not None:
            candidates.append((", ".join(short[index] for index in ranked), True))
        others = np.asarray(
            [point for position, point in enumerate(every_point) if position not in group]
        ).reshape(-1, 2)
        # Points in the same column (closer than one marker diameter horizontally) above and
        # below the group.
        column = others[np.abs(others[:, 0] - origin[0]) < diameter] if others.size else others
        column_above = bool(column.size and np.any(column[:, 1] > origin[1]))
        column_below = bool(column.size and np.any(column[:, 1] < origin[1]))
        # The places beside the group start a small gap outside its largest drawn mark; the
        # diagonal places keep the ratio 6 : 5 of their offsets.
        clearance = max(point_radii[index] for index in group) + _LABEL_GAP
        side, rise = 6.0 / 7.0 * clearance, 5.0 / 7.0 * clearance
        near = (
            (clearance, 0.0, "left", "center"),
            (-clearance, 0.0, "right", "center"),
            (0.0, clearance, "center", "bottom"),
            (0.0, -clearance, "center", "top"),
            (side, rise, "left", "bottom"),
            (side, -rise, "left", "top"),
            (-side, rise, "right", "bottom"),
            (-side, -rise, "right", "top"),
        )
        offsets = [*near, *far]
        if column_above or column_below:
            # In a vertical stack, every place beside the point comes first, so the names
            # stand left and right of the stack.
            offsets.sort(key=lambda offset: offset[1] != 0.0)
        positions = [(text, by_id, *offset) for text, by_id in candidates for offset in offsets]
        for text, by_id, offset_x, offset_y, horizontal, vertical in positions:
            # The far places, and only they, get a leader.
            leader = (offset_x, offset_y, horizontal, vertical) not in near
            if not leader and (
                (offset_y > 0.0 and column_above) or (offset_y < 0.0 and column_below)
            ):
                # A label without a leader above or below its point must not stand between
                # two points of one column: there, a reader cannot tell which one it names.
                continue
            label = axis.annotate(
                text,
                xy=origin_data,
                xytext=(offset_x, offset_y),
                textcoords="offset points",
                ha=horizontal,
                va=vertical,
                fontsize=text_size("text"),
                # Above the grid, below the drawn lines (from layer 1.8 on): a label keeps
                # clear of every line, so its white halo cannot cut into a stroke beside it.
                zorder=1.7,
                path_effects=[patheffects.withStroke(linewidth=_line(2.0), foreground="white")],
                arrowprops=(
                    {
                        "arrowstyle": "-",
                        "color": "#777777",
                        "linewidth": _line(0.6),
                        "shrinkB": 3.0,
                    }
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
            # Without a leader, the label must sit clearly nearer its own point than any
            # other point (twice as near), or a reader attaches it to the neighbor. Beside
            # the point, a neighbor of the same column lies above or below the label: there,
            # the vertical distances decide, and the box reaches at most one third of the way
            # to that neighbor.
            stacked = (
                np.abs(others[:, 0] - origin[0]) < diameter
                if offset_y == 0.0 and not leader
                else np.zeros(len(others), dtype=bool)
            )
            reach_up = box.y1 - origin[1]
            reach_down = origin[1] - box.y0
            stack_clear = bool(
                np.all(
                    np.where(
                        others[stacked, 1] > origin[1],
                        3.0 * reach_up < others[stacked, 1] - origin[1],
                        3.0 * reach_down < origin[1] - others[stacked, 1],
                    )
                )
            )
            clear = not others.size or (
                float(to_others.min()) > radius
                and (
                    leader
                    or (
                        stack_clear
                        and float(to_others[~stacked].min(initial=np.inf)) > 2.0 * to_own
                    )
                )
            )
            # The label keeps the gap from the drawn edge of each own mark, at its own center:
            # the members of a group can have other centers and other radii. The half pixel
            # absorbs the rounding of a text box placed exactly at the gap.
            edges = (np.asarray([point_radii[index] for index in group]) + _LABEL_GAP) * dpi / 72.0
            clear = clear and bool(np.all(np.hypot(own_x, own_y) >= edges - 0.5))
            center = np.array([0.5 * (box.x0 + box.x1), 0.5 * (box.y0 + box.y1)])
            if clear and not leader and others.size:
                # A long label beside its point could still be read as belonging to a
                # neighbor: its center must also lie nearer its own point.
                own_center = float(np.hypot(*(anchor - center).T).min())
                clear = own_center < float(np.hypot(*(others - center).T).min())
            if leader and clear:
                # The leader runs from the point to the label; it must cross no other label,
                # no other leader, and keep 1.25 marker diameters from every other marker,
                # or it would seem to point there.
                start = origin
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
                        < 1.25 * diameter
                    )
                )
                clear = clear and not (crosses or passes)
            if line_points.size and clear:
                # A label on the stroke of a drawn line would hide it.
                clear = not bool(
                    np.any(
                        (line_points[:, 0] > box.x0 - stroke)
                        & (line_points[:, 0] < box.x1 + stroke)
                        & (line_points[:, 1] > box.y0 - stroke)
                        & (line_points[:, 1] < box.y1 + stroke)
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
                    leaders.append((origin, center))
                if by_id:
                    numbered.extend(ranked)
                elif letter is not None:
                    clusters.append((letter, ranked))
                else:
                    marked |= len(group) > 1 and any(len(below) and below[index] for index in group)
                    any_merged |= len(group) > 1
                break
            label.remove()
        else:
            unlabeled.extend(group)
    clusters.sort()
    return marked, any_merged, sorted(unlabeled), numbered, clusters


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
        """Return a signed area: positive left of ``origin -> target``, negative right, 0 on it."""
        return float(
            (target[0] - origin[0]) * (point[1] - origin[1])
            - (target[1] - origin[1]) * (point[0] - origin[0])
        )

    return (
        side(first_start, first_end, second_start) * side(first_start, first_end, second_end) < 0.0
        and side(second_start, second_end, first_start) * side(second_start, second_end, first_end)
        < 0.0
    )


def _visible_parts(
    x: np.ndarray, y: np.ndarray, window: tuple[float, float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the part of each segment of a polyline inside a rectangle (Liang-Barsky clipping).

    Parameters
    ----------
    x, y : numpy.ndarray
        Vertices of the polyline; a nonfinite coordinate gives an empty part.
    window : tuple of float
        Left, right, bottom, and top limit, with left < right and bottom < top.

    Returns
    -------
    tuple of numpy.ndarray
        For each segment, the start and end fractions (0 at its first vertex, 1 at its
        second) of its part inside the rectangle; start >= end for a segment outside it.
    """
    x0, y0 = np.asarray(x[:-1], dtype=float), np.asarray(y[:-1], dtype=float)
    dx, dy = np.diff(np.asarray(x, dtype=float)), np.diff(np.asarray(y, dtype=float))
    enter, leave = np.zeros(dx.size), np.ones(dx.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        for step, distance in (
            (-dx, x0 - window[0]),
            (dx, window[1] - x0),
            (-dy, y0 - window[2]),
            (dy, window[3] - y0),
        ):
            # Parallel to this edge: inside when the distance is not negative.
            parallel = step == 0.0
            outside = parallel & (distance < 0.0)
            ratio = distance / step
            enter = np.where(~parallel & (step < 0.0), np.maximum(enter, ratio), enter)
            leave = np.where(~parallel & (step > 0.0), np.minimum(leave, ratio), leave)
            leave = np.where(outside, -1.0, leave)
    finite = np.isfinite(enter) & np.isfinite(leave)
    return np.where(finite, enter, 1.0), np.where(finite, leave, 0.0)


def _history_styles(
    cases: Sequence[BatchCase],
    points: Sequence[int],
    overrides: PlotOptions,
    highlighted: Sequence[int] = (),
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
    highlighted : sequence of int, default=()
        Positions of the runs that keep an item color in a batch of many runs, such as the
        non-dominated runs of the cost view; at most one per item color is used.

    Returns
    -------
    tuple of (list of dict, list of Artist)
        Line settings per run, and the legend handles of the runs.

    Notes
    -----
    This applies the visual language of the module docstring. Up to ``_MANY_RUNS`` runs, each
    run that is not a reference run has its own item color, line style (solid, dash-dot,
    dotted, dash-dot-dot), and marker; dashed lines and squares stay reserved for the box
    run. With more runs, the reference runs stay dark and thick, the ``highlighted`` runs
    keep an item color, and the other runs become thin light-grey context lines that show
    the spread of the batch. Every run marks its last point, so a reader sees where each run
    stopped. Reference runs are drawn above the other runs.
    """
    references = set(_reference_indices(cases))
    many = len(cases) > _MANY_RUNS
    shown = set(highlighted[: len(ITEM_COLORS)])
    styles: list[dict[str, Any]] = []
    handles: list[Artist] = []
    position = 0
    reference_position = 0
    order: list[int] = []
    for index, (case, count) in enumerate(zip(cases, points, strict=True)):
        dense = count > _DENSE_POINTS
        if many and index not in references and index not in shown:
            style: dict[str, Any] = {
                "color": _CONTEXT_COLOR,
                "linewidth": _line(0.8),
                "marker": "o",
                "markersize": _mark(2.5),
                "markevery": [-1],
                "zorder": 1.5,
                "label": "_nolegend_",
            }
        else:
            reference = index in references
            if reference:
                # A reference run is the baseline of the others: dark grey, not an item
                # color. Several reference runs differ in line style and marker.
                color = _REFERENCE_RUN_COLOR
                marker = _REFERENCE_MARKERS[reference_position % len(_REFERENCE_MARKERS)]
                line_style = _REFERENCE_LINE_STYLES[
                    reference_position % len(_REFERENCE_LINE_STYLES)
                ]
                reference_position += 1
            else:
                color = item_color(position)
                marker = _RUN_MARKERS[position % len(_RUN_MARKERS)]
                line_style = _LINE_STYLES[position % len(_LINE_STYLES)]
                position += 1
            suffix = (
                _REFERENCE_SUFFIX
                if reference
                else _NON_DOMINATED_SUFFIX
                if many and index in shown
                else ""
            )
            style = {
                "color": _line_shade(color),
                "markerfacecolor": color,
                "linestyle": line_style,
                "linewidth": _line(1.5 if dense else 1.7),
                "marker": marker,
                "markersize": _mark(_MARKER_SIZES[marker] * (1.15 if dense else 0.8)),
                "markevery": [-1] if dense else None,
                "markeredgecolor": darker_color(color, 0.6) if is_light_color(color) else color,
                "zorder": 4.0 if reference else 3.0,
                "label": _identifier(case.id) + suffix,
            }
            handles.append(Line2D([], [], **{**style, **overrides, "markevery": None}))
            order.append(0 if index in references else 1)
        styles.append({**style, **overrides})
    # The legend lists the reference runs first, so they stand next to each other.
    handles = [
        handle for _, handle in sorted(zip(order, handles, strict=True), key=lambda pair: pair[0])
    ]
    if many:
        others = len(cases) - len(references | shown)
        handles.append(
            Line2D(
                [],
                [],
                **{
                    "color": _CONTEXT_COLOR,
                    "linewidth": _line(0.8),
                    "marker": "o",
                    "markersize": _mark(2.5),
                    **overrides,
                    "markevery": None,
                    "label": f"other runs ({others})",
                },
            )
        )
    return styles, handles


def _name_guide(
    axis: Axes,
    level: float,
    text: str,
    data: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    left_first: bool = False,
) -> None:
    """Write the name of a horizontal guide line where the name covers no plotted data.

    Parameters
    ----------
    axis : Axes
        Axes with final limits.
    level : float
        Height of the guide line, in data coordinates.
    text : str
        Name of the guide, such as ``"$V = V_\\mathrm{box}$"``.
    data : sequence of (numpy.ndarray, numpy.ndarray)
        Plotted series as point sequences; consecutive points are joined, as in the drawn
        lines.
    left_first : bool, default=False
        Try the left end first, for views whose left side is usually empty, such as the
        cost view, where the cheapest runs are few.

    Notes
    -----
    Call it after the other labels of the axes, so it can avoid them. The name tries places
    along the line in turn: above and below the right end, then the left end (the left end
    first with ``left_first``), then above and below the quarter, half, and three-quarter
    points. It keeps the first place whose text box, in display coordinates, covers no point
    of the joined series, no other line of the axes (also a vertical guide), no drawn marker
    (with its size), and no other text of the axes, such as point labels. Without a clear
    place, it takes the place that covers the fewest texts, then the fewest line points.
    """
    figure = cast(Figure, axis.get_figure(root=True))
    renderer = figure.canvas.get_renderer()  # type: ignore[attr-defined]
    samples: list[np.ndarray] = []
    # Drawn markers: centers and radii in display units, so a name keeps clear of the whole
    # marker, not only of its center.
    marker_centers: list[np.ndarray] = []
    marker_radii: list[float] = []
    for x, y in data:
        points = axis.transData.transform(np.column_stack((x, y)).astype(float))
        points = points[np.all(np.isfinite(points), axis=1)]
        for start, end in pairwise(points):
            samples.append(start + np.linspace(0.0, 1.0, 25)[:, None] * (end - start))
        samples.append(points)
    # Every line of the axes is an obstacle too, so no caller can leave a series out. That
    # includes vertical guides, such as a cap on an option value; horizontal lines, such as
    # the guide itself, are left out, because the name always sits on its own guide.
    for line in axis.lines:
        points = line.get_transform().transform(np.asarray(line.get_xydata(), dtype=float))
        points = points[np.all(np.isfinite(points), axis=1)]
        if line.get_transform() != axis.transData and (
            points.shape[0] < 2 or bool(np.allclose(points[:, 1], points[0, 1]))
        ):
            continue
        if line.get_linestyle() not in ("None", "none", "", " "):
            for start, end in pairwise(points):
                samples.append(start + np.linspace(0.0, 1.0, 25)[:, None] * (end - start))
        samples.append(points)
        if str(line.get_marker()) not in ("None", "none", "", " ") and points.shape[0]:
            every = line.get_markevery()
            # A list of positions marks those points only; any other setting is taken as
            # every point, which keeps the test on the safe side.
            marked = (
                points[[index for index in every if -points.shape[0] <= index < points.shape[0]]]
                if isinstance(every, list) and all(isinstance(index, int) for index in every)
                else points
            )
            marker_centers.append(marked)
            marker_radii.extend(
                [0.5 * float(line.get_markersize()) * figure.dpi / 72.0] * marked.shape[0]
            )
    cloud = np.vstack(samples) if samples else np.empty((0, 2))
    centers = np.vstack(marker_centers) if marker_centers else np.empty((0, 2))
    radii = np.asarray(marker_radii, dtype=float)
    others = [
        Text.get_window_extent(other, renderer).padded(2.0)
        for other in axis.texts
        if other.get_visible() and other.get_text()
    ]
    right_places = ((0.99, "right", "bottom"), (0.99, "right", "top"))
    left_places = ((0.01, "left", "bottom"), (0.01, "left", "top"))
    inner_places = tuple(
        (position, "center", vertical)
        for position in (0.25, 0.5, 0.75)
        for vertical in ("bottom", "top")
    )
    places = (
        *((*left_places, *right_places) if left_first else (*right_places, *left_places)),
        *inner_places,
    )
    # Overlap of each tried place: covered texts first, then covered data points.
    overlaps: list[tuple[int, int]] = []
    for position, horizontal, vertical in places:
        label = _name_guide_at(axis, level, text, position, horizontal, vertical)
        # Measuring the whole annotation first places its text at the offset.
        label.get_window_extent(renderer)
        box = Text.get_window_extent(label, renderer).padded(4.0)
        covered = int(
            np.count_nonzero(
                (cloud[:, 0] >= box.x0)
                & (cloud[:, 0] <= box.x1)
                & (cloud[:, 1] >= box.y0)
                & (cloud[:, 1] <= box.y1)
            )
        )
        if centers.size:
            # Distance from the text box to each marker center, zero inside the box.
            gap_x = np.maximum(np.maximum(box.x0 - centers[:, 0], centers[:, 0] - box.x1), 0.0)
            gap_y = np.maximum(np.maximum(box.y0 - centers[:, 1], centers[:, 1] - box.y1), 0.0)
            covered += int(np.count_nonzero(np.hypot(gap_x, gap_y) < radii))
        texts = sum(box.overlaps(other) for other in others)
        if covered == 0 and texts == 0:
            return
        overlaps.append((texts, covered))
        label.remove()
    # No clear place: the place with the least overlap.
    position, horizontal, vertical = places[overlaps.index(min(overlaps))]
    _name_guide_at(axis, level, text, position, horizontal, vertical)


def _name_guide_at(
    axis: Axes,
    level: float,
    text: str,
    position: float = 0.99,
    horizontal: str = "right",
    vertical: str = "bottom",
) -> Text:
    """Write the name of a horizontal guide line at one place along it.

    Parameters
    ----------
    axis : Axes
        Axes of the guide.
    level : float
        Height of the guide line, in data coordinates.
    text : str
        Name of the guide.
    position : float, default=0.99
        Horizontal place, as a fraction of the axes width.
    horizontal : str, default="right"
        Horizontal alignment of the name at that place: ``"left"``, ``"center"``, or
        ``"right"``.
    vertical : str, default="bottom"
        ``"bottom"`` writes the name above the line, ``"top"`` below it.

    Returns
    -------
    Text
        The name, with a white halo.
    """
    return axis.annotate(
        text,
        xy=(position, level),
        xycoords=("axes fraction", "data"),
        xytext=(0.0, 3.0 if vertical == "bottom" else -3.0),
        textcoords="offset points",
        ha=horizontal,
        va=vertical,
        fontsize=text_size("text"),
        color=NEUTRAL_COLOR,
        path_effects=[patheffects.withStroke(linewidth=_line(2.0), foreground="white")],
    )


# A marker part of at most half a pixel at 100 dpi (0.36 pt) does not show beside the dark outline
# of the marker above it, so a marker that leaves only such a part is hidden.
_HIDDEN_TOLERANCE = 0.36


def _outline(style: Mapping[str, Any], edge: float | None = None) -> tuple[str, float, float]:
    """Return the shape, inner radius, and outer radius in points of a drawn run marker.

    ``style`` holds the ``marker``, ``markersize``, and ``markeredgewidth`` of the marker;
    ``edge`` replaces the edge width, as for the open markers drawn over filled ones. The inner
    radius is the radius of the largest circle (``"o"``) or the distance from the center to a
    side (``"D"``) that the marker covers; the outer radius is the radius of the smallest circle
    around it. Both include half the edge width. Other shapes count as their inscribed circle.
    """
    marker = str(style.get("marker", "o"))
    size = float(style.get("markersize", plt.rcParams["lines.markersize"]))
    width = float(
        style.get("markeredgewidth", plt.rcParams["lines.markeredgewidth"])
        if edge is None
        else edge
    )
    outer = 0.5 * size if marker == "o" else 0.5 * size * np.sqrt(2.0)
    return marker, 0.5 * (size + width), outer + 0.5 * width


def _count_hidden(
    axes: Sequence[Axes],
    shown: tuple[np.ndarray, ...],
    context: tuple[np.ndarray, ...],
    outlines: tuple[Sequence[tuple[str, float, float]], Sequence[tuple[str, float, float]]],
    reference_name: str,
) -> tuple[bool, set[str]]:
    """Write "+n hidden" beside each marker that hides n context runs, with what it does not show.

    Parameters
    ----------
    axes : sequence of Axes
        The sensitivity panels, top to bottom, with final limits: last measure, total
        evaluations, and last sample purity.
    shown : tuple of numpy.ndarray
        Option value, last measure, total evaluations, and last purity of the runs drawn above
        the context runs: the reference run first, then the ``Individual`` runs.
    context : tuple of numpy.ndarray
        The same values of the context runs: the ``All`` runs that are not ``Individual``
        runs.
    outlines : tuple of two sequences of (str, float, float)
        Shape, inner radius, and outer radius in points (:func:`_outline`) of each marker of
        ``shown`` and of ``context``, as drawn.
    reference_name : str
        Name of the reference run. A count under the reference marker names it ("+3 hidden
        under S001"), so a visible marker beside the count does not read as its owner.

    Returns
    -------
    tuple of (bool, set of str)
        Whether any panel got a count, and the fill clauses written (``"open"``,
        ``"filled"``), so the caller explains them in the caption.

    Notes
    -----
    A context run is hidden when its marker lies inside the outline of a marker drawn above it,
    within ``_HIDDEN_TOLERANCE``: a circle of outer radius ``r`` at the distance ``d`` lies in a
    circle of inner radius ``a`` when ``d + r <= a``, and in a diamond of inner radius ``a``
    when ``(|dx| + |dy|) / sqrt(2) + r <= a``. A marker that stays partly visible is not
    counted. Shown runs lie above all context runs, and open context markers above filled ones
    (later points of one kind above earlier ones), so each context run goes to the first marker
    above it that covers it. The count gives the values of the hidden runs where their text
    differs from the text of the covering marker, for example "+4 hidden: 0.980 to 1.000": a
    count alone would read as "n more runs with this value". It also gives the number of hidden
    runs whose fill differs from the covering marker, for example "+1 hidden (1 open)": the fill
    encodes the purity in every panel. The word "hidden" ties the values to the covered runs, not
    to a visible marker beside the count. Every count stands below left of its marker (below
    right when it would leave the axes on the left), so one rule names its owner in both
    implementations. The check uses the display positions before the final layout, which
    differ from the final ones only by a small scale.
    """
    if not context[0].size:
        return False, set()
    written = False
    fills: set[str] = set()
    formats = (
        _fixed_decimals,
        _count_texts,
        lambda values: [f"{float(value):.3f}" for value in values],
    )
    shapes = [*outlines[0], *outlines[1]]
    is_open = np.concatenate((shown[3], context[3])) < 1.0
    count = len(shown[0])
    # Context runs from the topmost drawn one down: open markers above filled ones, later
    # points of one plot call above earlier ones.
    order = sorted(
        range(count, count + len(context[0])), key=lambda index: (not is_open[index], -index)
    )
    for row, axis in enumerate(axes):
        figure = cast(Figure, axis.get_figure(root=True))
        points_per_pixel = 72.0 / figure.dpi
        values = np.concatenate((shown[row + 1], context[row + 1]))
        texts = formats[row](values)
        positions = np.concatenate((shown[0], context[0]))
        finite = np.isfinite(positions) & np.isfinite(values)
        points = axis.transData.transform(np.column_stack((positions, values))) * points_per_pixel

        # Each stack: its covering marker, then the hidden context runs.
        stacks: list[list[int]] = [[index] for index in range(count) if finite[index]]
        for index in order:
            if not finite[index]:
                continue
            for stack in stacks:
                shape, inner, _ = shapes[stack[0]]
                dx, dy = np.abs(points[index] - points[stack[0]])
                distance = (dx + dy) / np.sqrt(2.0) if shape == "D" else np.hypot(dx, dy)
                if distance + shapes[index][2] <= inner + _HIDDEN_TOLERANCE:
                    stack.append(index)
                    break
            else:
                stacks.append([index])
        for top, *hidden in stacks:
            if not hidden:
                continue
            written = True
            text = f"+{len(hidden)} hidden" + (f" under {reference_name}" if top == 0 else "")
            if {texts[index] for index in hidden} != {texts[top]}:
                lowest = min(hidden, key=lambda index: float(values[index]))
                highest = max(hidden, key=lambda index: float(values[index]))
                text += ": " + (
                    texts[lowest]
                    if texts[lowest] == texts[highest]
                    else f"{texts[lowest]} to {texts[highest]}"
                )
            other_fill = sum(1 for index in hidden if is_open[index] != is_open[top])
            if other_fill:
                fill = "filled" if is_open[top] else "open"
                fills.add(fill)
                text += f" ({other_fill} {fill})"
            style: dict[str, Any] = {
                "textcoords": "offset points",
                "fontsize": text_size("text"),
                "color": NEUTRAL_COLOR,
                "path_effects": [patheffects.withStroke(linewidth=_line(2.0), foreground="white")],
            }
            xy = (float(positions[top]), float(values[top]))
            label = axis.annotate(text, xy=xy, xytext=(-6.0, -5.0), ha="right", va="top", **style)
            # A count that would leave the axes on the left stands below right of its marker, so
            # the layout does not narrow the axes for it.
            if label.get_window_extent().x0 < axis.get_window_extent().x0:
                label.remove()
                axis.annotate(text, xy=xy, xytext=(6.0, -5.0), ha="left", va="top", **style)
    return written, fills


def _executed_growth_rate(metrics: BoxRunMetrics) -> float | None:
    """Return the finite growth rate of the first exploration iteration of a run, else None.

    With adaptive growth, a run clips the requested ``growth_rate`` option to
    ``[minimum_growth_rate, maximum_growth_rate]`` before the first growth. The recorded rate
    of the first exploration iteration is therefore the executed start rate. It differs from
    the requested option value when the run clipped it. None means that the run recorded no
    exploration iteration, or no finite rate there.
    """
    for index, phase in enumerate(metrics.phase[: metrics.growth_rate.size]):
        if OptimizationPhase(phase) is OptimizationPhase.EXPLORATION:
            value = float(metrics.growth_rate[index])
            return value if np.isfinite(value) else None
    return None


# A run started at a clipped growth rate when its started rate ``a`` and its option value
# ``b`` fail ``numpy.isclose(a, b, rtol=..., atol=...)``, that is
# ``|a - b| > atol + rtol * |b|``. A clip sets the rate exactly to a limit, and an unclipped
# run records its option value, so the relative tolerance only has to cover rounding.
# The line rule of the sensitivity view (no line into clipped runs, the "before clipping"
# label) and the clipping marks (:func:`_mark_clipped_growth`) use this one tolerance, so a
# run that loses its line always gets a mark, and a marked run never keeps its line.
_CLIPPED_RATE_RTOL = 1e-9
_CLIPPED_RATE_ATOL = 1e-12


def _mark_clipped_growth(
    axes: Sequence[Axes],
    requested: np.ndarray,
    executed: Sequence[float | None],
) -> list[str]:
    """Mark the option values of the runs whose growth rate the optimizer clipped.

    Parameters
    ----------
    axes : sequence of Axes
        Panels that share the option value as horizontal coordinate, top to bottom.
    requested : numpy.ndarray
        Requested ``growth_rate`` option value of each plotted run.
    executed : sequence of float or None
        Executed start rate of each run (see :func:`_executed_growth_rate`); ``None`` when
        unavailable.

    Returns
    -------
    list of str
        Caption lines that explain the marks; empty when no run was clipped.

    Notes
    -----
    A run that requests a rate above ``maximum_growth_rate`` starts at the maximum. All such
    runs then grow alike, so the sensitivity panels show a plateau. When every clipped run
    ran at one rate ``r`` and the clipped runs are exactly the runs that requested more than
    ``r``, a grey band covers the requested values above ``r`` (or below ``r`` for a
    minimum), and a dotted line marks ``r``. Otherwise each clipped run gets its executed
    rate written above its point in the top panel. A run is clipped when its executed rate
    is not close to its requested rate, with the tolerance ``_CLIPPED_RATE_RTOL`` and
    ``_CLIPPED_RATE_ATOL`` that the line rule of the sensitivity view also uses.
    """
    clipped = [
        index
        for index, rate in enumerate(executed)
        if rate is not None
        and not np.isclose(rate, requested[index], rtol=_CLIPPED_RATE_RTOL, atol=_CLIPPED_RATE_ATOL)
    ]
    if not clipped:
        return []
    rates = {round(float(cast(float, executed[index])), 12) for index in clipped}
    above = all(requested[index] > cast(float, executed[index]) for index in clipped)
    below = all(requested[index] < cast(float, executed[index]) for index in clipped)
    if len(rates) == 1 and (above or below):
        limit = next(iter(rates))
        beyond = {
            index
            for index, value in enumerate(requested)
            if (value > limit if above else value < limit)
            and not np.isclose(value, limit, rtol=_CLIPPED_RATE_RTOL, atol=_CLIPPED_RATE_ATOL)
        }
        if beyond == set(clipped):
            # The band runs from the limit to the axis edge; the axes share the horizontal
            # coordinate, so the limits are read once and kept.
            low, high = axes[0].get_xlim()
            for axis in axes:
                axis.axvspan(
                    *((limit, high) if above else (low, limit)),
                    facecolor=to_rgba(NEUTRAL_COLOR, 0.05),
                    edgecolor=to_rgba(NEUTRAL_COLOR, 0.16),
                    hatch="/",
                    linewidth=0.0,
                    zorder=0.5,
                )
                axis.axvline(
                    limit, color=NEUTRAL_COLOR, linestyle=":", linewidth=_line(1.0), zorder=0.6
                )
            axes[0].set_xlim(low, high)
            # A tick at the limit, unless a tested value already sits next to it.
            ticks = [float(tick) for tick in axes[-1].get_xticks() if low <= tick <= high]
            if all(abs(tick - limit) > 0.06 * (high - low) for tick in ticks):
                ticks = sorted([*ticks, limit])
                axes[-1].set_xticks(ticks, _tick_texts(np.asarray(ticks)))
            side = "above" if above else "below"
            # The text stands inside the band, 7 points from the dotted line. When the band
            # is too narrow for it, the text stands on the other side of the line, ending
            # 7 points before it, so it never crosses the line and stays inside the axes.
            fraction = (limit - low) / (high - low)
            narrow = fraction > 0.55 if above else fraction < 0.45
            inside = above != narrow
            axes[0].annotate(
                f"initial growth capped at {limit:g}",
                xy=(limit, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(7.0 if inside else -7.0, -4.0),
                textcoords="offset points",
                ha="left" if inside else "right",
                va="top",
                fontsize=text_size("text"),
                color=NEUTRAL_COLOR,
                path_effects=[patheffects.withStroke(linewidth=_line(2.5), foreground="white")],
            )
            return [
                f"hatched: requested growth rate {side} {limit:g}; these runs started at the "
                f"clipped rate {limit:g}"
            ]
    for index in clipped:
        axes[0].annotate(
            f"ran at {_number(cast(float, executed[index]))}",
            xy=(float(requested[index]), 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0.0, -3.0),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=text_size("text"),
            color=NEUTRAL_COLOR,
        )
    return [
        "ran at: the optimizer clipped the requested growth rate to "
        "[minimum_growth_rate, maximum_growth_rate]; the run started at the written rate"
    ]


def _box_run_style(points: int) -> dict[str, Any]:
    """Return the line settings of the box run in the component batch views.

    Parameters
    ----------
    points : int
        Number of recorded iterations of the box run.

    Returns
    -------
    dict[str, Any]
        Neutral dashed line with a square on the last point: the box run is a reference
        for the component runs, dashed in every batch view.
    """
    return {
        "color": NEUTRAL_COLOR,
        "linestyle": "--",
        "linewidth": _line(1.4 if points > _DENSE_POINTS else 1.6),
        "marker": "s",
        # The size of the run markers, with a mid-grey fill (white below purity 1), drawn
        # below the run markers, so a run that ends at the same place stays visible.
        "markersize": _mark(7.0),
        "markerfacecolor": "#808080",
        "markeredgewidth": _line(1.2),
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
    executed_options: Sequence[BoxSsoOptions | ComponentSsoOptions] | None,
    notes: Sequence[str],
    measure_reference: tuple[float, str] | None,
    save_folder: Path | None,
    save_options: PlotOptions,
    all_options: PlotOptions,
    individual_options: PlotOptions,
) -> list[Figure]:
    """Create one unmanaged sensitivity figure per selection of ``sensitivity_selections``.

    Each figure has three stacked panels that share the option value as horizontal
    coordinate: the last measure, the total evaluations, and the last sample purity. Small
    grey dots show the ``All`` runs, and blue points joined by a line the ``Individual`` runs
    (see the module docstring). A dark diamond marks the reference run. "+n hidden" beside a
    marker counts the grey runs that it hides and gives their values where they differ from it
    (:func:`_count_hidden`). A purity below 1 is written under its point. A
    ``measure_reference`` line is dashed and named where the name covers no data. The
    horizontal label names the value source, ``(executed)`` or ``(declared)``. For
    ``growth_rate``, no line joins the runs whose requested rate the optimizer clipped, and
    the label adds "before clipping": the executed options keep the requested rate, and only
    the recorded first exploration growth rate shows the clipped start (see
    :func:`_mark_clipped_growth`).

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Drawn batch cases; ``reference_id`` links a derived case to its reference.
    metrics : Sequence[BoxRunMetrics]
        Metrics aligned with ``cases``, each with a retained history.
    measure : Callable[[BoxRunMetrics], float]
        Final measure of one run.
    measure_label : str
        Axis label of the measure.
    executed_options : Sequence[BoxSsoOptions | ComponentSsoOptions] or None
        Options that each drawn run used, aligned with ``cases``, or ``None`` to read the
        declared case options.
    notes : Sequence[str]
        Caption lines, for example the definition of a normalization.
    measure_reference : tuple of (float, str) or None
        Value and name of a dashed box-run guide line in the measure panel, or ``None``.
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
        If a save fails a check.
    """
    figures: list[Figure] = []

    def values(
        selected: Sequence[int], option_value: Mapping[int, float]
    ) -> tuple[np.ndarray, ...]:
        """Return option values, last measures, total evaluations, and last purities of runs.

        ``selected`` holds case positions; ``option_value`` maps each related case position
        to its selected option value.
        """
        return (
            np.asarray([option_value[index] for index in selected], dtype=float),
            np.asarray([measure(metrics[index]) for index in selected], dtype=float),
            np.asarray(
                [_last(metrics[index].cumulative_evaluations, "evaluations") for index in selected],
                dtype=float,
            ),
            np.asarray([_last(metrics[index].purity, "purity") for index in selected], dtype=float),
        )

    for selection in sensitivity_selections(cases, executed_options=executed_options):
        option_name = selection.option_name
        reference_index = selection.reference_index
        reference = cases[reference_index]
        related = [int(index) for index in selection.related_indices]
        individual = [int(index) for index in selection.individual_indices]
        # The selected option values, executed or declared; the reference is related too.
        option_value = dict(zip(related, selection.related_values.tolist(), strict=True))
        all_values = values(related, option_value)
        individual_values = values(individual, option_value)
        reference_values = values([reference_index], option_value)
        figure, axes = _new_figure(
            3, size=_figure_size(6.4, 6.8, 3.9), height_ratios=(1.5, 1.0, 0.8)
        )
        figures.append(figure)
        # Context runs are small grey dots: an open marker means a last sample purity
        # below 1 in every batch view.
        all_style: dict[str, Any] = {
            "linestyle": "none",
            "marker": "o",
            "markersize": _mark(4.5),
            "color": _CONTEXT_COLOR,
            "markeredgecolor": "#888888",
            "markeredgewidth": _line(0.6),
            "zorder": 2.0,
            **all_options,
        }
        individual_style: dict[str, Any] = {
            "linestyle": "-",
            "linewidth": _line(1.4),
            "marker": "o",
            "markersize": _mark(5.5),
            "color": item_color(0),
            "zorder": 3.0,
            **individual_options,
        }
        reference_style: dict[str, Any] = {
            "linestyle": "none",
            "marker": "D",
            "markersize": _mark(6.0),
            "color": _REFERENCE_RUN_COLOR,
            "zorder": 3.5,
        }
        ylabels = (measure_label, "total evaluations", "last sample\npurity")
        below = individual_values[3] < 1.0
        context_below = all_values[3] < 1.0
        # A run whose requested growth rate was clipped ran at another rate: it is drawn
        # as a marker without a line, so no line suggests an effect of the option. The
        # test compares the recorded start rate with the selected option value, with the
        # tolerance of the clipping marks (_CLIPPED_RATE_RTOL, _CLIPPED_RATE_ATOL).
        clipped = np.asarray(
            [
                option_name == "growth_rate"
                and (rate := _executed_growth_rate(metrics[index])) is not None
                and not np.isclose(
                    rate, option_value[index], rtol=_CLIPPED_RATE_RTOL, atol=_CLIPPED_RATE_ATOL
                )
                for index in individual
            ],
            dtype=bool,
        )
        for row, (axis, ylabel) in enumerate(zip(axes, ylabels, strict=True)):
            axis.plot(all_values[0], all_values[row + 1], **all_style)
            if np.any(context_below):
                # A darker, wider edge than the filled dots: the white face of a small open
                # marker is the only cue of its purity.
                axis.plot(
                    all_values[0][context_below],
                    all_values[row + 1][context_below],
                    **{
                        **all_style,
                        "markerfacecolor": "white",
                        "markeredgecolor": NEUTRAL_COLOR,
                        "markeredgewidth": _line(1.0),
                        "zorder": 2.1,
                    },
                )
            axis.plot(
                individual_values[0][~clipped],
                individual_values[row + 1][~clipped],
                **individual_style,
            )
            if np.any(clipped):
                # No line joins the clipped runs: they ran at another rate, so a line
                # would show a trend that the option did not cause.
                axis.plot(
                    individual_values[0][clipped],
                    individual_values[row + 1][clipped],
                    **{**individual_style, "linestyle": "none"},
                )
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
                    markeredgewidth=_line(1.2),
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
                    "markeredgewidth": _line(1.2),
                    # The reference point lies inside every panel, but its diamond near
                    # purity 1 reaches above the purity panel: it is drawn whole.
                    "clip_on": False,
                },
            )
            axis.set_ylabel(ylabel)
        if measure_reference is not None:
            # Dashed, as the box run in every batch view.
            axes[0].axhline(
                measure_reference[0], color=NEUTRAL_COLOR, linestyle="--", linewidth=_line(1.0)
            )
        axes[0].margins(y=0.15)
        _minimum_span(
            axes[0],
            [
                *all_values[1],
                *(() if measure_reference is None else (measure_reference[0],)),
            ],
        )
        axes[0].yaxis.set_major_locator(tick_locator(5))
        # Only finite totals set the axis: an unavailable total (NaN or infinite) draws no
        # point, and without a finite total the axis keeps the range 0 to 1.15.
        largest_cost = max([1.0, *(float(cost) for cost in all_values[2] if np.isfinite(cost))])
        axes[1].set_ylim(0.0, 1.15 * largest_cost)
        _thousands_axis(axes[1], largest_cost, ylabels[1], which="y")
        _fraction_axis(axes[2])
        _log_if_wide(axes[2], [all_values[0]], "x")
        axes[2].margins(x=0.06)
        # The label names the source of the values; a clipped start rate adds "before
        # clipping", because the values are the requested rates.
        source = selection.value_source.value
        axes[2].set_xlabel(
            f"option {_identifier(option_name)} "
            + (f"({source}, before clipping)" if np.any(clipped) else f"({source})")
        )
        # Values that differ only by rounding, such as 0.15 and 3 * 0.05, are one setting.
        tested = np.unique(np.round(all_values[0], 12))
        spread = float(np.ptp(tested)) if tested.size > 1 else 0.0
        if (
            1 < tested.size <= 8
            and axes[2].get_xscale() == "linear"
            # 5 % of the axis at the full width; a one-column axis is about half as
            # wide, so its tick labels need about twice that share.
            and float(np.diff(tested).min())
            >= 0.05 * spread * (COLUMN_LAYOUTS["full"].width / _LAYOUT.get().width)
        ):
            # Ticks at the tested values only, when they are far enough apart to read:
            # no tick then suggests an untested setting.
            axes[2].set_xticks(tested, _tick_texts(tested))
        figure_notes = [
            *notes,
            "(executed): values from the options that each run used"
            if selection.value_source is OptionValueSource.EXECUTED
            else "(declared): values from the batch cases, which can differ from the options "
            "that ran",
        ]
        if np.any(clipped):
            figure_notes.append("no line joins the runs that started at a clipped rate")
        if option_name == "growth_rate":
            # A requested rate outside the rate bounds is clipped at run start; the
            # recorded first rate shows it, so the plateau that it causes is explained.
            figure_notes.extend(
                _mark_clipped_growth(
                    axes,
                    all_values[0],
                    [_executed_growth_rate(metrics[index]) for index in related],
                )
            )
        # A sampled purity below 1 is hard to tell from 1 at this scale: write it.
        for tested_value, purity in zip(individual_values[0], individual_values[3], strict=True):
            if purity < 1.0:
                axes[2].annotate(
                    f"{purity:.3f}",
                    xy=(float(tested_value), float(purity)),
                    xytext=(0.0, -9.0),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=text_size("text"),
                    path_effects=[patheffects.withStroke(linewidth=_line(2.0), foreground="white")],
                )
        # Equal totals of the joined runs form a flat line: its value is written once, above
        # the last joined point, so it reads without an estimate between the ticks. The text
        # ends at that point, so a "+n hidden" count, below left of the marker, stays clear.
        costs = np.append(individual_values[2], reference_values[2])
        if costs.size > 2 and np.all(np.isfinite(costs)) and np.all(costs == costs[0]):
            last = int(np.nanargmax(individual_values[0]))
            axes[1].annotate(
                "joined runs: " + _count_texts(np.append(all_values[2], costs[0]))[-1],
                xy=(float(individual_values[0][last]), float(costs[0])),
                xytext=(-6.0, 5.0),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=text_size("text"),
                path_effects=[patheffects.withStroke(linewidth=_line(2.0), foreground="white")],
            )
        figure.align_ylabels(axes)
        context = [index for index in related if index not in individual]
        shown = [reference_index, *(index for index in individual if index != reference_index)]
        shown_values = values(shown, option_value)
        context_values = values(context, option_value)
        # The outline of each marker as drawn: open markers get their own edge width.
        individual_outline = (_outline(individual_style), _outline(individual_style, _line(1.2)))
        context_outline = (_outline(all_style), _outline(all_style, _line(1.0)))
        counted, fills = _count_hidden(
            axes,
            shown_values,
            context_values,
            (
                [
                    _outline(reference_style, _line(1.2)),
                    *(individual_outline[bool(purity < 1.0)] for purity in shown_values[3][1:]),
                ],
                [context_outline[bool(purity < 1.0)] for purity in context_values[3]],
            ),
            _identifier(reference.id),
        )
        if counted:
            figure_notes.append(
                "+n hidden: n more runs under the marker, with their values where they differ"
            )
        if "open" in fills:
            figure_notes.append("(k open): k of the hidden runs have a last sample purity below 1")
        if "filled" in fills:
            figure_notes.append("(k filled): k of the hidden runs have a last sample purity of 1")
        # Each panel needs the option value of a run and one of its last values.
        figure_notes.extend(_omission_lines([_item_count("runs", all_values, shared=True)]))
        _legend_above(
            figure,
            [
                # The keys copy the drawn markers: open when every such marker is open,
                # and without a line when no line joins the runs (all clipped).
                Line2D(
                    [],
                    [],
                    **{
                        **individual_style,
                        **({"linestyle": "none"} if int(np.count_nonzero(~clipped)) < 2 else {}),
                        **(
                            {"markerfacecolor": "white", "markeredgewidth": _line(1.2)}
                            if bool(np.all(below))
                            else {}
                        ),
                        "label": f"only {_identifier(option_name)} changed",
                    },
                ),
                Line2D(
                    [],
                    [],
                    **{
                        **reference_style,
                        **(
                            {"markerfacecolor": "white", "markeredgewidth": _line(1.2)}
                            if float(reference_values[3][0]) < 1.0
                            else {}
                        ),
                        "label": f"reference run {_identifier(reference.id)}",
                    },
                ),
                # The context key only when a context run is visible: the runs of
                # the line lie on top of their own context dots.
                *(
                    (
                        Line2D(
                            [],
                            [],
                            **{**all_style, "label": "other runs (other options differ)"},
                        ),
                    )
                    if context
                    else ()
                ),
                *(
                    (_open_key(),)
                    if bool(np.any(below))
                    or bool(np.any(context_below))
                    or float(reference_values[3][0]) < 1.0
                    else ()
                ),
            ],
            figure_notes,
        )
        if measure_reference is not None:
            # Named last, in the final layout, where its name covers no data and no
            # other text.
            figure.draw_without_rendering()
            _name_guide(
                axes[0],
                measure_reference[0],
                measure_reference[1],
                [
                    (all_values[0], all_values[1]),
                    (individual_values[0], individual_values[1]),
                ],
            )
        use_exact_decimal_ticks(figure)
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
    measure_reference: tuple[float, str] | None = None,
    collated_options: PlotOptions,
    scatter_options: PlotOptions,
    save_folder: Path | None,
    save_options: PlotOptions,
) -> list[Figure]:
    """Create the unmanaged comparison figures of a batch.

    The figures are ``PerformanceComparison-Evaluations``, ``PerformanceComparison-Cost``
    (see :func:`_cost_figure`), and ``PerformanceComparisonFinal`` (see
    :func:`_final_values_figure`); :func:`plot_batch_box_metrics` describes them.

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
    measure_reference : tuple of (float, str) or None, default=None
        Value and name of the box-run guide of the cost view, or ``None``.
    collated_options, scatter_options : PlotOptions
        Line properties that override the history lines, and the run markers of the cost
        and final-value views.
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
    final = _final_values(metrics, lambda item: _last(measure(item), "measure"))
    # With many runs, the non-dominated runs of the cost view keep an item color, so the
    # reader can follow the runs that matter; the eight item colors limit them to eight.
    references = set(_reference_indices(cases))
    highlighted = [
        index for index in _non_dominated(final[0], final[2]) if index not in references
    ][: len(ITEM_COLORS)]
    styles, run_handles = _history_styles(
        cases, [item.purity.size for item in metrics], collated_options, highlighted
    )
    runs: list[tuple[BoxRunMetrics, dict[str, Any]]] = []
    handles: list[Artist] = []
    if box_run is not None:
        runs.append((box_run, _box_run_style(box_run.purity.size)))
        handles.append(
            Line2D(
                [],
                [],
                **{
                    **runs[0][1],
                    "markevery": None,
                    **(
                        {"markerfacecolor": "white"}
                        if box_run.purity.size and float(box_run.purity[-1]) < 1.0
                        else {}
                    ),
                },
            )
        )
    runs.extend(zip(metrics, styles, strict=True))
    handles.extend(run_handles)

    # The measure and the purity over the cost of the runs.
    figure, ((measure_axes, (bottom,), _),), peak_notes = _history_figure(
        [(item.cumulative_evaluations, measure(item), style) for item, style in runs],
        (1.6, 1.0),
        scale_values=_last_values([measure(item) for item, _ in runs]),
    )
    # The legend of named runs and the caption take up to four lines each: the figure is
    # 0.6 inch higher, so the two panels keep room for their two-line axis labels. A
    # one-column figure grows by its legend and caption instead (see _grow).
    if not _one_column() and figure not in _FIXED_SHAPES:
        grown = figure.get_figheight() + 0.6
        figure.set_size_inches(
            nearest_shape_size(figure.get_figwidth(), grown, minimum_height=grown)
        )
    figures.append(figure)
    top = measure_axes[-1]
    any_open = False
    # The purity panel alternates the markers of equal values as the measure panel does.
    purity_taken: set[tuple[float, float]] = set()
    alternated = False
    for item, style in runs:
        alternated |= _plot_curve(
            bottom, item.cumulative_evaluations, item.purity, style, taken=purity_taken
        )
        for axis in measure_axes:
            any_open |= _mark_open_end(
                axis, item.cumulative_evaluations, measure(item), item.purity, style
            )
        _mark_open_end(bottom, item.cumulative_evaluations, item.purity, item.purity, style)
    if box_run is not None and box_run.purity.size:
        # The box run often ends where a reference run ends. Its end square is larger and
        # lies below the run markers, as a frame around them, so neither hides the other.
        box_style = runs[0][1]
        end_style: dict[str, Any] = {
            "linestyle": "none",
            "marker": "s",
            "markersize": float(box_style["markersize"]),
            "color": box_style["color"],
            "markerfacecolor": "white" if float(box_run.purity[-1]) < 1.0 else "#808080",
            "markeredgewidth": _line(1.2),
            "zorder": 2.8,
        }
        for axis, values in (
            *((axis, measure(box_run)) for axis in measure_axes),
            (bottom, box_run.purity),
        ):
            low, high = sorted(axis.get_ylim())
            if np.isfinite(values[-1]) and low <= float(values[-1]) <= high:
                axis.plot(box_run.cumulative_evaluations[-1:], values[-1:], **end_style)
    top.set_ylabel(measure_label)
    bottom.set_ylabel("sample purity")
    _fraction_axis(bottom)
    bottom.set_xlim(left=0.0)
    # The named runs (references, highlighted runs, and the box run) are named again at
    # their ends, where their end markers often coincide.
    # The end label names a run by its full case ID: the legend label adds a role suffix,
    # such as " (reference)", which the case ID itself may also contain. The box run keeps
    # its legend label.
    run_names = [str(style["label"]) for _, style in runs[: len(runs) - len(cases)]] + [
        _identifier(case.id) for case in cases
    ]
    named = [
        (item, style, name)
        for (item, style), name in zip(runs, run_names, strict=True)
        if not str(style.get("label", "_")).startswith("_") and item.purity.size
    ]
    # A degree sign after a name marks a last sample purity below 1, also when the open end
    # marker hides under another marker.
    marked_names = len(named) <= 8 and any(float(item.purity[-1]) < 1.0 for item, _, _ in named)
    if len(named) <= 8:
        _end_labels(
            top,
            [
                (
                    float(item.cumulative_evaluations[-1]),
                    float(measure(item)[-1]),
                    _open_name(name, item.purity, method_tag=False),
                    _label_color(style),
                )
                for item, style, name in named
            ],
            [(item.cumulative_evaluations, measure(item)) for item, _, _ in named],
        )
    # The unit rule reads the finite counts only: an unavailable count draws nothing.
    _thousands_axis(
        bottom,
        max(
            [
                0.0,
                *(
                    float(count)
                    for item, _ in runs
                    for count in item.cumulative_evaluations
                    if np.isfinite(count)
                ),
            ]
        ),
        "total evaluations",
        narrow=False,
    )
    figure.align_ylabels(figure.axes)
    if alternated and _ALTERNATE_NOTE not in peak_notes:
        peak_notes.append(_ALTERNATE_NOTE)
    many_notes = (
        ("grey: other runs; colored: the non-dominated runs of the cost view",)
        if len(cases) > _MANY_RUNS and highlighted
        else ()
    )
    # One record per run and iteration. The measure panel needs its total and its measure,
    # and the purity panel its total and its purity.
    measures = np.concatenate([np.asarray(measure(item), dtype=float) for item, _ in runs])
    records = _item_count(
        "records",
        [
            np.concatenate(
                [np.asarray(item.cumulative_evaluations, dtype=float) for item, _ in runs]
            ),
            measures,
            np.concatenate([np.asarray(item.purity, dtype=float) for item, _ in runs]),
        ],
        [measures] if top.get_yscale() == "log" else (),
        shared=True,
    )
    _legend_above(
        figure,
        [*handles, *((_open_key(),) if any_open else ())],
        (
            *notes,
            *many_notes,
            *peak_notes,
            *((_DEGREE_NOTE,) if marked_names else ()),
            *_omission_lines([records]),
        ),
    )
    use_exact_decimal_ticks(figure)
    _retain_figure(
        figures, figure, save_folder, "PerformanceComparison-Evaluations", False, save_options
    )

    box_final = (
        None
        if box_run is None
        else _final_values((box_run,), lambda item: _last(measure(item), "measure"))
    )
    costs = {float(value) for value in final[2] if np.isfinite(value)}
    if len(costs) > 1:
        # With one common cost, the cost plane is a single column of points: the
        # final-value view shows the same ranking with names and values.
        figures.append(
            _cost_figure(
                cases, final, box_final, final_label, notes, scatter_options, measure_reference
            )
        )
        use_exact_decimal_ticks(figures[-1])
        _retain_figure(
            figures, figures[-1], save_folder, "PerformanceComparison-Cost", False, save_options
        )
    figures.append(
        _final_values_figure(cases, final, box_final, final_label, notes, scatter_options)
    )
    use_exact_decimal_ticks(figures[-1])
    _retain_figure(
        figures, figures[-1], save_folder, "PerformanceComparisonFinal", False, save_options
    )
    return figures


def _final_values(
    metrics: Sequence[BoxRunMetrics],
    measure: Callable[[BoxRunMetrics], float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return arrays of the last measure, last sample purity, and total evaluations per run.

    ``measure`` returns the last measure of one run. Raises ValueError if a series is empty.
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
    is below 1 has an open marker with a white face.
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
            "markersize": _mark(6.0 if marker == "o" else 5.5),
            "color": color,
            "markeredgecolor": color,
            "markeredgewidth": _line(1.2),
            # An open marker has a white face, so a line or band under it does not tint it:
            # the open marker always means a last sample purity below 1.
            "markerfacecolor": "white" if is_below else color,
            "zorder": 3.5 if is_reference else 3.0,
            **scatter_options,
        }
        groups.append((members, style, label))
    return groups


def _open_key() -> Line2D:
    """Return the legend key "open: last sample purity below 1", a neutral open circle."""
    return Line2D(
        [],
        [],
        linestyle="none",
        marker="o",
        markersize=_mark(6.0),
        markerfacecolor="none",
        markeredgecolor=NEUTRAL_COLOR,
        markeredgewidth=_line(1.2),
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
        Whether a marker was drawn. A history whose last value is not finite, or lies
        outside the fixed limits of its panel, gets none.
    """
    if not (len(x) and len(y) and purity.size and float(purity[-1]) < 1.0):
        return False
    if not np.isfinite(float(np.asarray(y)[-1])):
        # A history that ends in a gap has no last point to mark.
        return False
    if not axis.get_autoscaley_on():
        # A panel with fixed limits, such as either side of an axis break, marks only its
        # own points: a marker cut at the edge would look like a value there.
        low, high = sorted(axis.get_ylim())
        if not low <= float(np.asarray(y)[-1]) <= high:
            return False
    color = style.get("color", NEUTRAL_COLOR)
    marker = style.get("marker", "o")
    layer = float(style.get("zorder", 3.0))
    # The white face and the outline are separate layers: every face of a layer lies below
    # every outline, so two open ends close together stay two separate rings. The ring is
    # no heavier than the line of its run: the rings of thin grey context runs that end
    # close together keep a gap between their outlines.
    ring = min(_line(1.2), float(style.get("linewidth", _line(1.2))))
    for face, edge, width, above in (
        ("white", "none", 0.0, 0.1),
        ("none", style.get("markeredgecolor", color), ring, 0.15),
    ):
        axis.plot(
            np.asarray(x)[-1:],
            np.asarray(y)[-1:],
            linestyle="none",
            marker="o" if marker in (None, "none", "") else marker,
            # The size of the run's own marker, so an open end does not look emphasized.
            markersize=max(float(style.get("markersize", _mark(4.5))), _mark(6.0)),
            markerfacecolor=face,
            markeredgecolor=edge,
            markeredgewidth=width,
            zorder=layer + above,
            label="_nolegend_",
        )
    return True


def _thousands_axis(
    axis: Axes, largest: float, label: str, *, which: str = "x", narrow: bool = True
) -> None:
    """Label a count axis in thousands when its values reach 10 000.

    Every count axis of the batch views uses this rule, so a reader meets one convention:
    from 10 000 on, the ticks show thousands (10, 20, 30) and the label says so. Five-digit
    tick labels would touch in a narrow panel.

    Parameters
    ----------
    axis : Axes
        Axes with a count coordinate.
    largest : float
        Largest plotted count.
    label : str
        Axis label without unit.
    which : str, default="x"
        Coordinate of the counts: ``"x"`` or ``"y"``.
    narrow : bool, default=True
        Whether the panel is narrow: it then gets about four ticks and the unit on a second
        label line; otherwise about six ticks and one label line. At one column, the panels
        are about half as wide, so they get about half as many ticks.
    """
    coordinate = axis.xaxis if which == "x" else axis.yaxis
    bins = 4 if narrow else 6
    coordinate.set_major_locator(tick_locator(bins // 2 if _one_column() else bins, integer=True))
    if largest >= 1e4:
        from .plotting import _scaled_tick_formatter

        coordinate.set_major_formatter(_scaled_tick_formatter(coordinate, 1e-3))
        text = f"{label}\n(thousands)" if narrow else f"{label} (thousands)"
    else:
        text = label
    (axis.set_xlabel if which == "x" else axis.set_ylabel)(text)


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
            # The key copies a drawn marker: filled when a filled one is drawn, else open.
            filled = next((style for _, style, name in groups if name == label), None)
            shown = filled if filled is not None else styles[0]
            keys.append(
                Line2D(
                    [],
                    [],
                    **{
                        **shown,
                        "markerfacecolor": shown["markeredgecolor"]
                        if filled is not None
                        else "none",
                        "label": label,
                    },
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
    measure_reference: tuple[float, str] | None = None,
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
    measure_reference : tuple of (float, str) or None, default=None
        Value and name of a dashed box-run guide line, such as ``V = V_box`` at 1, or
        ``None``.

    Returns
    -------
    Figure
        Unmanaged figure.

    Notes
    -----
    A grey ring marks each non-dominated run (see the module docstring), and the caption
    states the rule. When a ring encloses the marker center of a dominated run, the label of
    the ringed run ends in "(non-dominated)", because the ring alone does not show which of
    the two runs it marks. Runs with equal cost and equal measure share one point. When the
    non-dominated runs lie at two or more points, a wide light grey step line joins them into
    the front; its legend key says that it ignores the sample purity. When the runs that
    reached purity 1 form a front of two or more points, a dark dash-dot line on top shows
    it, so both fronts stay visible where they share a path. Points are
    labeled with their case IDs where the labels fit (see :func:`_label_points`); the
    reference and non-dominated runs come first. With more than ``_MANY_RUNS`` runs, a
    cluster of overlapping points gets a capital letter, and a run whose name finds no room
    gets its case number (position in ``cases`` plus one). A key lists the members of each
    cluster with their last measures, from the highest point to the lowest, and names the
    numbers. A short key (up to three clusters and two numbers) is a few lines at the top of
    the caption; a longer key is a table below the plot. The key stands below the plot, so
    the figure keeps the width of the other views; at the full width, the figure of many
    runs is square.
    """
    measure, purity, evaluations = final
    # Many runs crowd into clusters: those get letters, listed in a key below the plot. The
    # key table starts without height; it gets its height when the labels need a table, and
    # it is removed when they do not.
    many = len(cases) > _MANY_RUNS
    # A golden landscape at the full width; many runs get a square, which has room for their
    # labels and the key below the plot. At one column, the key adds its own height.
    size = _figure_size(6.4, 4.8, 2.5)
    if many:
        figure, (axis, key) = _new_figure(
            2,
            1,
            size=size if _one_column() else nearest_shape_size(6.4, 6.4),
            height_ratios=(1.0, 1e-6),
            sharex=False,
        )
        key.set_axis_off()
    else:
        figure, (axis,) = _new_figure(size=size, landscape=True)
        key = None
    # A run without a finite measure or cost has no place in the cost plane; the final-value
    # view still lists it.
    finite = np.isfinite(measure) & np.isfinite(evaluations)
    front = _non_dominated(measure, evaluations)
    groups = _run_markers(cases, purity, scatter_options)
    for members, style, _ in groups:
        # A white halo of 0.6 pt around each marker, drawn with that marker, keeps two runs at
        # almost one point two marks: the later one cuts its outline into the earlier one.
        halo = patheffects.withStroke(
            linewidth=float(style["markeredgewidth"]) + _line(1.2), foreground="white"
        )
        axis.plot(evaluations[members], measure[members], **{"path_effects": [halo], **style})
    handles = _run_marker_keys(groups)
    # Exactly tied runs share one point: the number of points, not of runs, decides
    # whether a front forms a line.
    front_points = len(set(zip(evaluations[front].tolist(), measure[front].tolist(), strict=True)))
    # The widest drawn line: labels keep clear of its stroke.
    front_width = _line(3.8)
    ring: dict[str, Any] = {
        "linestyle": "-" if front_points > 1 else "none",
        "linewidth": front_width,
        "color": "#c4c4c4",
        "marker": "o",
        "markersize": _mark(12.0),
        "markerfacecolor": "none",
        "markeredgecolor": "#888888",
        "markeredgewidth": _line(1.0),
        "zorder": 2.0,
    }
    front_x = np.repeat(evaluations[front], 2)[1:]
    front_y = np.repeat(measure[front], 2)[:-1]
    axis.plot(front_x, front_y, **{**ring, "marker": "none", "zorder": 1.8})
    axis.plot(evaluations[front], measure[front], **{**ring, "linestyle": "none"})
    # The front ignores the sample purity; its key says so where the reader looks first.
    handles.append(Line2D([], [], **{**ring, "label": "non-dominated (purity ignored)"}))
    # The front above ignores the sample purity. When the runs that reached purity 1 form a
    # front, a dark dash-dot line on top of the wide light one shows it, so a reader sees
    # which tradeoffs hold with full sample purity, also where both fronts share a path.
    pure_measure = np.where(purity >= 1.0, measure, np.nan)
    pure_front = _non_dominated(pure_measure, evaluations)
    pure_x = np.repeat(evaluations[pure_front], 2)[1:]
    pure_y = np.repeat(measure[pure_front], 2)[:-1]
    pure_points = len(
        set(zip(evaluations[pure_front].tolist(), measure[pure_front].tolist(), strict=True))
    )
    # A front of one point (one run, or exactly tied runs) is already ringed or plain: no
    # line to draw.
    if pure_points > 1:
        axis.plot(
            pure_x,
            pure_y,
            linestyle="-.",
            linewidth=_line(1.2),
            color=NEUTRAL_COLOR,
            marker="none",
            zorder=1.9,
        )
        handles.append(
            Line2D(
                [],
                [],
                linestyle="-.",
                linewidth=_line(1.2),
                color=NEUTRAL_COLOR,
                label="front of the runs with purity 1",
            )
        )
    if box_final is not None:
        box_style: dict[str, Any] = {
            "linestyle": "none",
            "marker": "s",
            "markersize": _mark(6.0),
            "color": NEUTRAL_COLOR,
            "zorder": 3.0,
        }
        if float(box_final[1][0]) < 1.0:
            # The open marker means a last sample purity below 1 here too.
            box_style["markerfacecolor"] = "white"
        axis.plot(box_final[2], box_final[0], **box_style)
        handles.append(Line2D([], [], **{**box_style, "label": "box run"}))
        if float(box_final[1][0]) < 1.0 and not bool(np.any(purity < 1.0)):
            # The runs drew no open marker, so the box run alone needs the key.
            handles.append(_open_key())
    axis.set_ylabel(measure_label)
    costs = [*evaluations[finite], *(() if box_final is None else box_final[2])]
    largest_cost = max([1.0, *(float(cost) for cost in costs if np.isfinite(cost))])
    axis.set_xlim(0.0, 1.1 * largest_cost)
    _thousands_axis(axis, largest_cost, "total evaluations", narrow=False)
    axis.margins(y=0.12)
    _minimum_span(axis, [*measure, *(() if box_final is None else box_final[0])])
    axis.yaxis.set_major_locator(tick_locator(5))
    if measure_reference is not None:
        # Dashed, as the box run in every batch view.
        axis.axhline(
            measure_reference[0], color=NEUTRAL_COLOR, linestyle="--", linewidth=_line(1.0)
        )
    # The members are named: a ring can enclose the markers of two runs at one cost.
    caption = (
        *notes,
        "non-dominated ("
        + ", ".join(sorted(_identifier(cases[index].id) for index in front))
        + "): no other run has at least its measure at no more cost"
        " and is strictly better in one",
    )
    # The box run is one more point of the plane.
    omitted = _omission_lines(
        [
            _item_count(
                "runs",
                [
                    np.append(measure, () if box_final is None else box_final[0][:1]),
                    np.append(evaluations, () if box_final is None else box_final[2][:1]),
                ],
            )
        ]
    )
    _legend_above(figure, handles, (*caption, *omitted))
    # The labels need the final axes position, which the layout sets when it draws.
    figure.draw_without_rendering()
    references = _reference_indices(cases)
    references = [index for index in references if finite[index]]
    # The other runs are named in order of crowding: a point with few neighbors has few
    # label places, and a crowded point joins a cluster letter anyway.
    shown = axis.transData.transform(
        np.column_stack((np.where(finite, evaluations, 0.0), np.where(finite, measure, 0.0)))
    )
    near = [
        int(np.count_nonzero(np.hypot(*(shown - shown[index]).T) < 30.0))
        for index in range(len(cases))
    ]
    # A ring that encloses the marker center of a dominated run does not show which of the
    # two runs it marks: the label of the ringed run says so.
    ring_radius = 0.5 * float(ring["markersize"]) * figure.dpi / 72.0
    enclosing = {
        index
        for index in front
        if any(
            finite[other]
            and other not in front
            and float(np.hypot(*(shown[other] - shown[index]))) < ring_radius
            for other in range(len(cases))
        )
    }
    priority = [
        *references,
        *(index for index in front if index not in references),
        *sorted(
            (
                index
                for index in range(len(cases))
                if finite[index] and index not in references and index not in front
            ),
            key=lambda index: (near[index], index),
        ),
    ]
    # At the full width, the figure keeps its shape: the caption and the key below the plot
    # take their height from the plot. The labels need the final plot, so they are placed
    # again whenever the caption or the key changes (at most four passes). At one column, the
    # figure grows by the caption and the key instead, and the plot keeps its size.
    fixed_key = many and not _one_column()
    key_height = 0.0
    shown_caption = (*caption, *omitted)
    symbol = _value_heading(measure_label)
    for attempt in range(4):
        earlier_texts = list(axis.texts)
        marked, merged, unlabeled, numbered, clusters = _label_points(
            axis,
            [float(evaluations[index]) for index in priority],
            [float(measure[index]) for index in priority],
            [
                _identifier(cases[index].id) + (_NON_DOMINATED_SUFFIX if index in enclosing else "")
                for index in priority
            ],
            ()
            if box_final is None
            or not (np.isfinite(box_final[2][0]) and np.isfinite(box_final[0][0]))
            else ((float(box_final[2][0]), float(box_final[0][0])),),
            [
                *(_sample_path(front_x, front_y) if len(front) > 1 else ()),
                *(_sample_path(pure_x, pure_y) if pure_points > 1 else ()),
                # The box-run guide: no label may sit on it.
                *(
                    _sample_path(np.asarray(axis.get_xlim()), np.full(2, measure_reference[0]))
                    if measure_reference is not None
                    else ()
                ),
            ],
            front_width,
            [bool(purity[index] < 1.0) for index in priority],
            [str(index + 1) for index in priority] if many else None,
            letters=many,
            # A non-dominated run is ringed: its labels keep clear of the ring.
            radii=[
                0.5 * float(ring["markersize"]) + 0.5 * float(ring["markeredgewidth"])
                if index in front
                else 0.5 * _mark(6.0) + 0.5 * _line(1.2)
                for index in priority
            ],
        )
        numbered_runs = sorted(set(priority[position] for position in numbered))
        cluster_runs = [
            (letter, [priority[position] for position in members]) for letter, members in clusters
        ]
        # A short key (up to three clusters and up to two case numbers) is a few footer
        # lines; a longer key is a table below the plot, with every number in it.
        has_key = key is not None and key in figure.axes
        table = has_key and (len(cluster_runs) > 3 or len(numbered_runs) > 2)
        key_numbers = numbered_runs if table else []
        needed = 0.0
        if key is not None and has_key:
            key.clear()
            key.set_axis_off()
        if key is not None and table:
            lines = _number_key(
                key,
                cases,
                purity,
                key_numbers,
                cluster_runs,
                measure,
                symbol,
                # Two tables side by side fit one column of a paper; three fit the full width.
                columns=2 if _one_column() else 3,
            )
            # The key takes its lines (line spacing 1.35) plus a small margin.
            needed = lines * text_size("text") * 1.35 / 72.0 + 0.1
        # The key notes come first, directly below the plot, so a reader finds a cluster
        # letter and its runs on a short path.
        key_notes: list[str] = []
        if cluster_runs or key_numbers:
            key_notes.append(
                "key: "
                + "; ".join(
                    (
                        [f"letter = overlapping points, highest first, with their {symbol}"]
                        if cluster_runs
                        else []
                    )
                    + (["number = case number"] if key_numbers else [])
                )
            )
        key_runs = [*key_numbers, *(index for _, members in cluster_runs for index in members)]
        if not table:
            # Each cluster on one line: its letter, then its runs from the highest point to
            # the lowest, each with its value, in one number format. A reference run says so:
            # the reference marker of the cluster belongs to it.
            members = [index for _, group in cluster_runs for index in group]
            values = iter(_fixed_decimals(np.asarray(measure[members], dtype=float)))
            key_notes.extend(
                f"{letter}: "
                + ", ".join(
                    _identifier(cases[index].id)
                    + (r"$^{\circ}$" if purity[index] < 1.0 else "")
                    + (_REFERENCE_SUFFIX if index in references else "")
                    + f" {next(values)}"
                    for index in group
                )
                for letter, group in cluster_runs
            )
            if numbered_runs:
                # One or two numbers need no table: a footer line names them.
                key_notes.append(
                    "numbers: "
                    + ", ".join(
                        f"{index + 1} = {_identifier(cases[index].id)}"
                        + (r"$^{\circ}$" if purity[index] < 1.0 else "")
                        for index in numbered_runs
                    )
                )
                key_runs.extend(numbered_runs)
        if any(purity[index] < 1.0 for index in key_runs) and not marked:
            # A line of its own, so the symbol and its meaning stay together.
            key_notes.append(r"$^{\circ}$ in the key: last sample purity below 1")
        extra: list[str] = []
        if pure_points == 1 and pure_front != front:
            # Exactly tied runs of that front share its one point; each of them is named.
            names = ", ".join(_identifier(cases[index].id) for index in pure_front)
            extra.append(f"front of the runs with purity 1: {names} alone")
        if merged:
            # The merge rule and the degree sign are explained only when a label uses them.
            extra.append(
                "merged labels: overlapping points from top to bottom"
                + (r"; $^{\circ}$: last sample purity below 1" if marked else "")
            )
        if unlabeled:
            # No run may lose its name without notice.
            extra.append(
                "unlabeled (no room): "
                + ", ".join(_identifier(cases[priority[position]].id) for position in unlabeled)
                + "; see the final-value view"
            )
        full_caption = (*key_notes, *caption, *extra, *omitted)
        drop_key = has_key and not table
        changed = (
            full_caption != shown_caption
            or drop_key
            or (fixed_key and abs(needed - key_height) > 1e-9)
        )
        if not changed or attempt == 3:
            break
        # Apply the new caption and key, then place the labels again in the new plot.
        if full_caption != shown_caption:
            _caption(figure, full_caption)
            shown_caption = full_caption
        if key is not None and drop_key:
            # A key without a table is not needed: its row leaves the layout.
            figure.delaxes(key)
        elif fixed_key and abs(needed - key_height) > 1e-9:
            # The plot and the key share the height of both rows.
            rows_height = axis.get_position().height * figure.get_figheight() + key_height
            key_height = needed
            spec = axis.get_subplotspec()
            if spec is not None:
                spec.get_gridspec().set_height_ratios(
                    [max(rows_height - key_height, 1e-6), max(key_height, 1e-6)]
                )
        figure.draw_without_rendering()
        for text in axis.texts:
            if text not in earlier_texts:
                text.remove()
    # A last pass that still changed the caption or the key applies them without placing
    # the labels again.
    if full_caption != shown_caption:
        _caption(figure, full_caption)
    if key is not None and not table and key in figure.axes:
        figure.delaxes(key)
    if table and _one_column():
        # The figure grows by the key height, so the plot keeps the size its labels were
        # placed in.
        plot_height = axis.get_position().height * figure.get_figheight()
        grown = figure.get_figheight() + needed
        figure.set_size_inches(figure.get_figwidth(), grown)
        spec = axis.get_subplotspec()
        if spec is not None:
            spec.get_gridspec().set_height_ratios([plot_height, needed])
    if measure_reference is not None:
        # Named last, in the final layout, so the name avoids the point labels.
        figure.draw_without_rendering()
        _name_guide(
            axis,
            measure_reference[0],
            measure_reference[1],
            [(evaluations, measure)],
            left_first=True,
        )
    return figure


def _value_heading(measure_label: str) -> str:
    """Return the symbol of an axis label, such as ``$V$``, for a key heading.

    Parameters
    ----------
    measure_label : str
        Axis label that ends with a mathtext symbol, such as ``"last measure $V$"``.

    Returns
    -------
    str
        The last mathtext part of the label, or ``"value"`` when it has none.
    """
    symbols = re.findall(r"\$[^$]+\$", measure_label)
    return symbols[-1] if symbols else "value"


def _number_key(
    key: Axes,
    cases: Sequence[BatchCase],
    purity: np.ndarray,
    indices: Sequence[int],
    clusters: Sequence[tuple[str, Sequence[int]]] = (),
    measure: np.ndarray | None = None,
    value_heading: str = "value",
    columns: int = 3,
) -> int:
    """List cluster members and case numbers with their case IDs in a key below the plot.

    Parameters
    ----------
    key : Axes
        Axes without frame, below the cost view, as wide as the plot.
    cases : Sequence[BatchCase]
        Batch cases; case number n is position n - 1.
    purity : numpy.ndarray
        Last sample purity of each run; a degree sign marks a purity below 1.
    indices : sequence of int
        Positions of the runs labeled by number, in increasing order.
    clusters : sequence of (str, sequence of int), default=()
        Each cluster letter with the positions of its runs, from the highest point to the
        lowest.
    measure : numpy.ndarray or None, default=None
        Last measure of each run. With it, each run in the key shows its value, so the
        order inside a cluster can be checked.
    value_heading : str, default="value"
        Heading of the value column, such as ``$V$``.
    columns : int, default=3
        Number of table columns side by side.

    Returns
    -------
    int
        Number of text lines of the tallest table column, heading included; the caller
        sizes the key axes from it.

    Notes
    -----
    The key is a small table, repeated in ``columns`` blocks side by side: a heading row
    and a thin rule, then an identifier column (letters and numbers, right-aligned), a case
    column, and a value column. A cluster letter stands on the row of its first (highest)
    member; the further members follow without a letter. A cluster never splits across two
    blocks, so its members stay under its letter. The blocks are filled in order, each up
    to about an equal share of the rows.
    """
    # Every run in the key shows its value, in one number format; a reference run says so.
    references = set(_reference_indices(cases))
    members = [*(index for _, group in clusters for index in group), *indices]
    decimals = (
        _fixed_decimals(np.asarray([measure[index] for index in members], dtype=float))
        if measure is not None and members
        else []
    )
    values = iter(decimals)
    entries: list[list[tuple[str, str, str]]] = []
    for letter, group in clusters:
        entries.append(
            [
                (
                    letter if row == 0 else "",
                    _identifier(cases[index].id)
                    + (r"$^{\circ}$" if purity[index] < 1.0 else "")
                    + (_REFERENCE_SUFFIX if index in references else ""),
                    next(values, ""),
                )
                for row, index in enumerate(group)
            ]
        )
    for index in indices:
        entries.append(
            [
                (
                    str(index + 1),
                    _identifier(cases[index].id)
                    + (r"$^{\circ}$" if purity[index] < 1.0 else "")
                    + (_REFERENCE_SUFFIX if index in references else ""),
                    next(values, ""),
                )
            ]
        )
    # Fill the blocks in order; a block takes the next entry while it stays within an equal
    # share of the rows (an entry longer than the share fills a block alone).
    share = -(-sum(len(entry) for entry in entries) // columns)
    blocks: list[list[tuple[str, str, str]]] = [[]]
    for entry in entries:
        if blocks[-1] and len(blocks[-1]) + len(entry) > share and len(blocks) < columns:
            blocks.append([])
        blocks[-1].extend(entry)
    # A heading row first, so each block reads as a key.
    heading = ("", "case", value_heading if measure is not None else "")
    width = 1.0 / columns
    size = text_size("text")
    for block, rows in enumerate(blocks):
        part = [heading, *rows]
        left = block * width
        # Identifiers right-aligned in their own column, names left-aligned after them,
        # values right-aligned at the right edge of the block.
        for text, position, alignment in (
            ([entry[0] for entry in part], left + 0.03, "right"),
            ([entry[1] for entry in part], left + 0.05, "left"),
            ([entry[2] for entry in part], left + width - 0.03, "right"),
        ):
            key.text(
                position,
                1.0,
                "\n".join(text),
                transform=key.transAxes,
                ha=alignment,
                va="top",
                fontsize=size,
                # Computer Modern, as the tick labels (see _new_figure).
                fontfamily="cmr10",
                linespacing=1.35,
            )
        # A thin rule between the heading row and the first entry (half a point below the
        # heading text) makes the key read as a table. The offset is in points, so a
        # later layout change keeps it under the heading.
        key.plot(
            [left, left + width - 0.02],
            [1.0, 1.0],
            transform=key.transAxes
            + ScaledTranslation(0.0, -(size + 0.5) / 72.0, key.figure.dpi_scale_trans),
            color="#bbbbbb",
            linewidth=_line(0.7),
            clip_on=False,
        )
    return 1 + max(len(rows) for rows in blocks)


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
        The same values for the box run, shown in a row of its own above the runs, or
        ``None``.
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
    where colors cannot identify runs. Each last measure, purity, and total is also written
    beside its dot, for exact lookup. Reference runs have a dark diamond; runs whose last
    sample purity is below 1 have an open marker. The
    box run, when given, has a row of its own at the top with a grey square, and a dashed
    line in the measure panel marks its measure; a dotted line there marks the measure of
    the reference run when the batch has exactly one. The purity and evaluation panels
    have no guide lines: with many runs, a guide would cross most markers, and the box and
    reference rows show those values. A thin line separates the groups of runs that share
    a reference.

    The row names keep the tick size: the full-width figure grows with the row count, so its
    rows fit. Only a batch whose rows do not fit the tallest figure shape (1:2, 12.8 inches)
    keeps that shape and shrinks its names, to at least
    :data:`~designoptpy.core.plotting.style.MINIMUM_TEXT_SIZE`; past that size, the figure
    grows taller than 1:2. The single-column names are at that minimum already.
    """
    run_rows = len(cases)
    has_box = box_final is not None
    rows = run_rows + (1 if has_box else 0)
    references = _reference_indices(cases)
    # Rows from the top: the box run first, then the runs in case order.
    all_positions = np.arange(rows, dtype=float)[::-1]
    positions = all_positions[1:] if has_box else all_positions
    # Row names: see the Notes. A row takes 1.3 name sizes, one line and a gap; the panels
    # take 1.6 inches more for their axis labels.
    label_size = text_size("tick")
    rows_height = 0.0
    if not _one_column():
        inches_per_point = 1.3 * rows / 72.0
        tallest = 6.4 / SHAPE_RATIOS["double_portrait"]
        label_size = min(label_size, max(MINIMUM_TEXT_SIZE, (tallest - 1.6) / inches_per_point))
        rows_height = 1.6 + inches_per_point * label_size
    # One column keeps 0.2 inch per row: enough for one line of its 8-point row names.
    figure, axes = _new_figure(
        1,
        3,
        size=_figure_size(
            6.4,
            max(3.4, 1.6 + 0.24 * rows),
            max(1.9, 0.9 + 0.2 * rows),
            minimum_height=rows_height,
        ),
        # At one column, the measure and evaluation panels, which write their values
        # beside the dots, take the width that the purity panel does not need.
        width_ratios=(1.25, 0.75, 1.25) if _one_column() else None,
        sharex=False,
        sharey=True,
    )
    # Guides in the measure panel only: dashed for the box run, dotted for a single
    # reference run.
    guides: list[tuple[float, LineStyleType, str]] = []
    if box_final is not None:
        guides.append((float(box_final[0][0]), "--", "box-run measure"))
    if len(references) == 1:
        guides.append(
            (
                float(final[0][references[0]]),
                ":",
                f"measure of reference run {_identifier(cases[references[0]].id)}",
            )
        )
    groups = _run_markers(cases, final[1], scatter_options)
    box_style: dict[str, Any] = {
        "linestyle": "none",
        "marker": "s",
        "markersize": _mark(6.5),
        "color": NEUTRAL_COLOR,
        "markeredgecolor": NEUTRAL_COLOR,
        "markeredgewidth": _line(1.2),
        "markerfacecolor": "white"
        if box_final is not None and float(box_final[1][0]) < 1.0
        else NEUTRAL_COLOR,
        "zorder": 3.0,
    }
    # Runs of one reference family share a group; a thin line separates the groups, and
    # the box row. Reference IDs compare exactly, as the batch runner compares them.
    family = [case.reference_id or case.id for case in cases]
    breaks = [
        0.5 * (positions[row - 1] + positions[row])
        for row in range(1, run_rows)
        if family[row] != family[row - 1]
    ]
    if has_box:
        breaks.append(0.5 * (all_positions[0] + all_positions[1]))
    for column, (axis, values, xlabel) in enumerate(
        zip(
            axes,
            final,
            (measure_label, "last sample purity", "total evaluations"),
            strict=True,
        )
    ):
        if column == 0:
            for guide, line_style, _ in guides:
                axis.axvline(
                    guide,
                    color=NEUTRAL_COLOR,
                    linestyle=line_style,
                    linewidth=_line(1.1),
                    zorder=1.0,
                )
        for members, style, _ in groups:
            axis.plot(values[members], positions[members], **style)
        if box_final is not None:
            axis.plot(box_final[column][:1], all_positions[:1], **box_style)
        for height in breaks:
            axis.axhline(height, color="#bbbbbb", linewidth=_line(0.7), zorder=0.5)
        axis.set_xlabel(_panel_label(xlabel))
        # Faint row guides help the eye follow one run across the three panels.
        axis.grid(visible=True, axis="y", alpha=0.15)
        axis.grid(visible=True, axis="x")
        if column > 0:
            # Only the first panel names the rows, with short row ticks (as DesignOptRs).
            axis.tick_params(axis="y", length=0)
    names = [_identifier(case.id) for case in cases]
    axes[0].set_yticks(all_positions, (["box run"] if has_box else []) + names)
    axes[0].tick_params(axis="y", labelsize=label_size)
    axes[0].set_ylim(-0.7, rows - 0.3)
    measures = np.append(final[0], box_final[0][:1]) if box_final is not None else final[0]
    purities = np.append(final[1], box_final[1][:1]) if box_final is not None else final[1]
    totals = np.append(final[2], box_final[2][:1]) if box_final is not None else final[2]
    row_positions = np.append(positions, all_positions[:1]) if has_box else positions
    _log_if_wide(axes[0], [measures], "x")
    axes[0].margins(x=0.1)
    _minimum_span(axes[0], [*measures, *(guide for guide, _, _ in guides)], "x")
    if axes[0].get_xscale() == "linear":
        if _one_column():
            _two_ticks(axes[0])
        else:
            axes[0].xaxis.set_major_locator(tick_locator(5))
    _write_row_values(
        axes[0],
        measures,
        row_positions,
        _fixed_decimals(measures),
        guides=[guide for guide, _, _ in guides],
    )
    _fraction_axis(axes[1], "x")
    _write_row_values(
        axes[1], purities, row_positions, [f"{float(purity):.3f}" for purity in purities]
    )
    # Evaluations are counts: the axis starts at zero, with room for the largest marker.
    # Only finite totals set the axis; an unavailable total has no dot and no text.
    largest = max([0.0, *(float(total) for total in totals if np.isfinite(total))])
    axes[2].set_xlim(0.0, 1.1 * largest if largest > 0.0 else 1.0)
    _thousands_axis(axes[2], largest, _panel_label("total evaluations"))
    _write_row_values(axes[2], totals, row_positions, _count_texts(totals))
    handles = _run_marker_keys(groups)
    if box_final is not None:
        handles.append(Line2D([], [], **{**box_style, "label": "box run"}))
        if float(box_final[1][0]) < 1.0 and not bool(np.any(final[1] < 1.0)):
            # Only the box run is open, so the open key is needed for it alone.
            handles.append(_open_key())
    for _, line_style, label in guides:
        handles.append(
            Line2D(
                [],
                [],
                color=NEUTRAL_COLOR,
                linestyle=line_style,
                linewidth=_line(1.1),
                label=label,
            )
        )
    # A nonfinite value has no dot and no text, so its run leaves that panel.
    _legend_above(
        figure,
        handles,
        (
            *notes,
            *_omission_lines([_item_count("runs", [measures, purities, totals], shared=True)]),
        ),
    )
    return figure


def _fixed_decimals(values: np.ndarray) -> list[str]:
    """Format values of one quantity with one number of decimals and three digits at most.

    Parameters
    ----------
    values : numpy.ndarray
        Values of one quantity, such as the last measures of all runs.

    Returns
    -------
    list of str
        One text per value; the number of decimals gives the largest magnitude three
        significant digits, so all values of the figure share it. When two different values
        would read the same, up to two more decimals are added, so a reader sees that the
        dots differ. A value that is not finite becomes ``"unavailable"``. Magnitudes outside
        0.001 to 10 000 use the power of ten form of :func:`_number`.
    """
    finite = np.abs(values[np.isfinite(values)])
    largest = float(finite.max()) if finite.size else 0.0
    if largest and not 1e-3 <= largest < 1e4:
        return [_number(float(value)) if np.isfinite(value) else "unavailable" for value in values]
    decimals = max(0, 2 - int(np.floor(np.log10(largest)))) if largest else 0
    distinct = np.unique(values[np.isfinite(values)])
    for _ in range(2):
        texts = {f"{value:.{decimals}f}" for value in distinct}
        if len(texts) == distinct.size:
            break
        decimals += 1
    return [f"{value:.{decimals}f}" if np.isfinite(value) else "unavailable" for value in values]


def _tick_texts(values: np.ndarray) -> list[str]:
    """Format tick values with one number of decimals, the fewest that show each exactly.

    Parameters
    ----------
    values : numpy.ndarray
        Tick values, such as the tested option values.

    Returns
    -------
    list of str
        Texts such as ``0.05``, ``0.10``, ``1``: every tick of the axis that is not a whole
        number has the same number of decimals, at most twenty, and enough to write each
        value to a relative error of 1e-9, so small distinct values such as ``1e-10`` and
        ``2e-10`` keep distinct texts (``0.0000000001``, ``0.0000000002``); distinct values
        get more decimals until their texts differ (``1`` and ``1.0000000001``). A whole
        number has no decimals, as on the other axes (see ``use_exact_decimal_ticks``).
    """
    decimals = 0
    while decimals < 20 and any(
        abs(round(float(value), decimals) - float(value)) > 1e-9 * abs(float(value))
        for value in values
    ):
        decimals += 1
    # Distinct values keep distinct texts, also when they agree to the relative error above.
    distinct = len({float(value) for value in values})
    while decimals < 20 and len({f"{float(value):.{decimals}f}" for value in values}) < distinct:
        decimals += 1
    return [_whole_without_decimals(f"{float(value):.{decimals}f}") for value in values]


def _whole_without_decimals(text: str) -> str:
    """Return the fixed-point ``text`` without its decimals when they are all zero."""
    whole, _, fraction = text.partition(".")
    if fraction.strip("0"):
        return text
    return "0" if whole == "-0" else whole


def _count_texts(counts: np.ndarray) -> list[str]:
    """Format counts in the unit of their axis (see :func:`_thousands_axis`).

    Parameters
    ----------
    counts : numpy.ndarray
        Counts of one quantity, such as the total evaluations of all runs.

    Returns
    -------
    list of str
        Whole numbers when the largest count is below 10 000; otherwise thousands, matching
        an axis labeled "(thousands)", with the fewest decimals (one to three) that write
        every count exactly, such as ``"22.5"`` or ``"12.345"`` and ``"0.002"``. A count that
        is not finite becomes ``"unavailable"``.
    """
    finite = counts[np.isfinite(counts)]
    thousands = bool(finite.size) and float(finite.max()) >= 1e4
    decimals = 1
    while decimals < 3 and any(
        abs(round(float(value) / 1000, decimals) * 1000 - float(value)) > 1e-6 for value in finite
    ):
        decimals += 1
    return [
        "unavailable"
        if not np.isfinite(value)
        else f"{value / 1000:.{decimals}f}"
        if thousands
        else f"{value:.0f}"
        for value in counts
    ]


def _two_ticks(axis: Axes) -> None:
    """Give the value axis of a narrow one-column dot-chart panel two round ticks.

    The ticks are the two round ticks (steps of 1, 2, or 5) inside the limits that lie
    farthest apart at a distance of an allowed tick step
    (:data:`~designoptpy.core.plotting.figures.TICK_STEPS`), or the one
    tick that lies inside. Ticks 0.85 and 1.00 are never paired: their distance 0.15 is not
    an allowed step.

    Parameters
    ----------
    axis : Axes
        Panel with a linear horizontal value axis and final horizontal limits.

    Notes
    -----
    A one-column panel of a dot chart is about 0.8 inch wide. Three tick labels of four
    or five characters, such as 0.085, touch there. Matplotlib's ``MaxNLocator`` adds
    ticks with a smaller step when fewer than two fall inside the limits, so it cannot
    cap the count. Two ticks far apart still give the scale; the values written beside
    the dots give the exact numbers.
    """
    low, high = sorted(axis.get_xlim())
    ticks = [
        float(tick)
        for tick in MaxNLocator(nbins=2, steps=[1, 2, 5, 10]).tick_values(low, high)
        if low <= tick <= high
    ]
    if len(ticks) > 2:
        # Neighbor ticks always have an allowed distance, so a pair is always found.
        pairs = [
            (last - first, first, last)
            for index, first in enumerate(ticks)
            for last in ticks[index + 1 :]
            if any(
                np.isclose((last - first) / 10.0 ** np.floor(np.log10(last - first)), step)
                for step in TICK_STEPS
            )
        ]
        _, first, last = max(pairs, key=lambda pair: (pair[0], -pair[1]))
        ticks = [first, last]
    axis.set_xticks(ticks)


def _write_row_values(
    axis: Axes,
    values: np.ndarray,
    positions: np.ndarray,
    texts: Sequence[str],
    *,
    guides: Sequence[float] = (),
) -> None:
    """Write the value of each dot of a dot chart beside it, inside the axes.

    The text stands right of its dot, or left of it when the dot lies in the right quarter
    of the panel, so no text leaves the axes. A one-column panel is too narrow for a fixed
    rule: there the text stands where its measured width fits inside the axes, right first,
    and on the side with more room when it fits on neither side. A text that a vertical guide
    line would cross moves away from its dot until it starts past the line.

    Parameters
    ----------
    axis : Axes
        Panel of the dot chart with final horizontal limits.
    values : numpy.ndarray
        Horizontal position of the dot of each row; a value that is not finite has no dot
        and no text.
    positions : numpy.ndarray
        Vertical position of each row.
    texts : sequence of str
        Text of each row.
    guides : sequence of float, default=()
        Horizontal positions of vertical guide lines, such as the measure of the reference run.
    """
    to_fraction = axis.transScale + axis.transLimits
    figure = cast(Figure, axis.get_figure(root=True))
    narrow = _one_column()
    # Gap between the dot center and the text, in points: clear of the dot's marker.
    offset = _mark(7.0)
    points = figure.dpi / 72.0
    if narrow or len(guides):
        # The axes width after the layout, so the measured places hold in the saved figure.
        figure.draw_without_rendering()
    for value, row, text in zip(values, positions, texts, strict=True):
        if not np.isfinite(value):
            continue
        fraction = float(to_fraction.transform((float(value), 0.0))[0])
        right = fraction < 0.75
        label = axis.annotate(
            text,
            xy=(float(value), float(row)),
            xytext=(offset if right else -offset, 0.0),
            textcoords="offset points",
            ha="left" if right else "right",
            va="center",
            fontsize=text_size("text"),
            # A white halo keeps guide lines from crossing the digits; unlike a box, it
            # leaves the grid lines beside the text.
            path_effects=[patheffects.withStroke(linewidth=_line(2.0), foreground="white")],
            zorder=4,
        )
        if narrow:
            frame = axis.get_window_extent()
            # The text width plus the offset, in display units.
            needed = Text.get_window_extent(label).width + offset * figure.dpi / 72.0
            dot = frame.x0 + fraction * frame.width
            fits_right, fits_left = dot + needed <= frame.x1, dot - needed >= frame.x0
            right = fits_right or (not fits_left and frame.x1 - dot >= dot - frame.x0)
            label.xyann = (offset if right else -offset, 0.0)
            label.set_horizontalalignment("left" if right else "right")
        extent = Text.get_window_extent(label)
        for guide in guides:
            line = float(axis.transData.transform((guide, 0.0))[0])
            if extent.x0 - points <= line <= extent.x1 + points:
                # The text starts 3 points past the line, on the side of the text.
                dot = float(axis.transData.transform((float(value), 0.0))[0])
                shift = (line - dot) / points + (
                    3.0 if label.get_horizontalalignment() == "left" else -3.0
                )
                label.xyann = (shift, 0.0)
                extent = Text.get_window_extent(label)


def plot_batch_box_metrics(
    cases: Sequence[BatchCase],
    results: Sequence[BoxMetricsInput],
    *,
    save_folder: str | Path | None = None,
    close_after_saving: bool = True,
    save_options: PlotOptions | None = None,
    plot_families: Collection[BatchPlotFamily | str] | BatchPlotFamily | str = (
        BatchPlotFamily.INDIVIDUAL,
        BatchPlotFamily.COMPARISON,
        BatchPlotFamily.SENSITIVITY,
    ),
    case_ids: Sequence[str] | None = None,
    executed_options: Sequence[BoxSsoOptions] | None = None,
    individual_options: PlotOptions | None = None,
    collated_options: PlotOptions | None = None,
    scatter_options: PlotOptions | None = None,
    sensitivity_all_options: PlotOptions | None = None,
    sensitivity_individual_options: PlotOptions | None = None,
    column: FigureColumn = "full",
) -> tuple[Figure, ...]:
    """Plot the runs of a box batch side by side, and the effect of each numeric option.

    The module docstring defines the terms and the visual language of the views. The views
    draw only the selected runs that retained a history (see
    :class:`~designoptpy.sso.batch.BatchSeriesStatus`). The caption of the comparison views
    names the others: "omitted (no retained history): <ID>, ...". Reference roles and
    sensitivity groups form over the drawn runs only, so a reference without history removes
    its group. If the call fails, it closes the figures that it created.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases, at least one, with IDs that are unique without regard to letter case.
        The figures keep this order.
    results : Sequence[BoxRunMetrics | BoxOptimizationResult]
        One run per case, in case order: metrics, or an optimization result that
        :func:`~designoptpy.sso.box.postprocess_box` converts.
    save_folder : str | Path | None, default=None
        Trusted output root. Case IDs and option names become portable path components
        below it. None saves nothing.
    close_after_saving : bool, default=True
        Close each single-run view after it is saved. Without ``save_folder``, nothing is
        closed. The comparison and sensitivity views need no closing.
    save_options : Mapping[str, Any] | None, default=None
        Keyword options of the figure save operation. A ``"formats"`` entry (one suffix, or
        an iterable of suffixes) saves one file per format; it defaults to ``("png",)``.
        Raster images have 200 dots per inch unless a ``"dpi"`` entry is given. Each figure
        also gets the editable figure file ``<name>.pickle.gz``
        (:func:`designoptpy.core.plotting.load_figure` opens it); a ``"pickle_file"`` entry
        set to False leaves it out. The other entries go to :meth:`Figure.savefig`.
    plot_families : BatchPlotFamily | str or collection of them, default=all three
        Figure families to draw, as :class:`~designoptpy.sso.batch.BatchPlotFamily` members
        or their texts (choice-name rule of :mod:`designoptpy.core.choices`). A repeated
        family draws once, and an empty collection draws nothing. The ``individual`` family
        adds about ten pyplot figures per run, so ``("comparison", "sensitivity")`` suits a
        large batch.
    case_ids : Sequence[str] | None, default=None
        Exact IDs of the cases to draw, in any order; the figures keep the case order. None
        draws every case. The other checks run on the full batch first, so a selection does
        not repair a misaligned batch.
    executed_options : Sequence[BoxSsoOptions] | None, default=None
        Options that each case ran with, aligned with the full ``cases`` (before
        ``case_ids``), such as ``BatchSsoRun.executed_options``. The sensitivity views then
        read the executed value of each option name that is a field of the record. None
        uses ``result.options`` when every entry of ``results`` is an optimization result
        (in a batch run, the executed options), and the declared case options otherwise.
    individual_options : Mapping[str, Any] | None, default=None
        Line options of the single-run views (``line_options`` of
        :func:`~designoptpy.sso.plotting.plot_box_metrics`).
    collated_options : Mapping[str, Any] | None, default=None
        Matplotlib line options that override the run histories of
        ``PerformanceComparison-Evaluations``.
    scatter_options : Mapping[str, Any] | None, default=None
        Matplotlib line options that override the run markers of the cost and final-value
        views.
    sensitivity_all_options : Mapping[str, Any] | None, default=None
        Matplotlib line options that override the ``All`` runs of the sensitivity views.
    sensitivity_individual_options : Mapping[str, Any] | None, default=None
        Matplotlib line options that override the ``Individual`` runs of the sensitivity
        views.
    column : {"full", "single"}, default="full"
        Print width of every figure, the single-run views included: ``"full"`` (6.4 inches
        wide) or ``"single"`` (one column of a two-column paper, 3.4 inches wide, drawn at
        its print size); see :data:`designoptpy.core.plotting.style.COLUMN_LAYOUTS`. At one
        column, no text is smaller than 8 points, legends take more rows, captions wrap at
        fewer characters, and the case key of the cost view has two tables side by side
        instead of three.

    Returns
    -------
    tuple[Figure, ...]
        Figures in creation order, family by family. Empty when ``plot_families`` is empty
        or no selected run retained a history. The caption of a comparison or sensitivity
        view ends with an omission note when the view leaves out a run or a record
        (:func:`~designoptpy.core.plotting.figures.omission_note`).

        - ``individual``: the single-run views of
          :func:`~designoptpy.sso.plotting.plot_box_metrics` for each case, saved in the
          folder ``<case ID>``.
        - ``comparison``, ``PerformanceComparison-Evaluations``: the measure and the sample
          purity of every run over its total evaluations. With more than six runs, the
          reference runs stay dark grey, the non-dominated runs (at most eight, one per item
          color) keep an item color, and the other runs become grey context lines.
        - ``comparison``, ``PerformanceComparison-Cost``: the last measure against the total
          evaluations, one point per run labeled with its case ID, with the front of the
          non-dominated runs and, when it differs, the front of the runs with sample purity
          1. In a large batch, a capital letter labels each cluster of overlapping points,
          and a number (case position plus one) each run without room for its name; a key
          below the plot lists both. The view is left out when all runs share one total
          evaluation count.
        - ``comparison``, ``PerformanceComparisonFinal``: one row per run with its last
          measure, last sample purity, and total evaluations, each value written beside its
          dot. The figure grows with the run count. At the full width, the run names shrink,
          to at least 8 points, only when the rows do not fit a figure twice as high as wide.
        - ``sensitivity``, ``OptionSensitivity/<option>/<reference ID>/Sensitivity``: one
          figure per selection of :func:`~designoptpy.sso.batch.sensitivity_selections`,
          with the last measure, the total evaluations, and the last sample purity against
          the option value. The axis label names the value source, ``(executed)`` or
          ``(declared)``. For ``growth_rate``, a hatched band or a "ran at" text marks the
          runs whose requested rate the optimizer clipped to its rate bounds. No line joins
          these runs, and the axis label adds "before clipping".

    Raises
    ------
    ValueError
        If ``cases`` is empty, ``cases`` and ``results`` differ in length, two case IDs are
        equal without regard to letter case, ``column`` names no print width, a family is
        unknown, ``executed_options`` does not have one record per case, ``case_ids`` is
        empty or names an unknown ID, the three metric histories of a selected run differ in
        length, an export directory resolves outside ``save_folder``, or ``save_options``
        names no save format or an unsupported one.
    TypeError
        If an entry of ``cases`` is not a ``BatchCase``, an entry of ``plot_families`` is
        not a string, a record of ``executed_options`` is not an SSO options record, or
        ``case_ids`` is a string or holds a value that is not a string.

    See Also
    --------
    designoptpy.sso.batch.batch_box_metric_series : Prepare the plotted data without figures.
    designoptpy.sso.batch.sensitivity_selections : Select the runs of the sensitivity views.
    """

    _require_lengths(cases, results)
    # An unknown print width fails before any figure is drawn.
    column_layout(column)
    families = _plot_families(plot_families)
    # The executed options align with the full batch, so their count is checked first.
    executed = _executed_records(results, executed_options)
    selected = _selected_positions(cases, case_ids)
    chosen = [cases[index] for index in selected]
    metrics = [_box_metrics(results[index]) for index in selected]
    # The figure-free series decide which runs are drawn; the views draw the same values.
    data = batch_box_metric_series(chosen, metrics)
    drawn = _drawn_positions(data)
    drawn_cases = [chosen[position] for position in drawn]
    drawn_metrics = [metrics[position] for position in drawn]
    drawn_executed = None if executed is None else [executed[selected[p]] for p in drawn]
    folder = None if save_folder is None else Path(save_folder)
    _preflight_export_paths(chosen, folder)
    save_style = {} if save_options is None else save_options
    figures: list[Figure] = []
    try:
        from .plotting import plot_box_metrics

        if BatchPlotFamily.INDIVIDUAL in families:
            for case, item in zip(drawn_cases, drawn_metrics, strict=True):
                figures.extend(
                    plot_box_metrics(
                        item,
                        line_options=individual_options,
                        save_folder=None if folder is None else folder / _export_component(case.id),
                        close_after_saving=close_after_saving,
                        save_options=save_style,
                        column=column,
                    )
                )
        with _print_width(column):
            if BatchPlotFamily.COMPARISON in families and drawn_cases:
                figures.extend(
                    _comparison_figures(
                        drawn_cases,
                        drawn_metrics,
                        measure=lambda item: item.measure_before_trim,
                        measure_label="measure $V$",
                        final_label="last measure $V$",
                        notes=(_MEASURE_NOTE, *_omitted_note(data)),
                        collated_options=_plot_options(collated_options, {}),
                        scatter_options=_plot_options(scatter_options, {}),
                        save_folder=folder,
                        save_options=save_style,
                    )
                )
            if BatchPlotFamily.SENSITIVITY in families and drawn_cases:
                figures.extend(
                    _sensitivity_figures(
                        drawn_cases,
                        drawn_metrics,
                        measure=lambda item: _last(item.measure_before_trim, "measure"),
                        measure_label="last measure $V$",
                        executed_options=drawn_executed,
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
    plot_families: Collection[BatchPlotFamily | str] | BatchPlotFamily | str = (
        BatchPlotFamily.INDIVIDUAL,
        BatchPlotFamily.COMPARISON,
        BatchPlotFamily.SENSITIVITY,
    ),
    case_ids: Sequence[str] | None = None,
    executed_options: Sequence[ComponentSsoOptions] | None = None,
    individual_options: PlotOptions | None = None,
    collated_options: PlotOptions | None = None,
    scatter_options: PlotOptions | None = None,
    sensitivity_all_options: PlotOptions | None = None,
    sensitivity_individual_options: PlotOptions | None = None,
    box_measure_comparison: float | None = None,
    box_result: BoxMetricsInput | None = None,
    box_measure_stage: str = "last_sampled_before_trim",
    column: FigureColumn = "full",
) -> tuple[Figure, ...]:
    """Plot the runs of a component batch side by side, optionally relative to a box run.

    The figures are those of :func:`plot_batch_box_metrics`, with the single-run views of
    :func:`~designoptpy.sso.plotting.plot_component_metrics`. With a box measure
    (``box_result`` or ``box_measure_comparison``), every measure is divided by it into a
    ratio without units, so 1 means "as large as the box"; the cost and sensitivity views
    then draw a dashed guide line at 1. A ``box_result`` with a retained history also
    appears in the comparison views as the box run. A ``box_result`` without one is left
    out like a run, and the caption line "omitted (no retained history): box run" names it.

    Parameters
    ----------
    cases, save_folder, close_after_saving, save_options, plot_families
        As in :func:`plot_batch_box_metrics`.
    results : Sequence[ComponentRunMetrics | ComponentOptimizationResult]
        One run per case, in case order: metrics, or an optimization result that
        :func:`~designoptpy.sso.postprocess_components` converts.
    case_ids : Sequence[str] | None, default=None
        As in :func:`plot_batch_box_metrics`. The box run is not a case: it is drawn
        whenever it is given and retained a history.
    executed_options : Sequence[ComponentSsoOptions] | None, default=None
        As in :func:`plot_batch_box_metrics`.
    individual_options : Mapping[str, Any] | None, default=None
        Line options of the single-run views (``line_options`` of
        :func:`~designoptpy.sso.plotting.plot_component_metrics`).
    collated_options, scatter_options : Mapping[str, Any] | None, default=None
        As in :func:`plot_batch_box_metrics`.
    sensitivity_all_options, sensitivity_individual_options : Mapping[str, Any] | None, default=None
        As in :func:`plot_batch_box_metrics`.
    box_measure_comparison : float | None, default=None
        Explicit box measure, finite and positive, in the units of the configured measure
        function. It takes precedence over the measure of ``box_result``. None uses the
        measure that ``box_measure_stage`` selects, or keeps the measures raw without
        ``box_result``.
    box_result : BoxRunMetrics | BoxOptimizationResult | None, default=None
        Box run of the same problem, drawn as the box run of the comparison views.
    box_measure_stage : str, default="last_sampled_before_trim"
        Box measure that divides the measures. ``"last_sampled_before_trim"`` selects the
        last measure before trimming of the box run, the sampled geometry.
        ``"final_returned"`` selects its ``final_measure``, the measure of the returned box.
        The sample purity always belongs to the sampled geometry, so it is never divided.
    column : {"full", "single"}, default="full"
        As in :func:`plot_batch_box_metrics`.

    Returns
    -------
    tuple[Figure, ...]
        As in :func:`plot_batch_box_metrics`.

    Raises
    ------
    ValueError
        In the cases of :func:`plot_batch_box_metrics`, and if ``box_measure_stage`` is
        unknown, the selected box measure is unavailable, the default stage meets a
        ``box_result`` without retained measure history and no ``box_measure_comparison``,
        or the box measure is not finite and positive.
    TypeError
        In the cases of :func:`plot_batch_box_metrics`.

    See Also
    --------
    designoptpy.sso.batch.batch_component_metric_series : Prepare the plotted data without
        figures.
    designoptpy.sso.batch.sensitivity_selections : Select the runs of the sensitivity views.
    """

    _require_lengths(cases, results)
    # An unknown print width fails before any figure is drawn.
    column_layout(column)
    families = _plot_families(plot_families)
    # The executed options align with the full batch, so their count is checked first.
    executed = _executed_records(results, executed_options)
    selected = _selected_positions(cases, case_ids)
    chosen = [cases[index] for index in selected]
    metrics = [_component_metrics(results[index]) for index in selected]
    box_metrics = None if box_result is None else _box_metrics(box_result)
    # The figure-free series check the box measure and decide which runs are drawn; the
    # views draw the same values.
    data = batch_component_metric_series(
        chosen,
        metrics,
        box_result=box_metrics,
        box_measure_stage=box_measure_stage,
        box_measure_comparison=box_measure_comparison,
    )
    drawn = _drawn_positions(data)
    drawn_cases = [chosen[position] for position in drawn]
    drawn_metrics = [metrics[position] for position in drawn]
    drawn_executed = None if executed is None else [executed[selected[p]] for p in drawn]
    box_drawn = (
        box_metrics
        if data.box_series is not None
        and data.box_series.status is not BatchSeriesStatus.UNAVAILABLE
        else None
    )
    normalization = 1.0 if data.normalization is None else data.normalization
    if box_measure_comparison is not None:
        source = "given box measure"
    elif box_metrics is None:
        source = ""
    elif box_measure_stage == "last_sampled_before_trim":
        source = "last sampled box measure before trimming"
    else:
        source = "returned box measure"
    if source:
        history_label = "relative measure\n" + r"$V / V_\mathrm{box}$"
        final_label = "last relative measure\n" + r"$V / V_\mathrm{box}$"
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
    _preflight_export_paths(chosen, folder)
    save_style = {} if save_options is None else save_options
    figures: list[Figure] = []
    try:
        from .plotting import plot_component_metrics

        if BatchPlotFamily.INDIVIDUAL in families:
            for case, item in zip(drawn_cases, drawn_metrics, strict=True):
                figures.extend(
                    plot_component_metrics(
                        item,
                        line_options=individual_options,
                        save_folder=None if folder is None else folder / _export_component(case.id),
                        close_after_saving=close_after_saving,
                        save_options=save_style,
                        column=column,
                    )
                )
        with _print_width(column):
            if BatchPlotFamily.COMPARISON in families and drawn_cases:
                figures.extend(
                    _comparison_figures(
                        drawn_cases,
                        drawn_metrics,
                        measure=lambda item: item.measure_before_trim / normalization,
                        measure_label=history_label,
                        final_label=final_label,
                        notes=(*notes, *_omitted_note(data)),
                        box_run=box_drawn,
                        measure_reference=measure_reference,
                        collated_options=_plot_options(collated_options, {}),
                        scatter_options=_plot_options(scatter_options, {}),
                        save_folder=folder,
                        save_options=save_style,
                    )
                )
            if BatchPlotFamily.SENSITIVITY in families and drawn_cases:
                figures.extend(
                    _sensitivity_figures(
                        drawn_cases,
                        drawn_metrics,
                        measure=lambda item: (
                            _last(item.measure_before_trim, "measure") / normalization
                        ),
                        measure_label=final_label,
                        executed_options=drawn_executed,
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
    """Return the line settings of each series of one run family.

    A shared marker or line-style string is repeated for every series. A per-series sequence
    must already have one entry per series.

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
        One color per series, or ``None`` for the eight item colors in run order, then
        repeated. Both families start at the first item color, so the n-th box run and the
        n-th component run share a color and differ in line style and marker.
    markers, line_styles : Sequence[str] | str | None
        Shared or per-series markers and line styles. ``None`` selects one line pattern and
        one marker per run position of the family (``_FAMILY_LINE_STYLES`` and
        ``_FAMILY_MARKERS``; :func:`plot_sso_comparison_box_component_metrics` lists them).
    common : PlotOptions
        Line properties shared by every series.

    Returns
    -------
    tuple[dict[str, Any], ...]
        One line-property mapping per series. A dotted pattern gets 1.35 times the line
        width, and a light color gets a darker marker edge unless ``common`` sets
        ``markeredgecolor``.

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
                _FAMILY_LINE_STYLES[family][index % len(_FAMILY_LINE_STYLES[family])]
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
            "markersize": _mark(_MARKER_SIZES.get(marker, 5.0) * 0.8),
            "linestyle": line_style,
            **common,
        }
        if line_style in (":", (0.0, (1.0, 3.0))) and "linewidth" in style:
            # Dotted patterns carry less ink: a wider dot keeps them visible.
            style["linewidth"] = 1.35 * float(style["linewidth"])
        if isinstance(color, str) and is_light_color(color) and "markeredgecolor" not in common:
            style["markeredgecolor"] = darker_color(color, 0.6)
        if isinstance(color, str) and is_light_color(color) and "color" not in common:
            style["color"] = _line_shade(color)
            style["markerfacecolor"] = color
        output.append(style)
    return tuple(output)


def _measure_exponent(values: np.ndarray) -> int:
    """Return the decimal order of the largest finite magnitude, or zero without one."""
    largest = float(np.max(np.abs(values[np.isfinite(values)]), initial=0.0))
    # The shortest representation names 1e-320 as 10^-320.
    return Decimal(repr(largest)).adjusted() if largest else 0


def _measure_in_units(values: np.ndarray, exponent: int) -> np.ndarray:
    """Express measures in units of 10**exponent without rounding in the caller's context."""
    if not exponent:
        return values

    def shifted(value: float) -> float:
        if not np.isfinite(value):
            return value
        sign, digits, power = Decimal(value).as_tuple()
        return float(Decimal((sign, digits, int(power) - exponent)))

    return np.asarray([shifted(float(value)) for value in values])


def _comparison_final_figure(
    rows: Sequence[tuple[str, BoxRunMetrics, Mapping[str, Any]]],
    normalized: Callable[[BoxRunMetrics], np.ndarray],
    first_component: int,
    normalized_label: str,
    notes: Sequence[str],
) -> Figure:
    """Create a dot chart of box and component runs: one row per run, three end values.

    Parameters
    ----------
    rows : sequence of (str, BoxRunMetrics, Mapping)
        Row label, metrics, and line settings of each run, box runs first.
    normalized : Callable[[BoxRunMetrics], numpy.ndarray]
        Normalized measure series of one run; NaN entries are unavailable.
    first_component : int
        Row position of the first component run; a thin line separates the two methods.
    normalized_label : str
        Axis label of the last normalized measure.
    notes : Sequence[str]
        Caption lines.

    Returns
    -------
    Figure
        Unmanaged figure with three panels that share the rows: the last normalized
        measure, the last sample purity, and the total evaluations.

    Notes
    -----
    The history views end in one crowded point per run near purity 1. This view lists the
    end values by name instead. Each row keeps the color and marker of its run in the other
    views. An open marker means a last sample purity below 1. Every value is written beside
    its dot. A run without a last normalized measure shows "unavailable" in that panel,
    and so does a total evaluation count that is NaN or infinite. Only the finite totals set
    the range of the evaluation axis.
    """
    count = len(rows)
    positions = np.arange(count, dtype=float)[::-1]
    figure, axes = _new_figure(
        1,
        3,
        size=_figure_size(6.4, max(3.0, 1.7 + 0.32 * count), max(2.0, 1.1 + 0.22 * count)),
        # At one column, the measure and evaluation panels, which write their values
        # beside the dots, take the width that the purity panel does not need.
        width_ratios=(1.25, 0.75, 1.25) if _one_column() else None,
        sharex=False,
        sharey=True,
    )
    # The values of the last iteration; a value that is missing there, or a run without
    # iterations, is "unavailable" (no earlier value stands in for it).
    last_measure = np.asarray(
        [
            float(values[-1]) if values.size else np.nan
            for values in (np.asarray(normalized(item), dtype=float) for _, item, _ in rows)
        ]
    )
    purity = np.asarray(
        [float(item.purity[-1]) if item.purity.size else np.nan for _, item, _ in rows]
    )
    evaluations = np.asarray(
        [
            float(item.cumulative_evaluations[-1]) if item.cumulative_evaluations.size else np.nan
            for _, item, _ in rows
        ],
        dtype=float,
    )
    # A measure axis below 10^-2 or above 10^3 is drawn in units of 10^exponent, and its name
    # carries that power of ten on its own line. Matplotlib would write it as an offset text
    # at the axis end, on top of the two-line axis name, and it cannot scale a range of
    # subnormal values: it widens a linear one below about 1e-287 to +-0.001.
    exponent = _measure_exponent(last_measure)
    drawn_measure = last_measure
    if exponent < -2 or exponent > 3:
        drawn_measure = _measure_in_units(last_measure, exponent)
        # A range over about 600 decades would shift a nonzero mark to zero; it is not shifted.
        if np.any((drawn_measure == 0.0) & (last_measure != 0.0)):
            drawn_measure = last_measure
    if drawn_measure is last_measure:
        exponent = 0
    for axis, values in zip(axes, (drawn_measure, purity, evaluations), strict=True):
        for row, (_, _, style) in enumerate(rows):
            if not np.isfinite(values[row]):
                axis.annotate(
                    "unavailable",
                    xy=(0.5, float(positions[row])),
                    xycoords=("axes fraction", "data"),
                    ha="center",
                    va="center",
                    fontsize=text_size("text"),
                    color=NEUTRAL_COLOR,
                )
                continue
            color = style.get("color", NEUTRAL_COLOR)
            edge = style.get("markeredgecolor", color)
            axis.plot(
                [values[row]],
                [positions[row]],
                linestyle="none",
                marker=style.get("marker", "o"),
                markersize=float(style.get("markersize", 5.0)) * 1.35,
                color=color,
                markeredgecolor=edge,
                markeredgewidth=_line(1.2),
                markerfacecolor="white" if purity[row] < 1.0 else color,
                zorder=3.0,
            )
        if 0 < first_component < count:
            axis.axhline(
                0.5 * (positions[first_component - 1] + positions[first_component]),
                color="#bbbbbb",
                linewidth=_line(0.7),
                zorder=0.5,
            )
        axis.grid(visible=True, axis="y", alpha=0.15)
        axis.grid(visible=True, axis="x")
        if axis is not axes[0]:
            # Only the first panel names the rows, with short row ticks (as DesignOptRs).
            axis.tick_params(axis="y", length=0)
    axes[0].set_yticks(positions, [label for label, _, _ in rows])
    axes[0].set_ylim(-0.7, count - 0.3)
    # Two short lines: one line "last normalized measure" is wider than the panel and runs
    # into the label of the purity panel.
    axes[0].set_xlabel(_panel_label("last normalized\nmeasure " + normalized_label))
    finite_measure = drawn_measure[np.isfinite(drawn_measure)]
    if finite_measure.size:
        _log_if_wide(axes[0], [finite_measure], "x")
        axes[0].margins(x=0.12)
        _minimum_span(axes[0], list(finite_measure), "x")
        if exponent:
            axes[0].set_xlabel(
                _panel_label(
                    f"last normalized\nmeasure {normalized_label}\n"
                    rf"($\times 10^{{{exponent}}}$)"
                )
            )
        if axes[0].get_xscale() == "linear":
            if _one_column():
                _two_ticks(axes[0])
            else:
                axes[0].xaxis.set_major_locator(tick_locator(4))
                low, high = sorted(axes[0].get_xlim())
                shown = [tick for tick in axes[0].get_xticks() if low <= tick <= high]
                texts = axes[0].xaxis.get_major_formatter().format_ticks(shown)
                # Four tick labels of five or more digits, such as 0.0015, touch in this
                # panel, which shares its width with the run names.
                if max((len(re.sub(r"[^0-9.]", "", text)) for text in texts), default=0) > 4:
                    _two_ticks(axes[0])
    else:
        axes[0].set_xticks([])
    axes[1].set_xlabel(_panel_label("last sample purity"))
    _fraction_axis(axes[1], "x")
    # Only finite totals set the axis; an unavailable total (NaN or infinite) reads
    # "unavailable", and without a finite total the axis keeps the range 0 to 1.
    largest = max([0.0, *(float(total) for total in evaluations if np.isfinite(total))])
    axes[2].set_xlim(0.0, 1.12 * largest if largest > 0.0 else 1.0)
    _thousands_axis(axes[2], largest, _panel_label("total evaluations"))
    # Exact end values for lookup, as in the batch final-value view.
    _write_row_values(axes[0], drawn_measure, positions, _fixed_decimals(last_measure))
    _write_row_values(axes[1], purity, positions, [f"{float(value):.3f}" for value in purity])
    _write_row_values(
        axes[2],
        evaluations,
        positions,
        _count_texts(evaluations),
    )
    _legend_above(figure, (_open_key(),) if bool(np.any(purity < 1.0)) else (), notes)
    return figure


def _without_marker(handle: Line2D) -> Line2D:
    """Return a copy of a legend key without its marker, for a view that draws lines only.

    The copy keeps every line property of ``handle``, also a custom dash pattern.
    """
    key = Line2D([], [])
    key.update_from(handle)
    key.set_marker("none")
    key.set_label(str(handle.get_label()))
    return key


def _consolidation_start(metrics: BoxRunMetrics) -> int | None:
    """Return the one-based first consolidation iteration of a run, or None without one."""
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
    column: FigureColumn = "full",
) -> tuple[Figure, ...]:
    """Compare box runs with component runs in views over the iterations.

    The module docstring defines the visual language. By default, the line pattern shows the
    method: box runs have dashed patterns, and component runs solid, dotted, and the other
    patterns of ``component_line_styles``. The color and the marker show the run position within its
    method, so the same variants in the same order for both methods give each variant one
    color. If no run has a retained iteration, the function validates the inputs and draws
    no figure, because empty axes would read as a result.

    Parameters
    ----------
    box_results : Sequence[BoxRunMetrics | BoxOptimizationResult]
        Box runs in plotted order: metrics, or optimization results that
        :func:`~designoptpy.sso.box.postprocess_box` converts.
    component_results : Sequence[ComponentRunMetrics | ComponentOptimizationResult]
        Component runs in plotted order: metrics, or optimization results that
        :func:`~designoptpy.sso.postprocess_components` converts. The two sequences together
        hold at least one run.
    save_folder : str | Path | None, default=None
        Trusted output root; each view is saved under its name below it. None saves nothing.
    save_options : Mapping[str, Any] | None, default=None
        As in :func:`plot_batch_box_metrics`.
    box_labels : Sequence[str] | None, default=None
        Legend labels of the box runs; None gives ``"box 1"``, ``"box 2"``, and so on.
    component_labels : Sequence[str] | None, default=None
        Legend labels of the component runs; None gives ``"component 1"`` and so on. When
        either label sequence is given and both methods have runs, each legend group opens
        with a header (``"box runs:"``, ``"component runs:"``), and the run names in captions
        and ``ComparisonFinal`` rows add the method, because variant names often repeat
        across the methods.
    box_colors, component_colors : Sequence[object] | None, default=None
        One Matplotlib color per run of the method; None gives the eight item colors in run
        order, then repeats them.
    box_markers : Sequence[str] | str | None, default=None
        One marker for all box runs or one per run; None gives square, diamond, plus, cross,
        pentagon, and thin diamond in run order, then repeats.
    component_markers : Sequence[str] | str | None, default=None
        One marker for all component runs or one per run; None gives circle, triangle up,
        triangle down, hexagon, triangle left, and triangle right in run order, then repeats.
    box_line_styles : Sequence[str] | str | None, default=None
        One line style for all box runs or one per run; None gives dashed, long dashed,
        dash-dot, and long dash-dot lines in run order, then repeats.
    component_line_styles : Sequence[str] | str | None, default=None
        One line style for all component runs or one per run; None gives solid, dotted,
        dash-dot-dot, sparse dotted, dash-dot-dot-dot, and short dash-dot lines in run order,
        then repeats.
    general_options : Mapping[str, Any] | None, default=None
        Matplotlib line options of all series.
    box_options, component_options : Mapping[str, Any] | None, default=None
        Matplotlib line options of the box or component series; they override
        ``general_options``.
    column : {"full", "single"}, default="full"
        Print width of every view, as in :func:`plot_batch_box_metrics`.
        ``PurityNormalizedMeasure`` has three small panels per row at the full width and two
        at one column. Caller line options keep their sizes.

    Returns
    -------
    tuple[Figure, ...]
        Unmanaged figures of the following views, in this order; empty when no run has a
        retained iteration. A value that a run did not record draws nothing. The caption ends
        with an omission note when a view leaves out a record
        (:func:`~designoptpy.core.plotting.figures.omission_note`).

        - ``Measure``: the measure before trimming over the iterations.
        - ``NormalizedMeasure``: the measure after trimming divided by the design-space
          measure, :math:`V_\\mathrm{after} / V_\\mathrm{ds}`.
        - ``GrowthRate``: the growth rate over the iterations. Consolidation iterations
          record no rate.
        - ``NumberSamples``: the samples evaluated in each iteration. Left out when every
          run keeps one sample count in all its iterations, because the view would hold
          flat lines only; the ``TotalTime`` caption then names the count of each run.
        - ``TotalTime``: the cumulative wall-clock time, in a unit that suits the longest
          run.
        - ``MeasureRatioPurity``: the ratio of consecutive measures before trimming, with
          the sample purity in a panel below. When a ratio exceeds 2, the axis breaks in the
          lowest clear gap between the ratios from 1.5 on.
        - ``PurityNormalizedMeasure``: the consolidation path of each run in the plane of
          sample purity and normalized measure, from the last exploration iteration (a short
          bar) to the last iteration (the run marker). A run without both phases shows its
          last state only. Overview panels show all paths on the full purity range; small
          panels below show one run each from purity 0.9 to 1, on shared scales, with the
          other runs in light grey.
        - ``EvaluationsPurityNormalizedMeasure``: the normalized measure and the sample
          purity over the total evaluations. Left out when all runs use one sample count in
          every iteration: the evaluations are then proportional to the iterations, and the
          view would repeat ``NormalizedMeasure``. Runs with different constant counts keep
          it.
        - ``ComparisonFinal``: one row per run, box runs first, with its last normalized
          measure, last sample purity, and total evaluations, in the color and marker of the
          run. A run without iterations keeps a row of unavailable values.

    Raises
    ------
    ValueError
        If no run is supplied, a per-run sequence does not have one entry per run of its
        method, ``column`` names no print width, or ``save_options`` names no save format or
        an unsupported one.

    Notes
    -----
    Over more than 40 iterations, only the last point of a run keeps its marker, so that
    the markers do not hide the lines. The views over the iterations share one iteration
    range. They shade the consolidation phase when all runs start it in the same iteration.
    With more than four runs of both methods together, the history views other than
    ``NumberSamples`` and ``TotalTime`` draw the box runs and the component runs in two
    blocks of panels, one above the other, on one shared vertical scale: many crossing
    histories in one panel cannot be told apart.
    """

    # Every explicit size below, also of the run styles, follows the print width; an
    # unknown width fails here, before any figure is drawn.
    with _print_width(column):
        boxes = tuple(_box_metrics(item) for item in box_results)
        components = tuple(_component_metrics(item) for item in component_results)
        if not boxes and not components:
            raise ValueError("at least one box or component result is required")
        longest_run = max(item.purity.size for item in (*boxes, *components))
        dense = longest_run > _DENSE_POINTS
        general = {
            "linewidth": _line(1.5 if dense else 1.6),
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
        if longest_run == 0:
            # No run has a retained iteration, so no view has evidence to draw.
            return ()
        series = (
            *((item, style) for item, style in zip(boxes, box_style, strict=True)),
            *((item, style) for item, style in zip(components, component_style, strict=True)),
        )
        handles: list[Artist] = [
            Line2D([], [], **{**style, "markevery": None}) for _, style in series
        ]
        # Caller labels, such as variant names, may repeat across the methods: each legend
        # group then opens with a header entry that names its method.
        headed = (box_labels is not None or component_labels is not None) and boxes and components
        # Names at the ends of histories that share one panel with the other method: the
        # method follows the label unless the label names it already.
        end_names = [
            str(style["label"])
            + (
                ""
                if str(style["label"]).startswith(method)
                else f" ({'box' if method == 'box' else 'comp.'})"
            )
            for method, styles in (("box", box_style), ("component", component_style))
            for style in styles
        ]
        # Names in captions and rows: with headers, the method follows the label. At one
        # column, "comp." (as in the end labels) leaves the value panels of the final-value
        # view room for their written values.
        short = "comp." if _one_column() else "component"
        run_names = [
            str(style["label"]) + (f" ({method})" if headed else "")
            for method, styles in (("box", box_style), (short, component_style))
            for style in styles
        ]
        legend_groups: tuple[list[Artist], ...] = tuple(
            [
                *((Line2D([], [], linestyle="none", label=f"{name} runs:"),) if headed else ()),
                *group,
            ]
            for name, group in (
                ("box", handles[: len(boxes)]),
                ("component", handles[len(boxes) :]),
            )
        )
        folder = None if save_folder is None else Path(save_folder)
        save_style = {} if save_options is None else save_options
        figures: list[Figure] = []
        x_pad = max(0.5, 0.012 * longest_run)
        starts = {_consolidation_start(item) for item, _ in series}
        shared_start = next(iter(starts)) if len(starts) == 1 else None

        def raw_normalized_series(item: BoxRunMetrics) -> np.ndarray:
            """Return one normalized measure per iteration; all NaN (drawn as nothing) if absent."""
            if item.normalized_measure is None:
                return np.full(item.purity.size, np.nan)
            return np.asarray(item.normalized_measure, dtype=float)

        # A logarithmic margin below the smallest positive float rounds to zero. Give
        # all history panels the same units, including the path and its detail panels.
        history_exponent = _measure_exponent(
            np.concatenate([raw_normalized_series(item) for item, _ in series])
        )
        if history_exponent >= -287:
            history_exponent = 0

        def normalized_series(item: BoxRunMetrics) -> np.ndarray:
            """Return the normalized measures in the units of the history axes."""
            return _measure_in_units(raw_normalized_series(item), history_exponent)

        def defined(name: str, item: BoxRunMetrics, values: np.ndarray) -> np.ndarray:
            """Return the values of a run that the view ``name`` defines.

            A run without a normalization has no normalized measure, and a consolidation
            iteration records no growth rate. These values do not exist, so they are no
            omissions.
            """
            if name == "NormalizedMeasure" and item.normalized_measure is None:
                return values[:0]
            start = _consolidation_start(item)
            if name == "GrowthRate" and start is not None:
                return values[: start - 1]
            return values

        def iterations(item: BoxRunMetrics) -> np.ndarray:
            """Return the iteration numbers ``1, 2, ..., n`` of a run with n recorded iterations."""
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
            axis.xaxis.set_major_locator(tick_locator(integer=True))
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
            axis.axvline(
                shared_start - 0.5, color=_PHASE_EDGE_COLOR, linewidth=_line(0.8), zorder=0.5
            )
            return [
                Patch(
                    facecolor=to_rgba(PHASE_COLOR, 0.25),
                    edgecolor=_PHASE_EDGE_COLOR,
                    linewidth=_line(0.8),
                    label="consolidation phase",
                )
            ]

        def finish(
            figure: Figure,
            name: str,
            notes: Sequence[str] = (),
            extra: Sequence[Artist] = (),
            opened: bool = False,
            line_only: bool = False,
            omitted: Sequence[ItemCount] = (),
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
            line_only : bool, default=False
                Whether the view draws its runs without markers; the legend keys then copy the
                lines only.
            omitted : Sequence[ItemCount], default=()
                Counts of the source items of the view, for the omission note at the end of the
                caption (see :func:`_omission_lines`).

            Notes
            -----
            The legend holds only the runs: the box runs and the component runs each fill
            their own legend columns. The shading and the open end markers are explained in
            the caption, so the legend stays within about three rows.
            """
            figure.align_ylabels(figure.axes)
            groups = legend_groups
            if line_only:
                groups = tuple(
                    [
                        _without_marker(handle)
                        if isinstance(handle, Line2D) and handle.get_linestyle() != "None"
                        else handle
                        for handle in group
                    ]
                    for group in legend_groups
                )
            # One status line: the open end marker and the degree sign after a name mean the
            # same, so a caption with both explains them together.
            named = _DEGREE_NOTE in notes
            _grouped_legend(
                figure,
                groups,
                (
                    *(note for note in notes if note != _DEGREE_NOTE),
                    *(("shaded: consolidation phase",) if extra else ()),
                    *(
                        (r"open end marker or $^{\circ}$ after a name: last sample purity below 1",)
                        if opened and named
                        else ("open end marker: last sample purity below 1",)
                        if opened
                        else (_DEGREE_NOTE,)
                        if named
                        else ()
                    ),
                    *_omission_lines(omitted),
                ),
            )
            use_exact_decimal_ticks(figure)
            _retain_figure(figures, figure, folder, name, False, save_style)

        def round_ticks(axis: Axes) -> None:
            """Set up to eight round-step ticks on a linear vertical axis; log axes keep theirs."""
            if axis.get_yscale() == "linear":
                axis.yaxis.set_major_locator(tick_locator(7))

        longest = max(
            (
                float(np.nanmax(item.cumulative_time))
                for item, _ in series
                if item.cumulative_time.size
            ),
            default=0.0,
        )
        factor, unit = _time_unit(longest)
        normalized_label = r"$V_\mathrm{after} / V_\mathrm{ds}$"
        normalized_label_short = normalized_label
        if history_exponent:
            normalized_label_short += "\n" + rf"ticks $\times 10^{{{history_exponent}}}$"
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
            float(value)
            for item, _ in series
            for value in np.asarray(item.evaluations, dtype=float)
        }
        samples_note: tuple[str, ...] = (
            (f"all runs: {next(iter(sample_counts)):g} samples in every iteration",)
            if len(sample_counts) == 1
            else ()
        )
        levels: dict[float, list[str]] = {}
        # Per level and method, the run labels: "100: box v0, v1; comp. v0".
        by_method: dict[float, dict[str, list[str]]] = {}
        for position, (item, run_style) in enumerate(series):
            counts = np.unique(np.asarray(item.evaluations, dtype=float))
            if counts.size == 1:
                levels.setdefault(float(counts[0]), []).append(run_names[position])
                method = "box" if position < len(boxes) else "comp."
                label = str(run_style["label"])
                by_method.setdefault(float(counts[0]), {}).setdefault(method, []).append(
                    label.removeprefix("box ").removeprefix("component ")
                    if label.startswith(("box ", "component "))
                    else label
                )
        if len(sample_counts) > 1 and sum(len(names) for names in levels.values()) == len(series):
            # Constant histories overlap; one caption line names the runs on each level.
            samples_note = (
                "samples per iteration: "
                + "; ".join(
                    f"{value:g}: "
                    + ", ".join(
                        f"{method} {', '.join(labels)}" for method, labels in groups.items()
                    )
                    for value, groups in sorted(by_method.items())
                ),
            )
        # Every run keeps one sample count in every iteration (possibly different per run).
        constant_counts = sum(len(names) for names in levels.values()) == len(series)
        iteration_views: tuple[
            tuple[str, str, Callable[[BoxRunMetrics], np.ndarray], bool, Sequence[str]], ...
        ] = (
            (
                "Measure",
                "measure $V$",
                lambda item: item.measure_before_trim,
                False,
                (_MEASURE_NOTE,),
            ),
            # Two lines: stacked method blocks put the vertical labels one above the other.
            (
                "NormalizedMeasure",
                "normalized measure\n" + normalized_label_short,
                normalized_series,
                False,
                (normalized_note,),
            ),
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
        # With more than four runs of both methods, the history views draw the box runs above
        # the component runs, on one shared scale: eight crossing histories in one panel cannot
        # be told apart, also with distinct patterns.
        split = bool(boxes) and bool(components) and len(series) > 4
        method_groups = (
            [list(range(len(boxes))), list(range(len(boxes), len(series)))] if split else None
        )

        def title_blocks(layout: Sequence[HistoryBlock]) -> None:
            """Name the method above each block of :func:`_history_figure`; one block gets none.

            The title has the size of the axis labels and starts at the left edge of the
            leftmost axis label, so it heads the whole block, axis labels included.
            """
            if len(layout) < 2:
                return
            figure = cast(Figure, layout[0][0][0].get_figure(root=True))
            figure.draw_without_rendering()
            labels = [
                axis.yaxis.label
                for axis in figure.axes
                if axis.yaxis.label.get_visible() and axis.yaxis.label.get_text()
            ]
            left = min((label.get_window_extent().x0 for label in labels), default=None)
            engine = figure.get_layout_engine()
            close = isinstance(engine, ConstrainedLayoutEngine) and engine.get()["h_pad"] < 0.05
            if close:
                # Close panels (a broken axis, see _history_figure): a blank axis label under
                # each block but the last keeps a gap, so the next block stands apart.
                for block_axes, further, _ in layout[:-1]:
                    (further or block_axes)[-1].set_xlabel(" ")
                # A short blank line under the iteration label keeps the caption apart from
                # it; the reduced line spacing makes the blank line about half a line high.
                last_axes, last_further, _ = layout[-1]
                bottom = (last_further or last_axes)[-1]
                bottom.set_xlabel(bottom.get_xlabel() + "\n", linespacing=0.6)
            for block, ((block_axes, _, _), title) in enumerate(
                zip(layout, ("box runs", "component runs"), strict=False)
            ):
                head = block_axes[0]
                frame = head.get_window_extent()
                # Computer Modern bold, as the regular figure font has no bold weight. With
                # close panels, a blank line above the first title gives it the gap above
                # the later titles, so it reads as the head of its block, not as a legend row.
                head.set_title(
                    ("\n" if close and block == 0 else "") + title,
                    fontsize=labels[0].get_fontsize() if labels else text_size("panel_title"),
                    loc="left",
                    x=0.0 if left is None else (left - frame.x0) / frame.width,
                    fontname="cmb10",
                    linespacing=0.85,
                )

        for name, ylabel, values, from_zero, notes in iteration_views:
            if name == "NumberSamples" and constant_counts:
                # Every run keeps one sample count in every iteration: the figure would hold
                # flat lines only, so it is left out; the TotalTime caption names the counts.
                continue
            if name == "TotalTime" and constant_counts:
                # NumberSamples is left out, so the sample counts are stated here.
                notes = (*notes, *samples_note)
            # The growth rate is recorded only during exploration: a marker on its last
            # recorded value would look like the end of the run.
            line_only = name == "GrowthRate" and dense
            curves: list[Curve] = [
                (
                    np.arange(1, values(item).size + 1),
                    values(item),
                    {**style, "marker": "none"} if line_only else style,
                )
                for item, style in series
            ]
            if name == "GrowthRate" and shared_start is not None:
                # The shaded region says itself that no rate is recorded there.
                notes = ()
            # Counts, rates, and times start at zero; their first values are no peaks,
            # so their axes never break.
            figure, layout, peak_notes = _history_figure(
                curves,
                (1.6,),
                scale_values=()
                if from_zero
                else _last_values([values(item) for item, _ in series]),
                allow_break=not from_zero,
                # Sample counts and times separate the methods by level already; one panel
                # shows that difference best.
                groups=None if name in ("NumberSamples", "TotalTime") else method_groups,
            )
            figures.append(figure)
            opened = False
            phase: list[Artist] = []
            for block, (curve_axes, _, members) in enumerate(layout):
                axis = curve_axes[-1]
                for position in members:
                    x, y, style = curves[position]
                    for target in curve_axes:
                        opened |= _mark_open_end(target, x, y, series[position][0].purity, style)
                # Every block names its quantity; only the bottom block names the iteration.
                axis.set_ylabel(ylabel)
                phase = iteration_axis(axis, label=block == len(layout) - 1)
                if name == "GrowthRate" and phase and shared_start is not None:
                    # Consolidation does not grow the region, so no rate is recorded there;
                    # the empty shaded region says so itself.
                    axis.text(
                        0.5 * (shared_start - 0.5 + longest_run + x_pad),
                        0.5,
                        "growth rate\nnot recorded",
                        transform=axis.get_xaxis_transform(),
                        ha="center",
                        va="center",
                        fontsize=text_size("text"),
                        color=NEUTRAL_COLOR,
                    )
                if len(curve_axes) > 1:
                    iteration_axis(curve_axes[0], label=False)
                round_ticks(axis)
                if name in ("Measure", "NormalizedMeasure", "TotalTime") and len(members) <= 8:
                    # Names at the ends identify runs whose end markers coincide.
                    _end_labels(
                        axis,
                        [
                            (
                                float(curves[position][0][-1]),
                                float(np.asarray(curves[position][1], dtype=float)[-1]),
                                # One panel with both methods names the method too; a
                                # degree sign marks a last sample purity below 1.
                                _open_name(
                                    end_names[position]
                                    if len(layout) == 1
                                    else str(curves[position][2]["label"]),
                                    series[position][0].purity,
                                ),
                                _label_color(curves[position][2]),
                            )
                            for position in members
                            if np.size(curves[position][0])
                        ],
                        [(curves[position][0], curves[position][1]) for position in members],
                    )
            title_blocks(layout)
            labeled_open = name in ("Measure", "NormalizedMeasure", "TotalTime") and any(
                item.purity.size and float(item.purity[-1]) < 1.0 for item, _ in series
            )
            # One record per run and iteration with a defined value.
            recorded = np.concatenate(
                [defined(name, item, np.asarray(values(item), dtype=float)) for item, _ in series]
            )
            finish(
                figure,
                name,
                (
                    *notes,
                    *peak_notes,
                    *((_DEGREE_NOTE,) if labeled_open else ()),
                ),
                phase,
                opened,
                line_only,
                [
                    _item_count(
                        "records",
                        [recorded],
                        [recorded] if layout[0][0][-1].get_yscale() == "log" else (),
                    )
                ],
            )

        # Measure ratio over purity: the ratio approaches 1 as a run settles.
        ratios: list[Curve] = []
        for item, style in series:
            ratio = np.divide(
                item.measure_before_trim[1:],
                item.measure_before_trim[:-1],
                out=np.full(max(0, item.measure_before_trim.size - 1), np.nan),
                where=item.measure_before_trim[:-1] != 0,
            )
            ratios.append((np.arange(2, item.measure_before_trim.size + 1), ratio, style))
        # The first growth steps multiply the measure many times. When a ratio exceeds 2,
        # the high ratios get a panel of their own, so the later ratios, near 1, stay
        # readable.
        figure, layout, ratio_notes = _history_figure(
            ratios,
            (1.4, 1.0),
            scale_values=(),
            fixed_break=_RATIO_CAP,
            groups=method_groups,
            # The peak panel is about 0.6 times the ratio panel, as tall as needed for three
            # round tick labels.
            strip_ratio=0.85,
            band_note="grey band: minimum-to-maximum measure ratio of the other method's runs",
        )
        figures.append(figure)
        ratio_notes.insert(0, r"$V_k$: measure before trimming in iteration $k$")
        opened = False
        for block, (ratio_axes, (bottom,), members) in enumerate(layout):
            top = ratio_axes[-1]
            # A thin solid grey line: dotted lines are runs here.
            top.axhline(1.0, color="#777777", linestyle="-", linewidth=_line(0.8), zorder=1)
            purity_taken: set[tuple[float, float]] = set()
            for position in members:
                steps, ratio, style = ratios[position]
                item = series[position][0]
                if (
                    _plot_curve(bottom, iterations(item), item.purity, style, taken=purity_taken)
                    and _ALTERNATE_NOTE not in ratio_notes
                ):
                    ratio_notes.append(_ALTERNATE_NOTE)
                for axis in ratio_axes:
                    opened |= _mark_open_end(axis, steps, ratio, item.purity, style)
                opened |= _mark_open_end(bottom, iterations(item), item.purity, item.purity, style)
            round_ticks(top)
            _broken_axis_label(ratio_axes, "measure ratio\n" + r"$V_k / V_{k-1}$")
            bottom.set_ylabel("sample purity")
            _fraction_axis(bottom)
            for axis in ratio_axes:
                iteration_axis(axis, label=False)
            phase = iteration_axis(bottom, label=block == len(layout) - 1)
            # The guide name stands right of the panel, where no line passes.
            top.annotate(
                r"$V_k = V_{k-1}$",
                xy=(1.0, 1.0),
                xycoords=("axes fraction", "data"),
                xytext=(4.0, 0.0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=text_size("text"),
                color=NEUTRAL_COLOR,
                annotation_clip=False,
            )
            if len(members) <= 8:
                # The runs end together near purity 1, where their end markers overlap: names
                # at the ends of the purity histories, with a degree sign for a last sample
                # purity below 1, say which run ends where.
                _end_labels(
                    bottom,
                    [
                        (
                            float(iterations(series[position][0])[-1]),
                            float(series[position][0].purity[-1]),
                            _open_name(
                                end_names[position]
                                if len(layout) == 1
                                else str(series[position][1]["label"]),
                                series[position][0].purity,
                            ),
                            _label_color(series[position][1]),
                        )
                        for position in members
                        if series[position][0].purity.size
                    ],
                    [
                        (iterations(series[position][0]), series[position][0].purity)
                        for position in members
                    ],
                )
        title_blocks(layout)
        if len(series) <= 8 and any(
            item.purity.size and float(item.purity[-1]) < 1.0 for item, _ in series
        ):
            ratio_notes.append(_DEGREE_NOTE)
        # A record with a nonfinite measure has no measure ratio; a ratio after a zero measure
        # is not defined, so it is no omission.
        finish(
            figure,
            "MeasureRatioPurity",
            ratio_notes,
            phase,
            opened,
            omitted=[
                _item_count(
                    "records",
                    [
                        np.concatenate([item.measure_before_trim for item, _ in series]),
                        np.concatenate([item.purity for item, _ in series]),
                    ],
                    shared=True,
                )
            ],
        )

        # Consolidation trades measure for purity. Each run shows its recorded path from
        # the last exploration iteration to its last iteration. The exploration part is
        # left out: there the box grows and shrinks, and its path would hide the trade.
        # The paths end near purity 1, where they cross each other. So the figure has two
        # parts: overview panels at the top show every path on the full purity range, and
        # small panels below show one run each in the region from purity 0.9 to 1 (small
        # multiples), on shared scales, with the other runs in light grey behind it.
        detail_low = 0.9
        paths: list[tuple[np.ndarray, np.ndarray] | None] = []
        window: list[float] = []
        for item, _ in series:
            if not item.purity.size:
                paths.append(None)
                continue
            start = _consolidation_start(item)
            # Without both phases there is no end of exploration to start the path; the
            # last state alone is marked.
            first = item.purity.size - 1 if start is None or start < 2 else start - 2
            path_x = np.asarray(item.purity[first:], dtype=float)
            path_y = np.asarray(normalized_series(item)[first:], dtype=float)
            paths.append((path_x, path_y))
            window.extend(
                float(value)
                for value, purity in zip(path_y, path_x, strict=True)
                if purity >= detail_low and np.isfinite(value)
            )
        # A path is drawn only between points with both coordinates; an end marker only
        # at a last point with both coordinates. The caption names only what is drawn.
        any_path = any(
            path is not None
            and bool(
                np.any(
                    (np.isfinite(path[0]) & np.isfinite(path[1]))[:-1]
                    & (np.isfinite(path[0]) & np.isfinite(path[1]))[1:]
                )
            )
            for path in paths
        )
        any_end = any(
            path is not None and bool(np.isfinite(path[0][-1]) and np.isfinite(path[1][-1]))
            for path in paths
        )

        def draw_path(target: Axes, position: int) -> None:
            """Draw the consolidation path of the run at ``position`` of ``series`` into ``target``.

            A short bar marks the last exploration iteration, and the run marker the last
            iteration (open when the last sample purity is below 1). The line and bar need a
            drawn segment. :func:`draw_arrowhead` adds the direction of travel once the panel
            limits are final.
            """
            path = paths[position]
            if path is None:
                return
            path_x, path_y = path
            style = series[position][1]
            drawn = np.isfinite(path_x) & np.isfinite(path_y)
            # Line and start bar only for a path with a drawn segment, as the caption says.
            if bool(np.any(drawn[:-1] & drawn[1:])):
                target.plot(
                    path_x,
                    path_y,
                    **{**style, "marker": "none", "label": "_nolegend_", "zorder": 3},
                )
                target.plot(
                    path_x[:1],
                    path_y[:1],
                    linestyle="none",
                    marker="|",
                    markersize=_mark(9.0),
                    color=style["color"],
                    markeredgecolor=darker_color(str(style["color"]), 0.6)
                    if isinstance(style["color"], str)
                    else style["color"],
                    markeredgewidth=_line(1.6),
                    zorder=4,
                    label="_nolegend_",
                )
            target.plot(
                path_x[-1:],
                path_y[-1:],
                **{
                    **style,
                    "linestyle": "none",
                    "markevery": None,
                    "markerfacecolor": "white" if path_x[-1] < 1.0 else style["color"],
                    "label": "_nolegend_",
                    "zorder": 5,
                },
            )

        def draw_arrowhead(
            target: Axes,
            position: int,
            frame: tuple[float, float, float, float] | None = None,
        ) -> None:
            """Add the arrowhead of the run at ``position`` to ``target``, with final limits.

            The arrowhead sits in the middle of the last long visible movement: the last
            visible segment part whose screen length is at least half of the longest. So it
            shows the latest direction of travel, also where a path turns back on its own
            line, and it stays clear of the end marker. A part is visible inside the panel
            limits and outside ``frame`` (left, right, bottom, top in data units), the grey
            frame that the small panels show in detail; a segment part that crosses the
            frame keeps its longer piece outside it.
            """
            path = paths[position]
            if path is None:
                return
            style = series[position][1]
            # Screen coordinates: equal lengths look equal, also on a logarithmic axis.
            left, right = target.get_xlim()
            bottom, top = target.get_ylim()
            transform = target.transData
            screen = transform.transform(np.column_stack(path))
            corners = transform.transform([(left, bottom), (right, top)])
            enter, leave = _visible_parts(
                screen[:, 0],
                screen[:, 1],
                (
                    float(corners[:, 0].min()),
                    float(corners[:, 0].max()),
                    float(corners[:, 1].min()),
                    float(corners[:, 1].max()),
                ),
            )
            if frame is not None:
                box = transform.transform([(frame[0], frame[2]), (frame[1], frame[3])])
                inside_enter, inside_leave = _visible_parts(
                    screen[:, 0],
                    screen[:, 1],
                    (
                        float(box[:, 0].min()),
                        float(box[:, 0].max()),
                        float(box[:, 1].min()),
                        float(box[:, 1].max()),
                    ),
                )
                crossed = inside_leave > inside_enter
                # The pieces before and after the frame; the longer one stays.
                before = np.minimum(leave, inside_enter) - enter
                after = leave - np.maximum(enter, inside_leave)
                keep_before = crossed & (before >= after)
                keep_after = crossed & ~keep_before
                enter, leave = (
                    np.where(keep_after, np.maximum(enter, inside_leave), enter),
                    np.where(keep_before, np.minimum(leave, inside_enter), leave),
                )
            step = np.diff(screen, axis=0)
            drawn = np.all(np.isfinite(screen), axis=1)
            lengths = np.hypot(step[:, 0], step[:, 1]) * (leave - enter)
            lengths = np.where(drawn[:-1] & drawn[1:] & (leave > enter), lengths, -np.inf)
            longest = float(np.max(lengths)) if lengths.size else -np.inf
            if not (np.isfinite(longest) and longest > 0.0):
                return
            chosen = int(np.flatnonzero(lengths >= 0.5 * longest)[-1])
            begin, end = float(enter[chosen]), float(leave[chosen])
            # The tip stands in the middle of the visible part.
            tail, tip = transform.inverted().transform(
                [
                    screen[chosen] + begin * step[chosen],
                    screen[chosen] + 0.5 * (begin + end) * step[chosen],
                ]
            )
            target.annotate(
                "",
                xy=(float(tip[0]), float(tip[1])),
                xytext=(float(tail[0]), float(tail[1])),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": style["color"],
                    "linewidth": 0.0,
                    "mutation_scale": _mark(13.0),
                    "shrinkA": 0.0,
                    "shrinkB": 0.0,
                },
                zorder=3.5,
            )

        # With method blocks elsewhere, each method gets its own overview panel; the
        # overview panels share their scales.
        path_groups = method_groups or [list(range(len(series)))]
        detailed = [position for position, path in enumerate(paths) if path is not None]
        if not window:
            # No point reaches purity 0.9: there is no crowded end region to detail.
            detailed = []
        # Three small panels per row at most (two at one column), so each path keeps a
        # readable width; each method starts a new row, and its rows hold about equal
        # numbers of panels.
        columns = max(
            1,
            min(
                2 if _one_column() else 3,
                max(
                    len([position for position in members if position in detailed])
                    for members in path_groups
                ),
            ),
        )
        # Each method starts a new row of small panels, so a row never mixes the methods.
        cells: list[tuple[int, int]] = []
        detail_rows = 0
        for members in path_groups:
            shown = [position for position in members if position in detailed]
            if not shown:
                continue
            per_row = -(-len(shown) // -(-len(shown) // columns))
            cells.extend(
                (detail_rows + order // per_row, order % per_row) for order in range(len(shown))
            )
            detail_rows += -(-len(shown) // per_row)
        figure = Figure(
            figsize=_figure_size(6.4, 4.4 + 2.5 * detail_rows, 2.2 + 1.35 * detail_rows)
        )
        FigureCanvasAgg(figure)
        # One grid for all panels: with an odd count of small panels per row and two
        # overview panels, each small panel spans two grid columns, so the overview panels
        # split the top row evenly.
        factor = len(path_groups) if columns % len(path_groups) else 1
        grid = figure.add_gridspec(
            1 + detail_rows, columns * factor, height_ratios=(1.5, *([1.0] * detail_rows))
        )
        span = columns * factor // len(path_groups)
        overviews: list[Axes] = []
        for group in range(len(path_groups)):
            overviews.append(
                figure.add_subplot(
                    grid[0, group * span : (group + 1) * span],
                    sharex=overviews[0] if overviews else None,
                    sharey=overviews[0] if overviews else None,
                )
            )
        details: list[Axes] = []
        for row, cell in cells:
            details.append(
                figure.add_subplot(
                    grid[1 + row, cell * factor : (cell + 1) * factor],
                    sharex=details[0] if details else None,
                    sharey=details[0] if details else None,
                )
            )
        for axis in figure.axes:
            # Tick labels made after the style context ends copy this font.
            axis.tick_params(labelfontfamily="cmr10")
        figures.append(figure)
        for group, (axis, members) in enumerate(zip(overviews, path_groups, strict=True)):
            for position in members:
                draw_path(axis, position)
            axis.set_xlabel("sample purity")
            if group == 0:
                axis.set_ylabel("normalized measure\n" + normalized_label_short)
            else:
                axis.tick_params(labelleft=False)
            if len(path_groups) > 1:
                axis.set_title(
                    ("box runs", "component runs")[group],
                    fontsize=text_size("panel_title"),
                    loc="left",
                )
        _fraction_axis(overviews[0], "x")
        _log_if_wide(overviews[0], _last_values([normalized_series(item) for item, _ in series]))
        drawn_values = [
            float(value)
            for path in paths
            if path is not None
            for value in path[1]
            if np.isfinite(value)
        ]
        if overviews[0].get_yscale() == "linear" and drawn_values:
            # The overview axis spans the drawn values and the detail window, 5 % beyond
            # them, with about six round steps.
            low_y, high_y = min(drawn_values), max(drawn_values)
            if detailed:
                low_w, high_w = min(window), max(window)
                pad_w = 0.08 * (high_w - low_w) if high_w > low_w else 0.05 * high_w
                low_y, high_y = min(low_y, low_w - pad_w), max(high_y, high_w + pad_w)
            margin = 0.05 * (high_y - low_y) if high_y > low_y else 0.05 * max(abs(high_y), 1e-12)
            overviews[0].set_ylim(low_y - margin, high_y + margin)
            overviews[0].yaxis.set_major_locator(tick_locator(6))
        if detailed:
            low_value, high_value = min(window), max(window)
            pad = 0.08 * (high_value - low_value) if high_value > low_value else 0.05 * high_value
            # Limits of the small panels: a little room below 0.9, so a path at 0.9 does not
            # lie on the spine.
            detail_window = (detail_low - 0.005, 1.005, low_value - pad, high_value + pad)
            for axis in overviews:
                axis.add_patch(
                    Rectangle(
                        (detail_low, low_value - pad),
                        1.005 - detail_low,
                        high_value - low_value + 2.0 * pad,
                        fill=False,
                        edgecolor="#888888",
                        linewidth=_line(0.8),
                        zorder=6,
                    )
                )
            for (row, cell), axis, position in zip(cells, details, detailed, strict=True):
                # The other runs in light grey give each run its context.
                for other in detailed:
                    path = paths[other]
                    if other != position and path is not None and path[0].size > 1:
                        axis.plot(
                            *path,
                            color="#e2e2e2",
                            linewidth=_line(0.7),
                            zorder=1,
                            label="_nolegend_",
                        )
                draw_path(axis, position)
                # With method blocks, the first panel of a row names the method in its axis
                # label, and each title names the variant alone.
                method = next(
                    (
                        ("box runs", "component runs")[group]
                        for group, members in enumerate(path_groups)
                        if position in members
                    ),
                    "",
                )
                blocks = len(path_groups) > 1
                axis.set_title(
                    str(series[position][1]["label"]) if blocks else end_names[position],
                    fontsize=text_size("panel_title"),
                    pad=3.0,
                    loc="left",
                )
                if cell == 0:
                    # Wider line spacing: the subscripts of the second line would touch the
                    # descenders of the first.
                    axis.set_ylabel(
                        (method + "\n" if blocks else "") + normalized_label_short,
                        linespacing=1.5,
                    )
                else:
                    axis.tick_params(labelleft=False)
                # Every small panel shows its purity ticks, so each path reads on its own and
                # the rows keep equal gaps; the bottom row names the axis.
                if row == detail_rows - 1:
                    axis.set_xlabel("sample purity")
            details[0].set_xlim(detail_window[0], detail_window[1])
            details[0].set_xticks((0.9, 0.95, 1.0), ("0.90", "0.95", "1"))
            details[0].set_ylim(detail_window[2], detail_window[3])
            details[0].yaxis.set_major_locator(tick_locator(4))
        # Arrowheads last: they measure the movements on the screen, with the final limits.
        # In the overview panels the grey frame hides the movements that the small panels
        # show, so each overview arrowhead stands outside the frame.
        overview_frame = (
            (detail_window[0], detail_window[1], detail_window[2], detail_window[3])
            if detailed
            else None
        )
        for axis, members in zip(overviews, path_groups, strict=True):
            for position in members:
                draw_arrowhead(axis, position, overview_frame)
        for axis, position in zip(details, detailed, strict=True):
            draw_arrowhead(axis, position)
        # One record per path point; a run without a normalization has no path.
        defined_paths = [
            path
            for path, (item, _) in zip(paths, series, strict=True)
            if path is not None and item.normalized_measure is not None
        ]
        path_purity = np.concatenate([np.empty(0), *(path[0] for path in defined_paths)])
        path_measure = np.concatenate([np.empty(0), *(path[1] for path in defined_paths)])
        finish(
            figure,
            "PurityNormalizedMeasure",
            (
                normalized_note,
                *(
                    (
                        "lines: recorded consolidation path, from the last exploration "
                        "iteration (short bar) to the last iteration (run marker)",
                        "arrowhead: direction of travel",
                    )
                    if any_path
                    else ("markers: last iteration of each run",)
                    if any_end
                    else ()
                ),
                *(
                    (
                        "small panels: one run each, purity 0.9 to 1 (grey frame), shared scales",
                        "light grey in the small panels: the other runs",
                    )
                    if detailed
                    else ()
                ),
            ),
            (),
            any(item.purity.size and float(item.purity[-1]) < 1.0 for item, _ in series),
            omitted=[
                _item_count(
                    "records",
                    [path_purity, path_measure],
                    [path_measure] if overviews[0].get_yscale() == "log" else (),
                    shared=True,
                )
            ],
        )

        # With one sample count for every run and iteration, the evaluations are the
        # iterations times that count: the view would repeat NormalizedMeasure.
        if len(sample_counts) > 1:
            figure, layout, peak_notes = _history_figure(
                [
                    (item.cumulative_evaluations, normalized_series(item), style)
                    for item, style in series
                ],
                (1.6, 1.0),
                scale_values=_last_values([normalized_series(item) for item, _ in series]),
                groups=method_groups,
            )
            figures.append(figure)
            opened = False
            # The unit rule reads the finite counts only: an unavailable count draws nothing.
            most = max(
                [
                    0.0,
                    *(
                        float(count)
                        for item, _ in series
                        for count in item.cumulative_evaluations
                        if np.isfinite(count)
                    ),
                ]
            )
            for block, (normalized_axes, (bottom,), members) in enumerate(layout):
                top = normalized_axes[-1]
                purity_taken = set()
                for position in members:
                    item, style = series[position]
                    if (
                        _plot_curve(
                            bottom,
                            item.cumulative_evaluations,
                            item.purity,
                            style,
                            taken=purity_taken,
                        )
                        and _ALTERNATE_NOTE not in peak_notes
                    ):
                        peak_notes.append(_ALTERNATE_NOTE)
                    for axis in normalized_axes:
                        opened |= _mark_open_end(
                            axis,
                            item.cumulative_evaluations,
                            normalized_series(item),
                            item.purity,
                            style,
                        )
                    opened |= _mark_open_end(
                        bottom, item.cumulative_evaluations, item.purity, item.purity, style
                    )
                top.set_ylabel("normalized measure\n" + normalized_label_short)
                bottom.set_ylabel("sample purity")
                round_ticks(top)
                _fraction_axis(bottom)
                bottom.set_xlim(left=0.0)
                _thousands_axis(bottom, most, "total evaluations", narrow=False)
                if block < len(layout) - 1:
                    # Only the bottom block names the shared horizontal axis.
                    bottom.set_xlabel("")
                if len(members) <= 8:
                    _end_labels(
                        top,
                        [
                            (
                                float(series[position][0].cumulative_evaluations[-1]),
                                float(normalized_series(series[position][0])[-1]),
                                _open_name(
                                    str(series[position][1]["label"]), series[position][0].purity
                                ),
                                _label_color(series[position][1]),
                            )
                            for position in members
                            if series[position][0].cumulative_evaluations.size
                        ],
                        [
                            (
                                series[position][0].cumulative_evaluations,
                                normalized_series(series[position][0]),
                            )
                            for position in members
                        ],
                    )
            title_blocks(layout)
            # One record per run and iteration. A run without a normalization draws only its
            # purity: its normalized measure does not exist, so it stands in as 1.
            normalized = np.concatenate(
                [
                    np.ones(item.purity.size)
                    if item.normalized_measure is None
                    else normalized_series(item)
                    for item, _ in series
                ]
            )
            records = _item_count(
                "records",
                [
                    np.concatenate([item.cumulative_evaluations for item, _ in series]),
                    np.concatenate([item.purity for item, _ in series]),
                    normalized,
                ],
                [normalized] if layout[0][0][-1].get_yscale() == "log" else (),
                shared=True,
            )
            finish(
                figure,
                "EvaluationsPurityNormalizedMeasure",
                (
                    normalized_note,
                    *peak_notes,
                    *((_DEGREE_NOTE,) if opened and len(series) <= 8 else ()),
                ),
                (),
                opened,
                omitted=[records],
            )

        # The end values by name: the history views end in one crowded point per run.
        rows = [(name, item, style) for (item, style), name in zip(series, run_names, strict=True)]
        figure = _comparison_final_figure(
            rows, raw_normalized_series, len(boxes), normalized_label, (normalized_note,)
        )
        use_exact_decimal_ticks(figure)
        _retain_figure(figures, figure, folder, "ComparisonFinal", False, save_style)
    return tuple(figures)
