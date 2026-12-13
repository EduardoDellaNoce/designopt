# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Figures of surrogate training data, validation, sections, and top-down learning progress.

Every function creates new figures in the shared DesignOptPy style
(:func:`designoptpy.core.plotting.style.figure_style`): Computer Modern text, a legend
above the axes, and colors with fixed meanings. Red marks only designs that violate a
requirement (bad designs); data series and predictions take the neutral item colors. The
caller owns the returned figures and closes them. A function that fails closes the figures
that it created.

Training data. A scatter matrix shows pairs of data columns as point plots. The panels of a
measure against a design variable have a light tint, because they show the responses that a
surrogate learns.

Cross-validation. A held-out prediction comes from a model fitted without the validation
fold of its observation. The identity line ``predicted = observed`` marks exact prediction.
Both axes of a panel have the same range and scale, so the distance of a point from the line
is its prediction error. A residual is the held-out prediction minus the observation. A
residual panel enlarges the errors, so it shows patterns that the identity line hides: a
bias at high or low responses, or a spread that grows with the response. A pooled metric
averages over all folds. Per-fold panels show how much the error varies between folds: a
fold whose rows lie in a region that the other folds do not cover can have a much larger
error.

Sections. A section varies one design coordinate across its training range and holds the
other coordinates at the training centroid (the mean training design). The training points
are projected onto the section coordinate. Their other coordinates differ from the
centroid, so their distance from the section line is not a prediction error; the legend
labels them "other variables vary". With one design variable, they are the training data
themselves. For a Gaussian marginal prediction, the band of two standard deviations around
the mean holds the response with a probability of about 95 %. Response uncertainty includes
the observation noise; latent uncertainty excludes it.

Progress of top-down learning. A model snapshot is the saved model state before the update
of one learning round (see :mod:`designoptpy.surrogate.learning_snapshots`). The snapshot of
a record is its ``model_before_update``. When that is None and ``result.final_checkpoint``
has the same iteration number, the snapshot of the checkpoint is used: a sparse retention
policy with ``retain_final=True`` can keep the state before the final update only there,
because rounds without a novel design can follow that update. A snapshot without training
designs counts as missing.

A contour joins the points with the same predicted response. In three dimensions these
points form an isosurface. Marching tetrahedra extracts it: the method splits each grid cell
into tetrahedra (four-corner solids) and finds the level set in each of them. A slice is a
two-dimensional section of a three-dimensional prediction at one value of the third design
variable. The slices lie at the centers of equal slabs of its range. Each slice shows the
designs of its slab projected onto it, so their distance from a boundary is approximate.

A progress map shows one measure:

- The predicted lower-limit boundary is blue and dashed; the predicted upper-limit boundary
  is purple and solid. The limits are inclusive.
- Red hatching marks where the snapshot predicts a violation of either limit: a design there
  is predicted to be bad. The unhatched region meets the limits of this measure only; other
  measures can still make a design there bad.
- Grey marks where nothing is predicted. The grey is darker than the hatched region on
  average, so the two regions differ also in grayscale.
- Training designs are grey open circles. A red cross with a white halo inside a circle marks
  an observed violation of this measure (a bad design). Yellow diamonds mark the designs
  selected in the round, for any measure.

In the three-dimensional view, the lower-limit surface is a filled, shaded surface. The
upper-limit surface is a faint flat fill with contour rings on horizontal planes, so the two
differ also without color and the lower surface stays visible. A thin grey line marks where
a surface leaves the prediction range. The axes draw in a fixed order, not by depth, so the
markers lie over the surfaces. A mark behind the shaded surface, as seen from the initial
camera, is redrawn in tones of the surface, as if seen through it. Crosses and diamonds keep
their hue, so their meaning does not change with depth. Interactive rotation does not update
this depth cue.

A record without a model snapshot gives an observation-only figure: a fitted boundary needs
the model state before the update, so the figure cannot show one. Its observed designs are
the rows of ``result.initial_designs`` followed by the selected designs of every earlier
record. This reconstruction includes rejected designs (a signed infinite response), which
the training designs of a model leave out. After
:func:`~designoptpy.surrogate.train_top_down_mapping` resumes a fitted model,
``initial_designs`` is an empty matrix, so only the designs of earlier rounds appear. The
reconstructed designs have no aligned measures, so the figure marks no observed violation.

Learning history. The changed-status share tells whether the learned boundary has stopped
moving. Each snapshot and the final model classify the same random comparison designs: a
design meets the limits of a measure or violates them. The share is the percentage of
designs whose class differs from the class of the final model. A curve that falls to zero
and stays there means that later updates no longer change the predicted region; a late rise
means that an update moved the boundary. The comparison designs are uniform in the
design-space box, so the share estimates a fraction of the design-space volume. The final
model is the reference, not the truth: zero disagreement means that the model stopped
changing, not that it is correct. Cross-validation judges the accuracy.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any, Literal, cast
from weakref import WeakKeyDictionary

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection, PolyCollection
from matplotlib.colors import to_hex, to_rgba, to_rgba_array
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    MaxNLocator,
    NullLocator,
)
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import ArrayLike

from designoptpy.core.choices import parse_choice
from designoptpy.core.plotting.figures import (
    ItemCount,
    set_omission_note,
    tick_locator,
    use_exact_decimal_ticks,
)
from designoptpy.core.plotting.level_sets import marching_tetrahedra
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    COLUMN_LAYOUTS,
    ISO_RATIO,
    MARKER_SIZE,
    NEUTRAL_COLOR,
    NOTE_LINE_SPACING,
    PHASE_COLOR,
    SHAPE_RATIOS,
    darker_color,
    figure_size,
    figure_style,
    is_light_color,
    item_color,
    nearest_shape_size,
    text_size,
)
from designoptpy.core.validation import validate_integer
from designoptpy.surrogate.boundary_plotting import (
    _SURFACE_STYLE,
    _UNPREDICTED_COLOR,
    _UNPREDICTED_EDGE,
    _camera_direction,
    _fit_hatch_spacing,
    _hidden_behind,
    _in_row_batches,
    _number,
    _oriented_triangles,
    _prediction_batch_size,
    _with_defaults,
)
from designoptpy.surrogate.learning_snapshots import MissingModelSnapshotWarning
from designoptpy.surrogate.model_protocols import (
    SurrogateModel,
    _mean_prediction,
    _real_numeric_array,
    validate_prediction_batch,
)
from designoptpy.surrogate.top_down import TopDownActiveLearningResult, TopDownIteration
from designoptpy.surrogate.validation import CrossValidationResult

# Above this many points, a scatter uses small, half-transparent markers so that dense
# regions stay readable and single points stay visible.
_DENSE_POINTS = 40
# Camera of the three-dimensional progress view, in degrees.
_VIEW_ELEVATION = 24.0
_VIEW_AZIMUTH = -55.0
# Hatch of the predicted violation region: the red of bad designs, 45 % opaque.
_HATCH_COLOR = (*to_rgba(BAD_COLOR)[:3], 0.45)
# Round tick steps: ticks fall on multiples of 1, 2, or 5 times a power of ten.
_TICK_STEPS = [1.0, 2.0, 5.0, 10.0]
# Colors of the two predicted limit boundaries of the progress view: blue for the lower
# limit and purple for the upper limit. Neither color means good or bad.
_LOWER_LIMIT_COLOR = item_color(0)
_UPPER_LIMIT_COLOR = item_color(3)
# Color of the prediction lines and of the data points of the matrix views.
_PREDICTION_COLOR = item_color(0)
# Color of the designs selected in a learning iteration (yellow, with a darker edge).
_SELECTED_COLOR = item_color(2)
# Background of the scatter-matrix panels that show a measure against a design variable,
# and the width of the empty track between the design-variable and measure blocks, as a
# fraction of a panel.
_RESPONSE_PANEL_COLOR = "#EEF2F7"
_BLOCK_GAP = 0.12
# Height of a residual panel of the cross-validation plot, as a fraction of its width.
_RESIDUAL_ASPECT = 0.8
# Observed-violation crosses: red with a white halo, so they stay visible on the red
# hatch; drawn above the selected diamonds, so a diamond never hides a cross.
_CROSS_STYLE: dict[str, object] = {
    "s": 28.0,
    "marker": "x",
    "color": BAD_COLOR,
    "linewidths": 1.5,
    "zorder": 6,
    "path_effects": [withStroke(linewidth=3.0, foreground="white")],
}
# Edge of the open training circles of the progress views.
_TRAINING_EDGE = "#5a5a5a"
# In the three-dimensional view, a surface of at least this opacity hides the markers
# behind it.
_OCCLUDING_OPACITY = 0.2
# Colors of the two round kinds of the learning history: yellow for limit rounds and
# purple for exploration rounds, the item colors that come after the blue and cyan of the first two
# measure lines; grey stays for references.
_LIMIT_ROUND_COLOR = item_color(2)
_EXPLORATION_ROUND_COLOR = item_color(3)

# Panel layout of the cross-validation plot: one panel per measure with all held-out rows,
# or one panel per measure and fold with the rows of that fold.
type CrossValidationPanels = Literal["pooled", "per-fold"]


def _matrix(value: ArrayLike, name: str) -> np.ndarray:
    """Return real numeric plotting values as a sample-major float64 matrix.

    A vector becomes one column. NaN and infinity stay, so the plot can show unavailable
    values; regression training checks finiteness separately.

    Raises
    ------
    ValueError
        If the values are not real numeric data or are neither a vector nor a matrix.
    """
    array = _real_numeric_array(value, name)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError(f"{name} must be a one- or two-dimensional array")
    return array


def _names(values: Sequence[str] | None, count: int, symbol: str, kind: str) -> tuple[str, ...]:
    """Return the display names, or the default symbols ``"$x_{1}$"`` to ``"$x_{count}$"``.

    Parameters
    ----------
    values : sequence of str or None
        Display names, one per column. None selects the default symbols.
    count : int
        Number of columns.
    symbol : str
        Letter of the default symbols, such as ``"x"``.
    kind : str
        Name of the quantity in the error message, such as ``"measure"``.

    Returns
    -------
    tuple of str
        One name per column.

    Raises
    ------
    ValueError
        If ``values`` does not hold exactly ``count`` names.
    """
    if values is None:
        return tuple(f"${symbol}_{{{index + 1}}}$" for index in range(count))
    names = tuple(values)
    if len(names) != count:
        raise ValueError(f"{kind} names must match the number of columns")
    return names


def _selection(indices: Sequence[int] | None, count: int, name: str) -> tuple[int, ...]:
    """Return the distinct selected zero-based column indices in increasing order.

    Parameters
    ----------
    indices : sequence of int or None
        Selected column indices. None selects every column.
    count : int
        Number of columns.
    name : str
        Argument name in the error messages, such as ``"measure_indices"``.

    Returns
    -------
    tuple of int
        Sorted distinct indices. The order of the selection does not change the panel order.

    Raises
    ------
    TypeError
        If an index is not an integer.
    ValueError
        If an index is negative or not below ``count``, or the selection is empty.
    """
    if indices is None:
        return tuple(range(count))
    chosen = sorted({validate_integer(index, name, minimum=0) for index in indices})
    if not chosen:
        raise ValueError(f"{name} must select at least one column")
    if chosen[-1] >= count:
        raise ValueError(f"{name} must lie below the column count {count}")
    return tuple(chosen)


def _count(number: int, noun: str) -> str:
    """Return a count with its noun, such as ``"1 measure"`` or ``"400 samples"``."""
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _fit_text(r_squared: float, rmse: float) -> str:
    """Return the fit text of a cross-validation panel title.

    Parameters
    ----------
    r_squared : float
        Coefficient of determination. A nonfinite value is unavailable.
    rmse : float
        Root mean squared error. A nonfinite value is unavailable.

    Returns
    -------
    str
        ``"$R^2$ = <value>, RMSE = <value>"`` with three significant digits. For
        ``0.995 <= r_squared < 1``, the coefficient reads ``"$R^2 = 1 - <gap>$"``, because it
        would round to 1.00 and lose the digits of the gap. An unavailable value reads
        ``"unavailable"``.
    """
    r_squared = r_squared if np.isfinite(r_squared) else float("nan")
    rmse = rmse if np.isfinite(rmse) else float("nan")
    fit = (
        f"$R^2 = 1 - {_number(1.0 - r_squared).strip('$')}$"
        if 0.995 <= r_squared < 1.0
        else f"$R^2$ = {_number(r_squared)}"
    )
    return f"{fit}, RMSE = {_number(rmse)}"


def _point_style(count: int) -> tuple[float, float]:
    """Return the marker area (square points) and opacity of a scatter with ``count`` points.

    Up to :data:`_DENSE_POINTS` points, a marker has the diameter of the shared marker size
    (:data:`designoptpy.core.plotting.style.MARKER_SIZE`). Above, the markers have half and
    then a quarter of that area and are partly transparent, so that overlapping markers add up
    to a darker color and dense regions show their density.
    """
    area = MARKER_SIZE**2
    if count <= _DENSE_POINTS:
        return area, 0.9
    if count <= 200:
        return 0.5 * area, 0.6
    return 0.25 * area, 0.5


class _OverlayKey(tuple[Artist, ...]):
    """Legend key that draws several artists on top of each other, with one label.

    The legend draws it with ``HandlerTuple(ndivide=1)``, so the markers overlap, for example a
    ring with a cross inside.

    Parameters
    ----------
    artists : tuple of Artist
        Artists whose legend markers are drawn at the same place.
    label : str
        Legend text.
    """

    label: str

    def __new__(cls, artists: tuple[Artist, ...], label: str) -> _OverlayKey:
        """Create the key from its artists and label."""
        key = super().__new__(cls, artists)
        key.label = label
        return key

    def get_label(self) -> str:
        """Return the legend text."""
        return self.label


class _PairKey(_OverlayKey):
    """Legend key that draws several artists side by side, with one label.

    The legend draws it with ``HandlerTuple(ndivide=None)``, so each artist gets its own part of
    the key width.
    """


# Height in inches that a legend with a fixed row count reserves at the figure top.
_LEGEND_RESERVE: WeakKeyDictionary[Figure, float] = WeakKeyDictionary()


# A map or a volume view of one round: a square figure of the full print width with the
# two-column legend above the plot, the layout of the classifier views.
_PROGRESS_FIGURE_SIZE = (COLUMN_LAYOUTS["full"].width,) * 2


def _slice_figure_size(
    rows: int,
    panel: float,
    legend_rows: int,
    title_lines: int,
    footer_lines: int,
) -> tuple[float, float]:
    """Return the size in inches of a slice figure of the full print width.

    The content height sums the legend, title, panels, and footer, so the panels stay square at
    the full column width. Square panels cannot take added height, so the figure keeps this
    height (``locked_aspect`` of :func:`nearest_shape_size`).
    """
    height = (
        0.24 * legend_rows
        + 0.08
        + 0.2 * title_lines
        + rows * (panel + 0.5)
        + 0.45
        + 0.2 * footer_lines
    )
    return nearest_shape_size(
        COLUMN_LAYOUTS["full"].width, height, minimum_height=height, locked_aspect=True
    )


def _tick_label(value: float, _: object) -> str:
    """Return a tick label without trailing zeros, as mathematical text.

    Parameters
    ----------
    value : float
        Tick value.
    _ : object
        Tick position; not used. The Matplotlib tick formatter signature requires it.

    Returns
    -------
    str
        For example ``"$0$"``, ``"$0.5$"``, or ``"$1000.001$"``. A value that would need ``e``
        notation uses a power of ten, as :func:`_number` writes it.
    """
    if value == 0.0:
        return "$0$"
    text = f"{value:.10g}"
    return _number(value) if "e" in text else f"${text}$"


def _general_math_tick(value: float, _position: int | None) -> str:
    """Return the tick label ``f"${value:g}$"``, such as ``"$0.1$"``; ``_position`` is not used.

    A module-level function, unlike a ``lambda``, can be pickled with the figure into an
    editable figure file.
    """
    return f"${value:g}$"


def _keep_off_edges(figure: Figure) -> None:
    """Keep a small empty margin between the drawn content and the figure edges.

    The constrained layout measures text by its glyph boxes. A mathematical subscript, such as
    ``$f_{1}$`` in an axis label, can reach slightly below that box and touch the edge of a
    saved figure. The function therefore shrinks the layout rectangle by 1.5 % at each edge,
    and below the band that :func:`_figure_legend` reserves for a legend with a fixed row
    count. It also gives the scalar axes exact tick decimals without an offset
    (:func:`~designoptpy.core.plotting.figures.use_exact_decimal_ticks`).

    Parameters
    ----------
    figure : Figure
        Figure with the constrained layout of :func:`figure_style`.
    """
    # One tick format in every figure: "0, 0.5, 1" and "0.25, 0.50, 0.75", never "0.5" beside
    # "0.25". Full numbers without an offset keep each label readable on its own.
    use_exact_decimal_ticks(figure, use_offset=False)
    engine = figure.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        # A legend outside the layout keeps its reserved band at the top.
        top = 0.985 - _LEGEND_RESERVE.get(figure, 0.0) / figure.get_figheight()
        engine.set(rect=(0.015, 0.015, 0.97, top - 0.015))


def _content_excess(figure: Figure, *, minimum_gap: float = 0.1) -> float:
    """Return the empty height of a drawn figure beyond the gaps that its layout needs, in inches.

    The function draws the figure without rendering and collects the vertical extents of the
    axes (with titles, tick labels, and axis labels), the legends, and the figure texts. Each
    empty band between them and at the top and bottom edge counts with the part above
    ``minimum_gap`` inches.
    """
    figure.draw_without_rendering()
    renderer = cast(Any, figure.canvas).get_renderer()
    boxes = [axis.get_tightbbox(renderer) for axis in figure.axes if axis.get_visible()]
    boxes += [legend.get_window_extent(renderer) for legend in figure.legends]
    texts = [*figure.texts, getattr(figure, "_supxlabel", None)]
    boxes += [
        text.get_window_extent(renderer)
        for text in texts
        if text is not None and text.get_visible() and text.get_text()
    ]
    intervals = sorted((box.y0, box.y1) for box in boxes if box is not None)
    gap = minimum_gap * figure.dpi
    excess, reached = 0.0, 0.0
    for low, high in intervals:
        excess += max(0.0, low - reached - gap)
        reached = max(reached, high)
    excess += max(0.0, figure.bbox.height - reached - gap)
    return excess / figure.dpi


def _fit_height_to_content(figure: Figure, *, lower_shape: bool = True) -> None:
    """Remove the empty bands of a figure whose panels keep their aspect ratio.

    A panel with a fixed aspect ratio cannot grow into spare height, so the constrained layout
    leaves empty bands between the legend above the panels, the panels, and the footer below
    them. With ``lower_shape``, the figure first takes the lowest allowed shape of the same
    width that holds the drawn content; the panels then shrink by at most 3 %. The legend and
    the footer then move next to the panels. With ``lower_shape``, the figure then loses the
    remaining spare height, so a shape never adds blank bands; without it, the spare height
    becomes equal margins at the top and bottom edge.

    Parameters
    ----------
    figure : Figure
        Complete figure with the constrained layout of :func:`figure_style`, after
        :func:`_keep_off_edges`, with at most one legend.
    lower_shape : bool, default=True
        Allow a lower figure height of the same width.
    """
    engine = figure.get_layout_engine()
    if not isinstance(engine, ConstrainedLayoutEngine):
        return
    width, height = figure.get_size_inches()
    if lower_shape:
        needed = height - _content_excess(figure)
        shapes = sorted(width / ratio for ratio in SHAPE_RATIOS.values())
        lower = [shaped for shaped in shapes if 0.97 * needed <= shaped < height - 1e-6]
        if lower:
            figure.set_size_inches(width, lower[0])
            height = lower[0]
    if len(figure.legends) > 1:
        return
    # The constrained layout keeps a legend above the layout at the top edge and a footer at
    # the bottom edge; a legend with a reserved band (see _figure_legend) also sits at the top
    # edge. Both are placed by hand here instead: the legend directly above the panels and
    # the footer directly below them. The layout rectangle then spans the band between them,
    # which the panels fill.
    figure.draw_without_rendering()
    renderer = cast(Any, figure.canvas).get_renderer()
    pixels = figure.dpi * height
    boxes = [axis.get_tightbbox(renderer) for axis in figure.axes if axis.get_visible()]
    panels = [box for box in boxes if box is not None]
    if not panels:
        return
    content = max(box.y1 for box in panels) - min(box.y0 for box in panels)
    legend = figure.legends[0] if figure.legends else None
    legend_height = 0.0 if legend is None else legend.get_window_extent(renderer).height
    footer = getattr(figure, "_supxlabel", None)
    if footer is not None and not (footer.get_visible() and footer.get_text()):
        footer = None
    footer_height = 0.0 if footer is None else footer.get_window_extent(renderer).height
    # The layout pads its rectangle by h_pad on each side, which is the gap to the legend
    # and to the footer.
    pad = 2.0 * float(engine.get()["h_pad"]) * figure.dpi
    needed = legend_height + footer_height + content + pad
    if lower_shape and needed < 0.97 * pixels:
        # The panels keep their size: they did not use the spare height.
        pixels = needed / 0.97
        figure.set_size_inches(width, pixels / figure.dpi)
    margin = max(0.015 * pixels, 0.5 * (pixels - needed))
    top = pixels - margin - legend_height
    bottom = margin + footer_height
    if legend is not None:
        # The legend keeps its border padding below the anchor point.
        shift = legend.borderaxespad * legend.prop.get_size_in_points() * figure.dpi / 72.0
        legend.set_bbox_to_anchor(
            (0.5, 1.0 - (margin - shift) / pixels), transform=figure.transFigure
        )
    if footer is not None:
        figure.supxlabel(
            footer.get_text(),
            y=margin / pixels,
            va="bottom",
            fontsize=footer.get_fontsize(),
            color=footer.get_color(),
            linespacing=footer.get_linespacing(),
        )
    left, _, rect_width, _ = engine.get()["rect"]
    engine.set(rect=(left, bottom / pixels, rect_width, (top - bottom) / pixels))


def _figure_legend(
    figure: Figure,
    *groups: Sequence[Artist | _OverlayKey],
    rows: int = 0,
    title: str = "",
    opaque_scatter_keys: bool = True,
) -> None:
    """Add the legend above the axes, in the most compact layout that fits the figure width.

    With several groups, the legend first tries one column per group, padded to equal length,
    so an entry keeps its column from one figure to the next. Otherwise, or when that legend is
    too wide, it tries all entries in one row and then one column fewer each time. The renderer
    measures the drawn text, so the layout fits also with mathematical text.

    Parameters
    ----------
    figure : Figure
        Figure that receives the legend.
    *groups : sequence of Artist or _OverlayKey
        Labeled artists or keys, in display order.
    rows : int, default=0
        Smallest row count of the grouped layout. A positive count places the legend outside
        the constrained layout and reserves a band of fixed height for it: ``rows`` times 0.24
        inch plus 0.12 inch, or the drawn legend height when that is larger. Rows with
        subscripts are slightly taller than plain rows, so a legend sized by its content would
        move the axes by a few pixels between figures.
    title : str, default=""
        Figure title, drawn in the figure-title size as the title of the legend, centered
        above its entries. The figure then reads from the top: title, legend, plot, as in
        DesignOptRs.
        A Matplotlib figure title (``suptitle``) and a legend outside the layout would both
        sit at the top edge. Empty draws no title.
    opaque_scatter_keys : bool, default=True
        Draw scatter keys opaque and at least 24 square points in area, so the classes of dense
        data stay readable in the key. False keeps each scatter key as the plotted marker (size
        and opacity), for a view whose key names one kind of point.
    """
    used = [list(group) for group in groups if group]
    flat = [handle for group in used for handle in group]
    layouts: list[tuple[list[Artist | _OverlayKey], int]] = []
    if len(used) > 1:
        rows = max(rows, *(len(group) for group in used))
        padded: list[Artist | _OverlayKey] = []
        for group in used:
            padded.extend(group)
            padded.extend(
                # An invisible formula gives the padding row the height of a row with a
                # subscript, so both legend columns keep the same height.
                Line2D([], [], linestyle="none", label=r"$\phantom{f_{1}}$")
                for _ in range(rows - len(group))
            )
        layouts.append((padded, len(used)))
    layouts.extend((flat, columns) for columns in range(len(flat), 0, -1))
    legend = None
    for handles, columns in layouts:
        if legend is not None:
            legend.remove()
        legend = figure.legend(
            handles=handles,
            labels=[str(handle.get_label()) for handle in handles],
            handler_map={
                _OverlayKey: HandlerTuple(ndivide=1),
                _PairKey: HandlerTuple(ndivide=None),
            },
            loc="outside upper center",
            ncols=columns,
            frameon=False,
            borderpad=0.1,
            title=title or None,
            title_fontproperties={"size": text_size("figure_title")},
        )
        # Without a renderer argument, the legend measures itself with the figure's own
        # renderer, which every backend provides (also vector backends such as PDF).
        if legend.get_window_extent().width <= 0.97 * figure.bbox.width:
            break
    if legend is not None and rows > 0:
        # The chosen layout is placed again at the top, outside the layout, with a fixed
        # reserved band below the figure top.
        # The loop leaves the chosen entries and column count in its variables.
        legend.remove()
        legend = figure.legend(
            handles=handles,
            labels=[str(handle.get_label()) for handle in handles],
            handler_map={
                _OverlayKey: HandlerTuple(ndivide=1),
                _PairKey: HandlerTuple(ndivide=None),
            },
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            bbox_transform=figure.transFigure,
            ncols=columns,
            frameon=False,
            borderpad=0.1,
            title=title or None,
            title_fontproperties={"size": text_size("figure_title")},
        )
        legend.set_in_layout(False)
        drawn = legend.get_window_extent().height / figure.dpi
        _LEGEND_RESERVE[figure] = max(0.24 * rows + 0.12, drawn + 0.06)
        _keep_off_edges(figure)
    if legend is not None:
        if opaque_scatter_keys:
            _opaque_scatter_keys(legend)
        # Each line of a two-line title is centered, as the title itself.
        legend.get_title().set_multialignment("center")


def _opaque_scatter_keys(legend: Legend) -> None:
    """Draw the scatter keys of ``legend`` opaque and at least 24 square points in area."""
    for key in legend.legend_handles:
        if isinstance(key, PathCollection):
            key.set_alpha(1.0)
            key.set_sizes([max(float(np.max(key.get_sizes(), initial=0.0)), 24.0)])


def plot_data_scatter_full(
    design_samples: ArrayLike,
    measures: ArrayLike,
    *,
    full_grid: bool = False,
    pairs: str = "all",
    design_variable_names: Sequence[str] | None = None,
    measure_names: Sequence[str] | None = None,
    scatter_options: dict[str, object] | None = None,
) -> Figure:
    """Plot every design-variable and measure pair of a data set in a compact scatter matrix.

    Parameters
    ----------
    design_samples, measures : array_like
        Real numeric vectors or sample-major (one row per sample) matrices with equal row
        counts. A vector is one column. NaN and infinite values reach Matplotlib unchanged.
    full_grid : bool, default=False
        False draws the lower triangle: each pair once, with the column of the grid on the
        horizontal axis. True also draws the mirrored upper triangle. Used only with
        ``pairs="all"``.
    pairs : {"all", "measure_variable"}, default="all"
        ``"all"`` plots every pair of data columns and a histogram of each column on the
        diagonal. ``"measure_variable"`` plots only each measure against each design variable,
        one row per measure and one column per design variable: the pairs that a surrogate
        learns, in a smaller figure, for example for one column of a paper.
    design_variable_names, measure_names : sequence of str or None, default=None
        Display names, one per column. None selects ``$x_{1}$``, ``$x_{2}$``, ... and
        ``$f_{1}$``, ``$f_{2}$``, ...
    scatter_options : dict or None, default=None
        Properties that override the default marker size, color, and opacity of every
        :meth:`Axes.scatter` call.

    Returns
    -------
    matplotlib.figure.Figure
        New figure. ``figure.axes`` holds one axes per drawn grid cell, in row-major grid
        order; unused grid cells hold no axes. With ``pairs="all"``, the diagonal cells hold
        the histograms (sample count against value, on one count scale marked at the right
        of the first histogram, or of the last one with ``full_grid``), and the panels of one
        grid column share the horizontal axis. Only the bottom row and the left column
        carry labels. A note states the sample, design-variable, and measure counts. The
        figure grows with the grid, so many columns stay readable.
        An omission note below the panels counts the samples that a panel leaves out
        (:func:`~designoptpy.core.plotting.figures.set_omission_note`).

    Raises
    ------
    ValueError
        If the data are not real numeric vectors or matrices, the row counts differ, a name
        sequence has the wrong length, or ``pairs`` is not a listed value.
    """

    designs = _matrix(design_samples, "design_samples")
    outputs = _matrix(measures, "measures")
    if designs.shape[0] != outputs.shape[0]:
        raise ValueError("design samples and measures must have matching rows")
    x_names = _names(design_variable_names, designs.shape[1], "x", "design variable")
    y_names = _names(measure_names, outputs.shape[1], "f", "measure")
    pairs = parse_choice(pairs, ("all", "measure_variable"), name="pairs")
    if pairs == "measure_variable":
        return _measure_variable_matrix(designs, outputs, x_names, y_names, scatter_options)
    data = np.column_stack((designs, outputs))
    names = (*x_names, *y_names)
    size = data.shape[1]
    # Each drawn cell as (grid row, grid column): the diagonal and the lower triangle, and with
    # the full grid also the upper triangle. Row i shows column i on the vertical axis.
    cells = [
        (row, column) for row in range(size) for column in range(size) if full_grid or column <= row
    ]
    area, alpha = _point_style(data.shape[0])
    # Without an edge, overlapping markers add up to a darker tone, so dense panels read as
    # density.
    options = _with_defaults(
        {"s": area, "alpha": alpha, "color": _PREDICTION_COLOR, "edgecolors": "none"},
        scatter_options or {},
    )
    # A narrow empty track separates the design-variable block from the measure block: the
    # grid row and the grid column where the first measure begins.
    variable_count = designs.shape[1]
    split = 0 < variable_count < size
    # The square grid takes the full print width.
    side = COLUMN_LAYOUTS["full"].width
    with plt.rc_context(cast(Any, figure_style())):
        figure = plt.figure(figsize=(side, side))
        try:
            ratios = [1.0] * size
            if split:
                ratios.insert(variable_count, _BLOCK_GAP)
            grid = figure.add_gridspec(
                len(ratios), len(ratios), height_ratios=ratios, width_ratios=ratios
            )
            column_axes: dict[int, Axes] = {}
            row_axes: dict[int, Axes] = {}
            histograms: list[Axes] = []
            # Largest count of any histogram bin.
            peak = 0.0
            for row, column in cells:
                place = grid[
                    row + int(split and row >= variable_count),
                    column + int(split and column >= variable_count),
                ]
                diagonal = row == column
                axis = figure.add_subplot(
                    place,
                    sharex=column_axes.get(column),
                    # A histogram has its own count axis.
                    sharey=None if diagonal else row_axes.get(row),
                )
                column_axes.setdefault(column, axis)
                if not diagonal:
                    row_axes.setdefault(row, axis)
                if diagonal:
                    values = data[:, column]
                    counts, _, _ = axis.hist(
                        values[np.isfinite(values)],
                        bins="auto",
                        color=to_rgba(_PREDICTION_COLOR, 0.45),
                        edgecolor=darker_color(_PREDICTION_COLOR),
                        linewidth=0.6,
                    )
                    histograms.append(axis)
                    peak = max(peak, float(np.max(counts, initial=0.0)))
                    axis.yaxis.set_major_locator(NullLocator())
                    axis.spines["left"].set_visible(False)
                else:
                    if (column < variable_count) != (row < variable_count):
                        # A light tint marks the panels of a measure against a design variable.
                        axis.set_facecolor(_RESPONSE_PANEL_COLOR)
                    axis.scatter(data[:, column], data[:, row], **options)
                    axis.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=_TICK_STEPS))
                # Three target intervals keep the labels of narrow panels apart: the locator takes
                # the smallest round step of at least a third of the range, and a smaller step
                # only when fewer than two ticks fit (the Matplotlib minimum). A minimum of three
                # would need a step of 10 on 250 to 290, and five labels run together there.
                axis.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=_TICK_STEPS))
                axis.tick_params(labelsize=text_size("tick"))
                bottom = row == size - 1
                left = column == 0 and not diagonal
                axis.tick_params(labelbottom=bottom, labelleft=left)
                if bottom:
                    axis.set_xlabel(names[column])
                if column == 0 and row > 0:
                    axis.set_ylabel(names[row])
                if diagonal and row == 0 and full_grid:
                    axis.set_ylabel(names[0])
            # Every column has the same samples, so one count scale serves all histograms.
            # It is marked once, at the right of a histogram with no panel to its right: the
            # first one in the lower triangle, the last one in the full grid.
            for axis in histograms:
                axis.set_ylim(0.0, 1.05 * max(peak, 1.0))
            if histograms:
                scale_axis = histograms[-1 if full_grid else 0]
                scale_axis.yaxis.set_major_locator(FixedLocator([0.0, peak]))
                scale_axis.yaxis.set_major_formatter(FuncFormatter(_general_math_tick))
                scale_axis.yaxis.tick_right()
                scale_axis.tick_params(axis="y", labelright=True, labelleft=False)
            marked = "last" if full_grid else "first"
            note = (
                f"{_count(data.shape[0], 'sample')}, "
                f"{_count(designs.shape[1], 'design variable')}, "
                f"{_count(outputs.shape[1], 'measure')}\n"
                "diagonal: histogram of each column on one count scale\n"
                f"(0 to {int(peak)} samples, marked on the {marked} histogram)\n"
                "tinted: measure against design variable"
            )
            # A sample with a nonfinite value is missing from at least one panel.
            samples = [ItemCount.of("samples", ~np.isfinite(data).all(axis=1), shared=True)]
            if full_grid or size < 3:
                set_omission_note(figure, samples, footer=note)
            else:
                set_omission_note(figure, samples)
                # The empty upper triangle holds the note, next to the matrix.
                figure.text(
                    0.97,
                    0.97,
                    note,
                    ha="right",
                    va="top",
                    color=NEUTRAL_COLOR,
                    fontsize=text_size("note"),
                )
            figure.align_ylabels()
            _keep_off_edges(figure)
            return figure
        except BaseException:
            plt.close(figure)
            raise


def _measure_variable_matrix(
    designs: np.ndarray,
    outputs: np.ndarray,
    x_names: tuple[str, ...],
    y_names: tuple[str, ...],
    scatter_options: dict[str, object] | None,
) -> Figure:
    """Plot each measure against each design variable, one row per measure.

    Parameters
    ----------
    designs, outputs : ndarray
        Sample-major design and measure matrices with equal row counts.
    x_names, y_names : tuple of str
        Display names of the design variables and the measures.
    scatter_options : dict or None
        Caller properties of every :meth:`Axes.scatter` call.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with one axes per measure and design variable, in row-major order. The panels
        of a row share the vertical axis and those of a column the horizontal axis; only the
        left column and the bottom row carry labels. A line under the panels states the
        sample, design-variable, and measure counts.
    """
    rows, columns = outputs.shape[1], designs.shape[1]
    area, alpha = _point_style(designs.shape[0])
    options = _with_defaults(
        {"s": area, "alpha": alpha, "color": _PREDICTION_COLOR}, scatter_options or {}
    )
    # The columns share the full print width; the panels are about square, and the figure is
    # at most sqrt(2) widths high.
    width = COLUMN_LAYOUTS["full"].width
    panel = (width - 1.2) / columns
    figure_size = nearest_shape_size(width, min(max(3.6, 1.4 + panel * rows), ISO_RATIO * width))
    with plt.rc_context(cast(Any, figure_style())):
        figure, axes = plt.subplots(
            rows, columns, squeeze=False, sharex="col", sharey="row", figsize=figure_size
        )
        try:
            for row in range(rows):
                for column in range(columns):
                    axis = axes[row, column]
                    axis.scatter(designs[:, column], outputs[:, row], **options)
                    axis.xaxis.set_major_locator(
                        MaxNLocator(nbins=3, steps=_TICK_STEPS, min_n_ticks=3)
                    )
                    axis.yaxis.set_major_locator(
                        MaxNLocator(nbins=3, steps=_TICK_STEPS, min_n_ticks=3)
                    )
                    if row == rows - 1:
                        axis.set_xlabel(x_names[column])
                    if column == 0:
                        axis.set_ylabel(y_names[row])
            # A sample with a nonfinite value is missing from at least one panel.
            missing = ~(np.isfinite(designs).all(axis=1) & np.isfinite(outputs).all(axis=1))
            set_omission_note(
                figure,
                [ItemCount.of("samples", missing, shared=rows * columns > 1)],
                footer=f"{_count(designs.shape[0], 'sample')}, "
                f"{_count(columns, 'design variable')}, {_count(rows, 'measure')}",
            )
            figure.align_ylabels()
            _keep_off_edges(figure)
            return figure
        except BaseException:
            plt.close(figure)
            raise


def plot_cross_validation_predictions(
    result: CrossValidationResult,
    *,
    measure_names: Sequence[str] | None = None,
    show_reference_line: bool = True,
    show_metrics: bool = True,
    show_residuals: bool = False,
    panels: CrossValidationPanels = "pooled",
    max_columns: int = 3,
    scatter_options: dict[str, object] | None = None,
    reference_line_options: dict[str, object] | None = None,
) -> Figure:
    """Plot held-out predictions against observations for every measure.

    The module docstring explains how to read the panels.

    Parameters
    ----------
    result : CrossValidationResult
        Validation record with aligned observations and held-out predictions.
    measure_names : sequence of str or None, default=None
        Display names, one per measure. None selects ``$f_{1}$``, ``$f_{2}$``, ...
    show_reference_line : bool, default=True
        True draws the dotted identity line over the finite observed and predicted values of
        each measure, and the zero line of the residual panels.
    show_metrics : bool, default=True
        True writes the out-of-fold coefficient of determination (:math:`R^2`) and the root
        mean squared error (RMSE) above each panel, so the text covers no point. These are the
        values that :func:`~designoptpy.surrogate.validation.cross_validate` computed, with
        any diagnostic weights of that call: ``result.metrics``, or with
        ``panels="per-fold"`` the record of the panel's fold in ``result.fold_metrics``. A
        pooled title starts with the measure name. With ``panels="per-fold"``, a line under
        the panels also gives the pooled metrics of every measure, the reference for the fold
        spread. A line under the panels defines RMSE. A metric that is not finite reads
        "unavailable".
    show_residuals : bool, default=False
        True adds a residual panel below each panel: predicted minus observed, against the
        observed value, on the same horizontal axis. Its vertical range is symmetric about
        zero. It is 0.8 times as high as wide, or higher, up to square, when the figure has
        spare height.
    panels : {"pooled", "per-fold"}, default="pooled"
        ``"pooled"`` draws one panel per measure with the held-out rows of all folds.
        ``"per-fold"`` draws one panel per measure and fold, with the rows whose
        ``result.fold_index`` equals that fold. The folds are the sorted distinct values of
        ``result.fold_index``, and a panel title starts with ``"fold <k + 1>"`` for the
        zero-based fold ``k``. All panels of one measure share one range, so the folds compare
        directly. Cost: the figure holds the measure count times the fold count of panels,
        and twice that with ``show_residuals``.
    max_columns : int, default=3
        Largest number of panels per figure row, at least one. The panels of a row share the
        full print width, so more columns give smaller panels. One gives a single column, for
        example for one column of a paper. With ``panels="per-fold"``, each measure starts a
        new row.
    scatter_options : dict or None, default=None
        Properties that override the default style of the prediction points in every panel.
    reference_line_options : dict or None, default=None
        Properties that override the default style of the identity line.

    Returns
    -------
    matplotlib.figure.Figure
        New figure with one panel per measure (``"pooled"``) or per measure and fold
        (``"per-fold"``, ordered by measure, then by fold), and a legend above them that
        states the sample and fold counts. With ``show_residuals``, each panel is followed in
        ``figure.axes`` by its residual axes.
        An omission note below the panels counts the held-out predictions that a panel leaves out
        (:func:`~designoptpy.core.plotting.figures.set_omission_note`).

    Raises
    ------
    ValueError
        If the result arrays are not real numeric data, ``measure_names`` has the wrong
        length, ``max_columns`` is below one, or ``panels`` is not a listed value. With
        ``panels="per-fold"``: if the result has no held-out row, or, with ``show_metrics``,
        if ``result.fold_metrics`` does not hold one record per fold (its length must be the
        largest fold index plus one).
    TypeError
        If ``max_columns`` is not an integer.
    """

    truth = _matrix(result.true_measures, "true_measures")
    predictions = _matrix(result.predictions, "predictions")
    count = truth.shape[1]
    names = _names(measure_names, count, "f", "measure")
    column_limit = validate_integer(max_columns, "max_columns", minimum=1)
    panels = parse_choice(panels, ("pooled", "per-fold"), name="panels")
    fold_index = np.asarray(result.fold_index).reshape(-1)
    folds = np.unique(fold_index)
    per_fold = panels == "per-fold"
    if per_fold:
        if folds.size == 0:
            raise ValueError("per-fold panels need at least one held-out row")
        # The fold metrics are indexed by the zero-based fold.
        if show_metrics and len(result.fold_metrics) != int(folds[-1]) + 1:
            raise ValueError("fold_metrics must hold one record per fold")
    # Grid cells of each panel: (measure, held-out rows, fold or None, grid row, grid
    # column, labels the vertical axis, labels the horizontal axis). The pooled layout has
    # one panel per measure. The per-fold layout fills one block of rows per measure,
    # with at most max_columns folds per row; the panels on the left edge label the
    # vertical axis, and the lowest panel of each block column the horizontal axis.
    cells: list[tuple[int, np.ndarray, int | None, int, int, bool, bool]] = []
    if per_fold:
        columns = min(folds.size, column_limit)
        block_rows = -(-folds.size // columns)
        rows = count * block_rows
        for index in range(count):
            for position, fold in enumerate(folds):
                row, column = divmod(position, columns)
                cells.append(
                    (
                        index,
                        fold_index == fold,
                        int(fold),
                        index * block_rows + row,
                        column,
                        column == 0,
                        position + columns >= folds.size,
                    )
                )
    else:
        columns = min(count, column_limit)
        rows = -(-count // columns)
        everything = np.ones(truth.shape[0], dtype=bool)
        for index in range(count):
            row, column = divmod(index, columns)
            cells.append((index, everything, None, row, column, True, True))
    # With residuals, every panel takes a tall cell for the comparison and a short cell
    # below it for the residuals.
    cells_per_measure = 2 if show_residuals else 1
    # The panels share the full print width. A panel narrower than 2.5 inches is narrow: its
    # title breaks after the fold metrics.
    width = COLUMN_LAYOUTS["full"].width
    panel_width = (width - 0.6) / columns
    narrow = panel_width < 2.5
    # A residual panel is 0.8 times as high as wide: high enough to show a trend, and two
    # measures with residual panels then fill a square figure without a wide gap.
    residual_height = _RESIDUAL_ASPECT * (panel_width - 0.9) + 0.6 if show_residuals else 0.0
    panel_height = panel_width * (1.0 if narrow else 2.8 / 2.9) + residual_height
    # The grid takes the nearest figure shape, at most sqrt(2) widths high; the panels scale to
    # fill it. A grid of many rows would squeeze its panels flat under that cap, so each row
    # keeps at least 2.2 inches for a comparison panel with its title and tick labels, and 1.0
    # more for a residual panel. The figure then takes a taller shape (see nearest_shape_size).
    # The square panels cannot use height that the width denies them; _fit_height_to_content
    # removes it at the end.
    minimum_height = 0.7 + (2.2 + (1.0 if show_residuals else 0.0)) * rows
    figure_size = (
        nearest_shape_size(5.0, 5.4 + residual_height)
        if count == 1 and not per_fold
        else nearest_shape_size(
            width,
            min(0.7 + panel_height * rows, ISO_RATIO * width),
            minimum_height=minimum_height,
        )
    )
    # About one tick interval per 0.6 inch of panel side, from three to seven, so a wide
    # single panel gets finer ticks than a narrow one in a row of three.
    panel_side = figure_size[0] / columns - 0.9
    tick_intervals = int(min(7, max(3, round(panel_side / 0.6))))
    area, alpha = _point_style(truth.shape[0])
    sample_note = f"{_count(truth.shape[0], 'sample')}, {_count(folds.size, 'fold')}"
    point_options = _with_defaults(
        {
            "s": area,
            "alpha": alpha,
            "color": _PREDICTION_COLOR,
            "label": f"held-out prediction ({sample_note})",
            "zorder": 2,
        },
        scatter_options or {},
    )
    line_options: dict[str, object] = {
        "color": NEUTRAL_COLOR,
        "linestyle": ":",
        "linewidth": 1.4,
        "label": "predicted = observed",
        "zorder": 1,
    }
    line_options.update(reference_line_options or {})
    with plt.rc_context(cast(Any, figure_style())):
        figure = plt.figure(figsize=figure_size)
        try:
            grid = figure.add_gridspec(
                rows * cells_per_measure,
                columns,
                height_ratios=[1.0, _RESIDUAL_ASPECT] * rows if show_residuals else None,
            )
            handles: list[Artist] = []
            for index, rows_shown, fold, row, column, left, bottom in cells:
                name = names[index]
                first_panel = not handles
                axis = figure.add_subplot(grid[row * cells_per_measure, column])
                residual_axis = (
                    figure.add_subplot(grid[2 * row + 1, column], sharex=axis)
                    if show_residuals
                    else None
                )
                if residual_axis is not None:
                    # The two panels of a stack touch their shared edge; spare height goes
                    # above and below the stack, not between its panels.
                    axis.set_anchor("S")
                    residual_axis.set_anchor("N")
                points = axis.scatter(
                    truth[rows_shown, index], predictions[rows_shown, index], **point_options
                )
                if first_panel:
                    handles.append(points)
                # The range spans every held-out row of the measure, so all folds of one
                # measure share it.
                finite = np.concatenate((truth[:, index], predictions[:, index]))
                finite = finite[np.isfinite(finite)]
                if finite.size:
                    low, high = float(np.min(finite)), float(np.max(finite))
                    pad = 0.05 * (high - low) or 0.05 * max(abs(low), 1.0)
                    if show_reference_line:
                        (line,) = axis.plot(
                            (low - pad, high + pad),
                            (low - pad, high + pad),
                            **cast(dict[str, Any], line_options),
                        )
                        if first_panel:
                            handles.append(line)
                    axis.set_xlim(low - pad, high + pad)
                    axis.set_ylim(low - pad, high + pad)
                # A square box with equal limits gives both axes the same scale, and the
                # residual panel below keeps the same width.
                axis.set_box_aspect(1.0)
                # At least three ticks keep a wide range from showing only two. A step of 4
                # gives such a range three ticks, such as 0, 4, 8, where steps of 2 would
                # crowd six labels into a narrow panel.
                steps = [1.0, 2.0, 4.0, 5.0, 10.0]
                axis.xaxis.set_major_locator(
                    MaxNLocator(nbins=tick_intervals, steps=steps, min_n_ticks=3)
                )
                axis.yaxis.set_major_locator(
                    MaxNLocator(nbins=tick_intervals, steps=steps, min_n_ticks=3)
                )
                # The metrics sit above the panel, so they never cover a point: the pooled
                # metrics, or those of the panel's own fold.
                title = "" if fold is None else f"fold {fold + 1}"
                if show_metrics:
                    metrics = result.metrics if fold is None else result.fold_metrics[fold]
                    fit = _fit_text(float(metrics.r_squared[index]), float(metrics.rmse[index]))
                    if narrow:
                        # A narrow panel takes the RMSE on a second title line.
                        fit = fit.replace(", ", "\n")
                    # A pooled title starts with the measure, so each column is named at
                    # its top.
                    title = f"{name}: {fit}" if fold is None else f"{title}: {fit}"
                if title:
                    text = axis.set_title(
                        title, fontsize=text_size("panel_title"), color=NEUTRAL_COLOR
                    )
                    # A long fit such as R^2 = 1 - 9.18e-4 would run into the next panel's title,
                    # so the fold or measure then takes a line of its own.
                    if narrow and text.get_window_extent().width / figure.dpi > 0.9 * panel_width:
                        text.set_text(title.replace(": ", "\n", 1))
                if left:
                    axis.set_ylabel(f"predicted {name}")
                if residual_axis is None:
                    if bottom:
                        axis.set_xlabel(f"observed {name}")
                    continue
                axis.tick_params(labelbottom=False)
                error = predictions[rows_shown, index] - truth[rows_shown, index]
                residual_axis.scatter(
                    truth[rows_shown, index], error, **{**point_options, "label": "_nolegend_"}
                )
                if show_reference_line:
                    residual_axis.axhline(
                        0.0,
                        **cast(
                            dict[str, Any],
                            {
                                key: value
                                for key, value in line_options.items()
                                if key not in {"label", "scalex", "scaley"}
                            },
                        ),
                    )
                # One symmetric range from all errors of the measure, shared by its folds.
                measure_error = predictions[:, index] - truth[:, index]
                finite_error = np.abs(measure_error[np.isfinite(measure_error)])
                reach = 1.1 * float(np.max(finite_error, initial=0.0)) or 1.0
                residual_axis.set_ylim(-reach, reach)
                residual_axis.set_box_aspect(_RESIDUAL_ASPECT)
                residual_axis.yaxis.set_major_locator(
                    MaxNLocator(nbins=3, steps=_TICK_STEPS, symmetric=True)
                )
                if bottom:
                    residual_axis.set_xlabel(f"observed {name}")
                if left:
                    residual_axis.set_ylabel(f"error in {name}")
            if handles:
                _figure_legend(figure, handles, opaque_scatter_keys=False)
            footer = []
            if per_fold and show_metrics:
                # The pooled metrics of every measure, under the panels: the reference for
                # the spread of the fold metrics.
                footer.append(
                    "all folds pooled: "
                    + "; ".join(
                        f"{names[index]}: "
                        + _fit_text(
                            float(result.metrics.r_squared[index]),
                            float(result.metrics.rmse[index]),
                        )
                        for index in range(count)
                    )
                )
            if show_metrics:
                # The panel titles use the abbreviation; it is defined once, under the panels.
                footer.append("RMSE: root-mean-square error")
            if show_residuals:
                # The residual panels share one definition, stated once under the panels.
                footer.append("error = held-out prediction $-$ observation")
            # One held-out prediction per sample and measure; a panel and its residual panel
            # omit it when the prediction or the observation is not finite.
            missing = ~(np.isfinite(truth) & np.isfinite(predictions))
            set_omission_note(
                figure,
                [ItemCount.of("held-out predictions", missing, shared=show_residuals)],
                footer="\n".join(footer),
            )
            figure.align_ylabels()
            _keep_off_edges(figure)
            if show_residuals:
                # The square panels fill their width, so spare height goes to the residual
                # panels, up to square ones.
                residual_axes = figure.axes[1::2]
                spare = _content_excess(figure) / rows
                width = residual_axes[0].get_position().width * figure.get_figwidth()
                aspect = min(1.0, _RESIDUAL_ASPECT + 0.9 * spare / width)
                for residual_axis in residual_axes:
                    residual_axis.set_box_aspect(aspect)
                grid.set_height_ratios([1.0, aspect] * rows)
            _fit_height_to_content(figure)
            return figure
        except BaseException:
            plt.close(figure)
            raise


def plot_surrogate_sections(
    model: SurrogateModel,
    *,
    interpolation_points: int = 100,
    design_variable_names: Sequence[str] | None = None,
    measure_names: Sequence[str] | None = None,
    line_options: dict[str, object] | None = None,
    show_uncertainty: bool = True,
    variable_indices: Sequence[int] | None = None,
    measure_indices: Sequence[int] | None = None,
) -> Figure:
    """Plot one-variable sections of a fitted model through the training centroid.

    Each panel shows the predicted section of one measure along one design variable, the
    optional uncertainty band, and the training data projected onto that variable. The module
    docstring explains how to read sections and their bands.

    Parameters
    ----------
    model : SurrogateModel
        Fitted model that retains its sample-major training designs and measures.
    interpolation_points : int, default=100
        Number of points of each section, at least two.
    design_variable_names, measure_names : sequence of str or None, default=None
        Display names, one per design or measure column, also for unselected columns. None
        selects ``$x_{1}$``, ... and ``$f_{1}$``, ...
    line_options : dict or None, default=None
        Properties that override the default style of the prediction lines.
    show_uncertainty : bool, default=True
        True shades the band of two predicted standard deviations around each section when
        the model's ``predict`` returns standard deviations. False draws the mean only, with
        the cheaper mean-only prediction where the model provides one.
    variable_indices, measure_indices : sequence of int or None, default=None
        Zero-based design-variable and measure columns to plot. None plots every column. The
        panels follow the column order, whatever the order of the selection. Unselected
        design variables stay at the training centroid.

    Returns
    -------
    matplotlib.figure.Figure
        New figure with one axes per selected measure and design variable (one row per
        measure, one column per design variable) and a legend above them. Panels of one row
        share the vertical axis and panels of one column the horizontal axis. With a band,
        the figure states the largest band half-width per measure and the uncertainty kind,
        so a band too narrow to see is not mistaken for a missing one. It also names each
        measure whose band is narrower than 2 % of the axis range.

    Raises
    ------
    RuntimeError
        If the model has not retained fitted design and measure data.
    ValueError
        If ``interpolation_points`` is below two or Boolean, a name sequence has the wrong
        length, or a selection is empty or holds an index outside the columns.
    TypeError
        If a selected index is not an integer.
    """

    if isinstance(interpolation_points, bool) or interpolation_points < 2:
        raise ValueError("interpolation_points must be an integer of at least two")
    if model.design_samples is None or model.measures is None:
        raise RuntimeError("the surrogate has not been fitted")
    designs = model.design_samples
    measures = model.measures
    x_names = _names(design_variable_names, designs.shape[1], "x", "design variable")
    y_names = _names(measure_names, measures.shape[1], "f", "measure")
    chosen_variables = _selection(variable_indices, designs.shape[1], "variable_indices")
    chosen_measures = _selection(measure_indices, measures.shape[1], "measure_indices")
    rows, columns = len(chosen_measures), len(chosen_variables)
    # With one design variable, the training points are the data themselves, not
    # projections of designs whose other coordinates differ from the centroid.
    projected = designs.shape[1] > 1
    single = rows == 1 and columns == 1
    # The columns share the full print width; a panel is 0.9 times as high as wide, and the
    # figure is at most sqrt(2) widths high.
    width = COLUMN_LAYOUTS["full"].width
    panel = (width - 1.2) / columns
    figure_size = nearest_shape_size(
        width,
        4.8 if single else min(max(4.8, 1.4 + 0.9 * panel * rows), ISO_RATIO * width),
    )
    options: dict[str, object] = {"linewidth": 1.8, "color": _PREDICTION_COLOR, "zorder": 3}
    options.update(line_options or {})
    area, alpha = _point_style(designs.shape[0])
    if not projected:
        # The points are the training data themselves, so they are drawn opaque.
        area, alpha = max(area, 16.0), 0.9
    else:
        # Projected points are context, not data on the section: they stay quieter than
        # the section line.
        alpha *= 0.7
    with plt.rc_context(cast(Any, figure_style())):
        figure, axes = plt.subplots(
            rows, columns, squeeze=False, sharex="col", sharey="row", figsize=figure_size
        )
        try:
            center = np.mean(designs, axis=0)
            handles: list[Artist] = []
            # Largest band half-width per measure, and the legend entry of the band.
            widest: dict[int, float] = {}
            bands: dict[int, list[Artist]] = {}
            band_handle: Artist | None = None
            kind = ""
            for column, variable_index in enumerate(chosen_variables):
                coordinate = np.linspace(
                    np.min(designs[:, variable_index]),
                    np.max(designs[:, variable_index]),
                    interpolation_points,
                )
                query = np.broadcast_to(center, (interpolation_points, center.size)).copy()
                query[:, variable_index] = coordinate
                prediction = (
                    model.predict(query) if show_uncertainty else _mean_prediction(model, query)
                )
                mean = np.asarray(prediction.mean, dtype=float).reshape(interpolation_points, -1)
                deviation = (
                    None
                    if prediction.standard_deviation is None
                    else np.asarray(prediction.standard_deviation, dtype=float).reshape(
                        interpolation_points, -1
                    )
                )
                for row, measure_index in enumerate(chosen_measures):
                    axis = axes[row, column]
                    first = row == 0 and column == 0
                    if deviation is not None and show_uncertainty:
                        kind = {
                            "response": "includes observation noise",
                            "latent": "excludes observation noise",
                        }.get(str(prediction.uncertainty_kind), "")
                        half_width = 2.0 * deviation[:, measure_index]
                        widest[measure_index] = max(
                            widest.get(measure_index, 0.0), float(np.max(half_width))
                        )
                        # Thin edge lines keep a narrow band visible.
                        band = axis.fill_between(
                            coordinate,
                            mean[:, measure_index] - half_width,
                            mean[:, measure_index] + half_width,
                            facecolor=(*to_rgba(_PREDICTION_COLOR)[:3], 0.2),
                            edgecolor=(*to_rgba(_PREDICTION_COLOR)[:3], 0.6),
                            linewidth=0.6,
                            zorder=1,
                            # One panel names the kind in its title note; more panels in
                            # the legend, which then has the width of a larger figure.
                            label=("prediction $\\pm 2$ standard deviations")
                            if first
                            else "_nolegend_",
                        )
                        bands.setdefault(measure_index, []).append(band)
                        if first:
                            handles.append(band)
                            band_handle = band
                    line_label = (
                        "prediction"
                        if not projected
                        else "prediction, other variables at the training mean"
                    )
                    (line,) = axis.plot(
                        coordinate,
                        mean[:, measure_index],
                        **{
                            "label": line_label if first else "_nolegend_",
                            **cast(dict[str, Any], options),
                        },
                    )
                    points = axis.scatter(
                        designs[:, variable_index],
                        measures[:, measure_index],
                        s=area,
                        alpha=alpha,
                        color=NEUTRAL_COLOR,
                        edgecolors="none",
                        zorder=2,
                        label=(
                            "training data"
                            if not projected
                            else "training data (other variables vary)"
                        )
                        if first
                        else "_nolegend_",
                    )
                    if first:
                        handles[:0] = [line]
                        handles.append(points)
                    axis.xaxis.set_major_locator(
                        MaxNLocator(nbins=3 if columns > 3 else 5, steps=_TICK_STEPS)
                    )
                    # At most four intervals per row, so rows with a small range do not get
                    # denser ticks than the others.
                    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=_TICK_STEPS))
                    if row == rows - 1:
                        axis.set_xlabel(x_names[variable_index])
                    if column == 0:
                        axis.set_ylabel(y_names[measure_index])
            # A band whose full width is below 2 % of its row's vertical range is very narrow
            # at this scale: its edge lines would look like a doubled prediction line, so
            # they are removed, and a note line names the measure. The test uses data
            # units, not the rendered line width. It compares halves: the half-width with
            # 2 % of half the span. The ends are halved before the subtraction, so the span
            # of finite ends cannot overflow to infinity and mark a wide band as narrow.
            narrow: set[int] = set()
            for row, measure_index in enumerate(chosen_measures):
                low, high = axes[row, 0].get_ylim()
                if widest.get(measure_index, 0.0) < 0.02 * (0.5 * high - 0.5 * low):
                    narrow.add(measure_index)
                    for item in bands.get(measure_index, []):
                        cast(PolyCollection, item).set_edgecolor("none")

            # A second note line names the measures whose band is very narrow at this scale.
            thin = (
                "\nband narrower than 2 % of the axis range, hardly visible: "
                + ", ".join(y_names[index] for index in chosen_measures if index in narrow)
                if narrow
                else ""
            )
            if band_handle is not None and single:
                # One panel: a note under the legend states how wide the band gets, so a
                # band too narrow to see still reads as computed, not as missing.
                axes[0, 0].set_title(
                    f"maximum band half-width: {_number(widest[chosen_measures[0]])} "
                    f"({y_names[chosen_measures[0]]})" + (f"; band {kind}" if kind else "") + thin,
                    fontsize=text_size("note"),
                    color=NEUTRAL_COLOR,
                )
            elif band_handle is not None:
                # Several panels: one line under the panels states the largest band
                # half-width of each measure, for the same reason.
                figure.supxlabel(
                    "maximum band half-width: "
                    + ", ".join(
                        f"{_number(widest[index])} ({y_names[index]})" for index in chosen_measures
                    )
                    + (f"; band {kind}" if kind else "")
                    + thin,
                    fontsize=text_size("note"),
                    color=NEUTRAL_COLOR,
                    linespacing=NOTE_LINE_SPACING,
                )
            _figure_legend(figure, handles, opaque_scatter_keys=False)
            figure.align_ylabels()
            _keep_off_edges(figure)
            return figure
        except BaseException:
            plt.close(figure)
            raise


def _first_color(
    style: dict[str, object], keys: tuple[str, ...]
) -> tuple[float, float, float, float] | None:
    """Return the first face color of a surface style as RGBA, or None for no visible face.

    Parameters
    ----------
    style : dict
        Matplotlib properties of a surface collection.
    keys : tuple of str
        Property names that can hold the face color, aliases included, in order of precedence.

    Returns
    -------
    tuple of float or None
        Red, green, blue, and opacity of the first color; a sequence of colors gives its first
        entry. None when the style has no face color, or it is None, ``"none"``, or an empty
        sequence.
    """
    value = next((style[key] for key in keys if key in style), None)
    if value is None:
        return None
    colors = to_rgba_array(cast(Any, value))
    if colors.shape[0] == 0:
        return None
    return (float(colors[0, 0]), float(colors[0, 1]), float(colors[0, 2]), float(colors[0, 3]))


def _contour_key(style: dict[str, object], label: str) -> LineCollection:
    """Return a legend key that draws like a contour line of a contour style.

    Parameters
    ----------
    style : dict
        Matplotlib properties of a contour set.
    label : str
        Legend text.

    Returns
    -------
    matplotlib.collections.LineCollection
        Empty line collection with the color, line style, and line width of the style, parsed
        as a contour set parses them: sequences, arrays, ``"none"``, and the aliases ``color``,
        ``linestyle``, ``ls``, and ``linewidth``. A missing color gives the neutral dark grey.
    """
    colors = next((style[key] for key in ("colors", "color") if key in style), None)
    if colors is None:
        colors = NEUTRAL_COLOR
    styles = next(
        (style[key] for key in ("linestyles", "linestyle", "ls") if key in style), "solid"
    )
    widths = next((style[key] for key in ("linewidths", "linewidth", "lw") if key in style), 1.8)
    # A contour set reads a tuple of names as one style per level; a line collection would
    # read a tuple as one dash pattern, so the names become a list.
    if isinstance(styles, (tuple, np.ndarray)) and len(styles) and isinstance(styles[0], str):
        styles = list(styles)
    # Invisible lines ("none") still need one color for the legend key: full transparency.
    rgba = to_rgba_array(cast(Any, colors))
    return LineCollection(
        [],
        colors=rgba if rgba.shape[0] else np.zeros((1, 4)),
        linestyles=cast(Any, styles),
        linewidths=cast(Any, widths),
        label=label,
    )


def _relation(name: str, operator: str, value: float) -> str:
    """Return a comparison such as ``"$f_{1} < 0.300$"`` as mathematical text.

    A name in ``$...$`` joins one formula, so the spacing around the operator is that of a
    formula. A plain name is followed by the operator and the value as mathematical text. The
    operator is always mathematical text, because the Computer Modern text font has no ``<``
    sign.

    Parameters
    ----------
    name : str
        Display name of the measure.
    operator : str
        ``"<"`` or ``">"``.
    value : float
        Right-hand side.
    """
    number = _number(value).strip("$")
    if name.startswith("$") and name.endswith("$") and name.count("$") == 2:
        return f"${name.strip('$')} {operator} {number}$"
    return f"{name} ${operator} {number}$"


def _draw_rings(
    axis: Axes3D,
    grids: tuple[np.ndarray, ...],
    volume: np.ndarray,
    level: float,
    color: tuple[float, float, float],
    spans: np.ndarray,
) -> None:
    """Draw contour rings of an isosurface on up to five horizontal planes.

    Each ring is the contour of ``volume`` at ``level`` on one plane of constant third
    coordinate, from the contour generator of contourpy. The planes are the interior points of
    seven evenly spaced levels. The axes draw in the stated order, not by depth, so the part of
    a ring on the camera side of its center is drawn above the surfaces and the far part faint
    and below them. This gives the correct depth cue for rings around a convex inner surface.
    The near side is found in box units (each coordinate divided by its box side), as drawn, so
    it does not depend on the units of the design variables.

    Parameters
    ----------
    axis : mpl_toolkits.mplot3d.axes3d.Axes3D
        Three-dimensional axes with explicit drawing order (``computed_zorder=False``).
    grids : tuple of three ndarray
        Coordinate arrays of the grid in ``"ij"`` indexing.
    volume : ndarray
        Predicted values on the grid.
    level : float
        Finite level of the isosurface.
    color : tuple of float
        Red, green, and blue of the rings.
    spans : ndarray of shape (2,)
        Side lengths of the design-space box in the first two coordinates.
    """
    from contourpy import contour_generator

    camera = np.array([np.cos(np.radians(_VIEW_AZIMUTH)), np.sin(np.radians(_VIEW_AZIMUTH))])
    count = volume.shape[2]
    for layer in np.unique(np.linspace(0, count - 1, 7).round().astype(int))[1:-1]:
        plane = volume[:, :, layer]
        if not np.min(plane) < level < np.max(plane):
            continue
        height = float(grids[2][0, 0, layer])
        lines = contour_generator(grids[0][:, :, layer], grids[1][:, :, layer], plane).lines(level)
        for line in cast(list[np.ndarray], lines):
            scale = np.where(spans > 0.0, spans, 1.0)
            near = ((line - line.mean(axis=0)) / scale) @ camera >= 0.0
            for front in (False, True):
                # Consecutive points on one side form one drawn run.
                mask = near == front
                edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
                for start, stop in zip(edges[::2], edges[1::2], strict=True):
                    run = line[max(start - 1, 0) : stop + 1]
                    axis.plot(
                        run[:, 0],
                        run[:, 1],
                        np.full(run.shape[0], height),
                        color=color,
                        linewidth=0.9 if front else 0.6,
                        alpha=1.0 if front else 0.35,
                        zorder=2.0 if front else 0.5,
                    )


def _draw_box_cuts(
    axis: Axes3D,
    grids: tuple[np.ndarray, ...],
    volume: np.ndarray,
    level: float,
    cap: tuple[float, float, float, float] | None = None,
) -> bool:
    """Draw where an isosurface meets the six faces of the grid box.

    A surface that leaves the box ends at a box face, and its open edge would look like a hole.
    On each face, the cut is the contour of the face values at ``level``, from contourpy. The
    cuts are thin grey lines below the markers, fainter on the three faces turned away from the
    camera, because the surfaces lie in front of them.

    A cap fills the part of a face where the values lie below ``level``, holes included; a face
    wholly below ``level`` is filled completely. For the lower-limit surface, this part is the
    cut face of the region predicted to violate the limit, so the region reads as a closed
    solid instead of an open shell.

    Parameters
    ----------
    axis : mpl_toolkits.mplot3d.axes3d.Axes3D
        Three-dimensional axes with explicit drawing order.
    grids : tuple of three ndarray
        Coordinate arrays of the grid in ``"ij"`` indexing.
    volume : ndarray
        Predicted values on the grid.
    level : float
        Finite level of the isosurface.
    cap : tuple of float or None, default=None
        RGBA color of the caps. None draws no cap.

    Returns
    -------
    bool
        True if at least one cap was drawn.
    """
    from contourpy import contour_generator

    capped = False

    camera = _camera_direction(_VIEW_ELEVATION, _VIEW_AZIMUTH)
    for dimension in range(3):
        others = [index for index in range(3) if index != dimension]
        for end in (0, -1):
            take: list[int | slice] = [slice(None)] * 3
            take[dimension] = end
            plane = volume[tuple(take)]
            if not np.min(plane) < level:
                continue
            first = grids[others[0]][tuple(take)]
            second = grids[others[1]][tuple(take)]
            fixed = float(grids[dimension][tuple(take)].flat[0])
            if np.max(plane) < level:
                # The whole face lies in the region below the level: no cut, a full cap.
                if cap is not None:
                    corners = np.empty((4, 3))
                    corners[:, others[0]] = [first[0, 0], first[-1, 0], first[-1, -1], first[0, -1]]
                    corners[:, others[1]] = [
                        second[0, 0],
                        second[-1, 0],
                        second[-1, -1],
                        second[0, -1],
                    ]
                    corners[:, dimension] = fixed
                    axis.add_collection3d(
                        Poly3DCollection([corners], facecolors=[cap], edgecolors="none", zorder=1.0)
                    )
                    capped = True
                continue
            # The outward normal of the face points to the camera on a near face.
            near = (camera[dimension] if end == -1 else -camera[dimension]) > 0.0
            generator = contour_generator(first, second, plane, fill_type="OuterOffset")
            if cap is not None:
                points, _ = cast(
                    tuple[list[np.ndarray], list[np.ndarray]],
                    generator.filled(float(np.min(plane)) - 1.0, level),
                )
                polygons = []
                for outline in points:
                    # The outline holds the outer boundary and then each hole, every ring
                    # closed and the holes turned the other way. One polygon through all
                    # rings fills the outer region and leaves the holes open (nonzero
                    # winding rule; each joining segment is passed in both directions).
                    vertices = np.empty((outline.shape[0], 3))
                    vertices[:, others[0]] = outline[:, 0]
                    vertices[:, others[1]] = outline[:, 1]
                    vertices[:, dimension] = fixed
                    polygons.append(vertices)
                if polygons:
                    axis.add_collection3d(
                        Poly3DCollection(polygons, facecolors=[cap], edgecolors="none", zorder=1.0)
                    )
                    capped = True
            for line in cast(list[np.ndarray], generator.lines(level)):
                coordinates = [np.empty(0)] * 3
                coordinates[others[0]] = line[:, 0]
                coordinates[others[1]] = line[:, 1]
                coordinates[dimension] = np.full(line.shape[0], fixed)
                axis.plot(
                    *coordinates,
                    color=NEUTRAL_COLOR,
                    linewidth=0.8,
                    # The outline of a cap is as strong as a near cut, so the cap reads as a
                    # cut face of the solid, not as a rendering defect.
                    alpha=0.6 if near or cap is not None else 0.25,
                    zorder=2.0 if near or cap is not None else 0.5,
                )
    return capped


def _draw_cuboid(axis: Axes3D, lower: np.ndarray, upper: np.ndarray) -> None:
    """Draw the twelve edges of the box from ``lower`` to ``upper`` as thin grey lines.

    The lines have the style of the outline of the prediction range in the two-dimensional
    views, so one line style marks that range everywhere.
    """
    corners = np.array(
        [[upper[i] if (k >> i) & 1 else lower[i] for i in range(3)] for k in range(8)], dtype=float
    )
    for first in range(8):
        for bit in range(3):
            second = first | (1 << bit)
            if second != first:
                segment = corners[[first, second]]
                axis.plot(*segment.T, color=_UNPREDICTED_EDGE, linewidth=0.8, zorder=0.4)


def _limit_violation(
    values: np.ndarray, lower: float | np.ndarray, upper: float | np.ndarray
) -> np.ndarray:
    """Return where response values lie below ``lower`` or above ``upper``.

    The limits are inclusive, scalar or one per column; an infinite limit never binds. NaN is
    never a violation.
    """
    with np.errstate(invalid="ignore"):
        return (values < lower) | (values > upper)


def _shade_unpredicted(
    axis: Axes,
    view_lower: np.ndarray,
    view_upper: np.ndarray,
    query: tuple[np.ndarray, np.ndarray] | None,
) -> None:
    """Grey the part of a two-dimensional map where the model was not queried.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        Axes of the map.
    view_lower, view_upper : ndarray of shape (2,)
        Corners of the drawn design-space box.
    query : tuple of two ndarray of shape (2,), or None
        Lower and upper corners of the queried box, which stays white. None greys the whole
        box.
    """
    axis.add_patch(
        Rectangle(
            (float(view_lower[0]), float(view_lower[1])),
            float(view_upper[0] - view_lower[0]),
            float(view_upper[1] - view_lower[1]),
            facecolor=_UNPREDICTED_COLOR,
            linewidth=0.0,
            zorder=-2,
        )
    )
    if query is not None:
        axis.add_patch(
            Rectangle(
                (float(query[0][0]), float(query[0][1])),
                float(query[1][0] - query[0][0]),
                float(query[1][1] - query[0][1]),
                facecolor="white",
                edgecolor=_UNPREDICTED_EDGE,
                linewidth=0.8,
                zorder=-1,
            )
        )


def _training_range_outline(axis: Axes, lower: np.ndarray, upper: np.ndarray) -> Patch:
    """Draw the training range of a map as a dotted outline and return its legend key.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        Axes of the map.
    lower, upper : ndarray
        Training extrema; the first two coordinates are drawn.

    Returns
    -------
    matplotlib.patches.Patch
        Legend key ``"training range"``.
    """
    style: dict[str, Any] = {
        "facecolor": "none",
        "edgecolor": NEUTRAL_COLOR,
        "linestyle": ":",
        "linewidth": 1.0,
    }
    axis.add_patch(
        Rectangle(
            (float(lower[0]), float(lower[1])),
            float(upper[0] - lower[0]),
            float(upper[1] - lower[1]),
            zorder=1,
            **style,
        )
    )
    return Patch(label="training range", **style)


def _draw_limit_map(
    axis: Axes,
    mesh: tuple[np.ndarray, ...],
    surface: np.ndarray,
    limits: tuple[float, float],
    styles: tuple[dict[str, Any], dict[str, Any]],
) -> dict[str, Any]:
    """Draw the predicted violation region and the limit contours of one measure.

    The violation region gets a light red fill and a separate, stronger red hatch. The hatch,
    not the fill, separates it from the grey "not predicted" region also in grayscale.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        Axes of the map.
    mesh : tuple of two ndarray
        Grid coordinates in ``"xy"`` indexing.
    surface : ndarray
        Predicted values of the measure on the grid.
    limits : tuple of float
        Lower and upper limits; an infinite limit has no contour.
    styles : tuple of dict
        Contour properties of the lower and the upper limit.

    Returns
    -------
    dict
        Edge colors of the drawn contours under ``"lower"`` and ``"upper"``. A limit that the
        prediction does not reach has no entry.
    """
    plot_axis = cast(Any, axis)
    low, high = float(np.min(surface)), float(np.max(surface))
    lower_limit, upper_limit = limits
    bands: list[tuple[float, float]] = []
    if np.isfinite(lower_limit) and low < lower_limit:
        bands.append((low - (abs(low) + 1.0), lower_limit))
    if np.isfinite(upper_limit) and high > upper_limit:
        bands.append((upper_limit, high + (abs(high) + 1.0)))
    for band in bands:
        plot_axis.contourf(
            mesh[0], mesh[1], surface, levels=list(band), colors=[BAD_COLOR], alpha=0.12, zorder=0
        )
    with plt.rc_context({"hatch.color": _HATCH_COLOR, "hatch.linewidth": 0.9}):
        for band in bands:
            plot_axis.contourf(
                mesh[0],
                mesh[1],
                surface,
                levels=list(band),
                colors="none",
                hatches=["///"],
                zorder=0,
            )
    drawn: dict[str, Any] = {}
    for limit, style, side in (
        (lower_limit, styles[0], "lower"),
        (upper_limit, styles[1], "upper"),
    ):
        if np.isfinite(limit) and low <= limit <= high:
            contour = plot_axis.contour(mesh[0], mesh[1], surface, levels=[limit], **style)
            drawn[side] = contour.get_edgecolor()
    return drawn


def _limit_map_keys(
    measure_name: str,
    limits: tuple[float, float],
    styles: tuple[dict[str, Any], dict[str, Any]],
    drawn: dict[str, Any],
    unpredicted: bool,
) -> list[Artist]:
    """Return the legend keys of a two-dimensional limit map.

    Parameters
    ----------
    measure_name : str
        Display name of the measure.
    limits : tuple of float
        Lower and upper limits.
    styles : tuple of dict
        Contour properties of the lower and the upper limit.
    drawn : dict
        Edge colors of the drawn contours, from :func:`_draw_limit_map`. A key reads its color
        from there when Matplotlib chose it (``colors=None`` picks a colormap color).
    unpredicted : bool
        True adds the key of the grey region outside the prediction range.

    Returns
    -------
    list of Artist
        The violation hatch and the white key of the region within the limits (when a limit
        is finite), one key per finite limit, and the optional grey key. Every finite limit
        has a key, also without a drawn contour, so the legend keeps its size from one
        iteration to the next.
    """
    keys: list[Artist] = []
    if np.isfinite(limits[0]) or np.isfinite(limits[1]):
        keys.append(
            Patch(
                facecolor=(*to_rgba(BAD_COLOR)[:3], 0.12),
                edgecolor=_HATCH_COLOR,
                hatch="///",
                linewidth=0.0,
                label=f"predicted {measure_name} violation (bad)",
            )
        )
        # The white region has a key too, so the reader does not take it for a gap.
        keys.append(
            Patch(
                facecolor="white",
                edgecolor=NEUTRAL_COLOR,
                linewidth=0.6,
                label=f"predicted within the {measure_name} limits",
            )
        )
    for limit, style, side in ((limits[0], styles[0], "lower"), (limits[1], styles[1], "upper")):
        if not np.isfinite(limit):
            continue
        key_style = dict(style)
        if side in drawn:
            key_style["colors"] = drawn[side]
        keys.append(
            _contour_key(key_style, f"predicted {measure_name} = {_number(limit)} ({side})")
        )
    if unpredicted:
        keys.append(
            Patch(
                facecolor=_UNPREDICTED_COLOR,
                edgecolor=_UNPREDICTED_EDGE,
                linewidth=0.8,
                label="outside the prediction range (training extrema)",
            )
        )
    return keys


def _draw_designs(
    axis: Axes,
    training: np.ndarray,
    violates: np.ndarray,
    selected: np.ndarray,
    training_style: dict[str, object],
    evaluated_style: dict[str, object],
) -> tuple[PathCollection, PathCollection, PathCollection]:
    """Draw the training designs, their observed violations, and the selected designs.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        Two- or three-dimensional axes; the design columns are its coordinates.
    training : ndarray of shape (n_training, n_coordinates)
        Training designs of the model.
    violates : ndarray of bool, shape (n_training,)
        True where the observed value violates a limit of the measure.
    selected : ndarray of shape (n_selected, n_coordinates)
        Designs selected in the round.
    training_style, evaluated_style : dict
        Scatter properties of the training and the selected designs.

    Returns
    -------
    training_points, crosses, selected_points : PathCollection
        The three scatter artists. Markers on a face of the design box stay whole
        (``clip_on=False``).

    Notes
    -----
    An empty scatter keeps the default clipping, because Matplotlib draws one marker at the
    figure corner for an unclipped scatter without points.
    """
    plot_axis = cast(Any, axis)
    depth = {"depthshade": False} if training.shape[1] == 3 else {}

    def unclipped(designs: np.ndarray) -> dict[str, bool]:
        """Return ``{"clip_on": False}`` when ``designs`` has rows, else an empty dict."""
        return {"clip_on": False} if designs.shape[0] else {}

    points = plot_axis.scatter(*training.T, **{**unclipped(training), **depth, **training_style})
    crosses = plot_axis.scatter(
        *training[violates].T, **{**_CROSS_STYLE, **unclipped(training[violates]), **depth}
    )
    chosen = plot_axis.scatter(*selected.T, **{**unclipped(selected), **depth, **evaluated_style})
    return points, crosses, chosen


def _tint_hidden(
    collection: PathCollection,
    hidden: np.ndarray,
    color: np.ndarray,
    alpha: float,
    opacity: float = 1.0,
) -> None:
    """Blend the colors of hidden markers with a translucent surface in front of them.

    A surface of opacity ``alpha`` in front of a marker shows
    ``alpha * surface + (1 - alpha) * marker``. The markers are drawn over the surfaces, so the
    function applies this blend to their face and edge colors. Invisible colors (opacity zero,
    such as an open face) stay.

    Parameters
    ----------
    collection : PathCollection
        Scatter artist with one marker per entry of ``hidden``.
    hidden : ndarray of bool
        True for a marker behind the surface.
    color : ndarray of shape (3,)
        Red, green, and blue of the surface.
    alpha : float
        Strength of the blend, in ``[0, 1]``.
    opacity : float, default=1.0
        Factor of the opacity of a hidden marker; zero hides it.

    Notes
    -----
    The colors are read with the two-dimensional :class:`PathCollection` methods, in marker
    order. A three-dimensional scatter returns its colors in drawing (depth) order, which is
    not defined before the first draw.
    """
    if not np.any(hidden):
        return
    for get_colors, set_colors in (
        (PathCollection.get_facecolor, collection.set_facecolor),
        (PathCollection.get_edgecolor, collection.set_edgecolor),
    ):
        colors = to_rgba_array(get_colors(collection))
        if colors.shape[0] == 1:
            colors = np.repeat(colors, hidden.size, axis=0)
        if colors.shape[0] != hidden.size:
            continue
        rows = hidden & (colors[:, 3] > 0.0)
        colors[rows, :3] = alpha * color + (1.0 - alpha) * colors[rows, :3]
        colors[rows, 3] *= opacity
        set_colors(cast(Any, colors))


def _record_snapshot(
    result: TopDownActiveLearningResult, record: TopDownIteration
) -> tuple[SurrogateModel, np.ndarray] | None:
    """Return the model snapshot of a learning record and its training designs, or None.

    The module docstring gives the snapshot rule, including the use of
    ``result.final_checkpoint``.

    Parameters
    ----------
    result : TopDownActiveLearningResult
        Result that holds ``record`` and the optional ``final_checkpoint``.
    record : TopDownIteration
        One record of ``result.iterations``.

    Returns
    -------
    tuple of (SurrogateModel, ndarray) or None
        The snapshot model and its training designs of shape ``(n_training, n_dimensions)``.
        None when no snapshot is available.
    """
    model = record.model_before_update
    checkpoint = result.final_checkpoint
    if model is None and checkpoint is not None and checkpoint.iteration == record.iteration:
        model = checkpoint.model_before_update
    if model is None or model.design_samples is None:
        return None
    return model, model.design_samples


def _batched_means(
    model: SurrogateModel, rows: np.ndarray, *, batch_size: int | None, measure_count: int
) -> np.ndarray:
    """Predict the means of every output for grid rows, in checked row batches.

    Each batch is checked before the next one is predicted, because a wrong row count would
    otherwise shift the rows of later batches without an error.

    Parameters
    ----------
    model : SurrogateModel
        Snapshot model. A model with ``predict_mean`` skips its uncertainty step.
    rows : ndarray of shape (n_rows, n_dimensions)
        Grid designs, at least one row.
    batch_size : int or None
        Largest number of rows per model call. None predicts all rows in one call.
    measure_count : int
        Number of outputs in the result; every batch must have this width.

    Returns
    -------
    ndarray of shape (n_rows, measure_count)
        Finite predicted means, row ``i`` for grid row ``i``.

    Raises
    ------
    ValueError
        If a batch is not a :class:`~designoptpy.surrogate.Prediction`, or its row or column
        count does not match. A nonfinite mean already raises when the model builds its
        ``Prediction``.
    """
    return _in_row_batches(
        lambda batch: (
            validate_prediction_batch(
                _mean_prediction(model, batch), batch.shape[0], measure_count
            ).mean
        ),
        rows,
        batch_size,
    )


def _observed_designs(result: TopDownActiveLearningResult, dimension: int) -> list[np.ndarray]:
    """Return, for each learning record, the designs measured before its round.

    Parameters
    ----------
    result : TopDownActiveLearningResult
        Result with the optional ``initial_designs`` and the round records.
    dimension : int
        Number of design variables.

    Returns
    -------
    list of ndarray
        Entry ``p`` belongs to ``result.iterations[p]``: the rows of ``initial_designs`` (none
        when it is None), then the ``selected_designs`` of every earlier record, in record
        order. Shape ``(n_observed, dimension)``. The module docstring states the limits of
        this reconstruction.
    """
    initial = (
        np.empty((0, dimension))
        if result.initial_designs is None
        else np.asarray(result.initial_designs, dtype=float).reshape(-1, dimension)
    )
    blocks = [
        initial,
        *(
            np.asarray(record.selected_designs, dtype=float).reshape(-1, dimension)
            for record in result.iterations
        ),
    ]
    stacked = np.vstack(blocks)
    # The rows before record p: the initial block and the blocks of records 0 to p - 1.
    ends = np.cumsum([block.shape[0] for block in blocks])
    return [stacked[: int(ends[position])] for position in range(len(result.iterations))]


def _new_figure(
    size: tuple[float, float], figure_options: Mapping[str, object] | None, figures: list[Figure]
) -> Figure:
    """Create one progress figure, register it, and apply the caller figure properties.

    Parameters
    ----------
    size : tuple of float
        Width and height in inches.
    figure_options : mapping or None
        Matplotlib figure properties for :meth:`Figure.set`. None applies none.
    figures : list of Figure
        Figures of the call. The new figure is appended before the properties are applied, so
        a bad property closes it with the other figures of the call.

    Returns
    -------
    matplotlib.figure.Figure
        The new empty figure.
    """
    figure = plt.figure(figsize=size)
    figures.append(figure)
    if figure_options:
        figure.set(**cast(dict[str, Any], dict(figure_options)))
    return figure


def _no_snapshot_key() -> Patch:
    """Return the grey legend key ``"not predicted (no model snapshot)"``."""
    return Patch(
        facecolor=_UNPREDICTED_COLOR,
        edgecolor=_UNPREDICTED_EDGE,
        linewidth=0.8,
        label="not predicted (no model snapshot)",
    )


def plot_top_down_iteration_progress(
    result: TopDownActiveLearningResult,
    *,
    interpolation_points: int = 80,
    isosurface_points: int = 21,
    training_options: dict[str, object] | None = None,
    evaluated_options: dict[str, object] | None = None,
    lower_boundary_options: dict[str, object] | None = None,
    upper_boundary_options: dict[str, object] | None = None,
    plot_domain: str = "training",
    measure_indices: Sequence[int] | None = None,
    iterations: Sequence[int] | None = None,
    design_variable_names: Sequence[str] | None = None,
    measure_names: Sequence[str] | None = None,
    equal_aspect: bool | None = None,
    slices: int | None = None,
    max_columns: int = 3,
    maximum_figures: int = 512,
    figure_options: Mapping[str, object] | None = None,
    prediction_batch_size: int | None = 10_000,
) -> tuple[Figure, ...]:
    """Plot the predicted limit boundaries of each top-down learning round.

    The function draws one figure per selected measure and learning record. A figure shows the
    predicted boundaries of the model snapshot of the record, its training designs, and the
    designs selected in the round. Two design variables give a map. Three give an isosurface
    view or, with ``slices``, a figure of slice maps. A record without a snapshot gives an
    observation-only figure. The module docstring defines these terms and explains how to read
    the figures.

    Parameters
    ----------
    result : TopDownActiveLearningResult
        Completed result with a two- or three-dimensional design space, measures, limits, and
        round records.
    interpolation_points : int, default=80
        Grid points per design variable of a map and of each slice, at least two. The model
        predicts ``interpolation_points**2`` designs per map. Tradeoff: a smaller value costs
        less, but the contours show straight segments near sharp bends.
    isosurface_points : int, default=21
        Grid points per design variable of the three-dimensional view, at least two. The model
        predicts ``isosurface_points**3`` designs, and marching tetrahedra processes every
        grid cell, so the default is smaller than ``interpolation_points``.
    training_options, evaluated_options : dict or None, default=None
        Scatter properties of the training designs and of the selected designs. They replace
        the defaults: grey open circles and yellow diamonds.
    lower_boundary_options, upper_boundary_options : dict or None, default=None
        Properties of the finite lower and upper limits: contour properties in maps and
        slices, surface-collection properties in the three-dimensional view. They replace the
        defaults; a caller face color of the upper limit fills its surface and draws its rings.
    plot_domain : {"training", "design_space"}, default="training"
        Where the model is queried: ``"training"`` within the training extrema of each
        snapshot, ``"design_space"`` in the whole design-space box. The view always shows the
        whole box. With ``"training"``, maps and slices grey the part outside the training
        extrema. With ``"design_space"``, a map draws the training extrema as a dotted
        outline, so extrapolation stays visible.
    measure_indices : sequence of int or None, default=None
        Zero-based output columns to plot. None plots every output.
    iterations : sequence of int or None, default=None
        Iteration numbers (``TopDownIteration.iteration``) to plot. None plots each record
        whose round evaluated at least one design or that keeps a snapshot; a round without a
        novel design made no update and holds no new state. An explicitly selected record is
        always drawn.
    design_variable_names : sequence of str or None, default=None
        Axis labels, one per design variable. None selects ``$x_{1}$``, ...
    measure_names : sequence of str or None, default=None
        Display names, one per output, for titles and legends. None selects ``$f_{1}$``, ...
    equal_aspect : bool or None, default=None
        Maps and slices only. True draws one unit of both plotted design variables with the
        same length; False fills the axes. None selects True when the longer side of the box
        is at most three times the shorter side.
    slices : int or None, default=None
        Three dimensions only. None draws the three-dimensional view. A positive integer ``k``
        draws ``k`` slice maps instead. Slices show where the boundaries lie inside the box,
        which the three-dimensional view shows only in projection. ``k`` slices cost ``k``
        times the predictions of one map. With ``plot_domain="training"``, a slice outside
        the training range of the third variable is grey.
    max_columns : int, default=3
        Slice figures only: largest number of slice panels per row, at least one. The figure
        keeps its 6.4-inch width, so fewer columns give larger panels in a taller figure.
    maximum_figures : int, default=512
        Largest number of figures of one call, at least one. Each open figure keeps its
        artists in memory until the caller closes it, and the default selection asks for one
        figure per round and measure. Select fewer records or measures, or raise the limit.
    figure_options : mapping or None, default=None
        Matplotlib figure properties applied with :meth:`Figure.set` to every new figure right
        after its creation, for example ``{"dpi": 72}``. None applies none.
    prediction_batch_size : int or None, default=10000
        Largest number of grid designs per model call, at least one. None predicts the grid of
        one map, slice, or volume in one call. The option bounds the working memory of each
        call, not the cached predictions. The results agree with one call up to rounding,
        because a model can group its arithmetic differently for other row counts.

    Returns
    -------
    tuple of matplotlib.figure.Figure
        One new figure per selected measure and record, ordered by measure and then by the
        order of ``result.iterations``. The order of a selection does not change this order,
        and a repeated entry adds no figure. Zero selected figures give an empty tuple
        without a warning. The figure title is the title of the legend,
        ``figure.legends[0].get_title()``, above the legend entries. It starts with
        ``"Round <number>: <measure name>"``, followed by ``", model before the update"`` or
        ``", model snapshot unavailable"``, and states the design count.

    Raises
    ------
    ValueError
        If the result has no design space, or a resolution, ``plot_domain``, or the design
        dimension is invalid. If
        ``result.iterations`` is empty (a run with ``retain_trace=False`` or zero rounds), or
        a snapshot holds zero training designs. If a measure index lies outside the outputs,
        an iteration number matches no record, or a name sequence has the wrong length. If
        ``slices``, ``max_columns``, ``maximum_figures``, or ``prediction_batch_size`` is below
        one, or the selection asks for more than ``maximum_figures`` figures. If a prediction
        batch is not a ``Prediction``, or its row or column count does not match.
    TypeError
        If a measure index, an iteration number, ``slices``, ``max_columns``,
        ``maximum_figures``, or ``prediction_batch_size`` is not an integer, or
        ``figure_options`` is not a mapping or None.

    Warns
    -----
    MissingModelSnapshotWarning
        Once per call, when at least one selected record has no snapshot. The message names
        the sorted iteration numbers of these records.

    Notes
    -----
    All checks, the selection, and the figure limit come before the first figure, prediction,
    and warning. Each selected snapshot predicts its grid once, in batches of at most
    ``prediction_batch_size`` rows, and the predictions of all outputs are cached until the
    call returns. Unselected snapshots are not predicted, and unselected outputs get no
    isosurface extraction, so a selection reduces the work in proportion.

    A record has no snapshot under a sparse retention policy, under ``METRICS_ONLY``, or after
    a round without an update. Retain snapshots during training to draw boundaries. An
    observation-only figure calls no model, and ``plot_domain`` has no effect there. Its
    observed designs take the training style with the label ``"observed design"``, unless
    ``training_options`` sets a label.
    """

    for name, value in (
        ("interpolation_points", interpolation_points),
        ("isosurface_points", isosurface_points),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError(f"{name} must be an integer of at least two")
    figure_limit = validate_integer(maximum_figures, "maximum_figures", minimum=1)
    batch_size = _prediction_batch_size(prediction_batch_size)
    if figure_options is not None and not isinstance(figure_options, Mapping):
        raise TypeError("figure_options must be a mapping or None")
    if result.design_space is None:
        raise ValueError("result does not contain its design space")
    plot_domain = parse_choice(plot_domain, ("training", "design_space"), name="plot_domain")
    dimension = result.design_space.dimension
    if dimension not in (2, 3):
        raise ValueError("top-down progress plots require two or three design variables")
    slice_count = None if slices is None else validate_integer(slices, "slices", minimum=1)
    column_limit = validate_integer(max_columns, "max_columns", minimum=1)
    use_slices = dimension == 3 and slice_count is not None
    measure_count = result.measures.shape[1]
    x_names = _names(design_variable_names, dimension, "x", "design variable")
    y_names = _names(measure_names, measure_count, "f", "measure")
    if not result.iterations:
        # A run without a retained trace, or with zero rounds, keeps no record.
        raise ValueError(
            "result holds no iteration records; progress plots need a run with "
            "retain_trace=True and at least one round"
        )
    selected_measures = _selection(measure_indices, measure_count, "measure_indices")
    snapshots = [_record_snapshot(result, record) for record in result.iterations]
    # A snapshot with zero training rows has no training range and no training markers, so
    # no record may hold one. The check comes before any selection or prediction.
    if any(snapshot is not None and snapshot[1].shape[0] == 0 for snapshot in snapshots):
        raise ValueError("progress snapshots must hold at least one training design")
    if iterations is None:
        # A round without a novel design made no update and holds no new state. A record
        # with a snapshot stays selected, also without designs, so a hand-built history
        # keeps every figure that has a model.
        positions = [
            position
            for position, record in enumerate(result.iterations)
            if record.selected_designs.shape[0] > 0 or snapshots[position] is not None
        ]
    else:
        wanted = {validate_integer(number, "iterations") for number in iterations}
        missing = wanted - {record.iteration for record in result.iterations}
        if missing:
            raise ValueError(f"iterations {sorted(missing)} match no iteration record")
        positions = [
            position
            for position, record in enumerate(result.iterations)
            if record.iteration in wanted
        ]
    requested = len(selected_measures) * len(positions)
    if requested > figure_limit:
        raise ValueError(
            f"the selection requests {requested} figures, more than maximum_figures "
            f"({figure_limit}); select fewer iterations or measure_indices, or raise "
            "maximum_figures"
        )
    if requested == 0:
        return ()
    unavailable = sorted(
        {
            result.iterations[position].iteration
            for position in positions
            if snapshots[position] is None
        }
    )
    if unavailable:
        warnings.warn(
            f"model snapshots unavailable for iterations {unavailable}; the figures show "
            "observed designs without predicted boundaries",
            MissingModelSnapshotWarning,
            stacklevel=2,
        )
    observed_rows = _observed_designs(result, dimension) if unavailable else []
    training_style: dict[str, object] = {
        "s": 22.0 if result.design_samples.shape[0] <= _DENSE_POINTS else 16.0,
        "marker": "o",
        "facecolors": "none",
        "edgecolors": _TRAINING_EDGE,
        "linewidths": 0.9 if result.design_samples.shape[0] <= _DENSE_POINTS else 0.7,
        "zorder": 3,
        "label": "training design",
    }
    training_style.update(training_options or {})
    # An observation-only figure draws its observed designs in the training style; a
    # caller label still wins.
    observed_style = dict(training_style)
    if "label" not in (training_options or {}):
        observed_style["label"] = "observed design"
    evaluated_style: dict[str, object] = {
        "path_effects": [withStroke(linewidth=2.5, foreground="white")],
        "s": 50.0,
        "marker": "D",
        "color": _SELECTED_COLOR,
        "edgecolors": darker_color(_SELECTED_COLOR, 0.55),
        "linewidths": 1.0,
        "zorder": 5,
        "label": "selected (for any measure)",
    }
    evaluated_style.update(evaluated_options or {})
    if dimension == 2 or use_slices:
        lower_style = _with_defaults(
            {"colors": _LOWER_LIMIT_COLOR, "linewidths": 1.8, "linestyles": "--"},
            lower_boundary_options or {},
        )
        upper_style = _with_defaults(
            {"colors": _UPPER_LIMIT_COLOR, "linewidths": 1.8, "linestyles": "-"},
            upper_boundary_options or {},
        )
    else:
        # A shaded surface shows its curvature; a caller face color is drawn as given.
        lower_style = _with_defaults(
            {**_SURFACE_STYLE, "facecolors": _LOWER_LIMIT_COLOR, "alpha": 0.35},
            lower_boundary_options or {},
        )
        # The upper-limit surface is a faint, flat fill with contour rings (see below), so
        # the two surfaces differ also without color and the lower one stays visible.
        upper_style = _with_defaults(
            {
                **_SURFACE_STYLE,
                "facecolors": _UPPER_LIMIT_COLOR,
                "alpha": 0.05,
                "shade": False,
            },
            upper_boundary_options or {},
        )
    styles = (lower_style, upper_style)
    box_lower = np.asarray(result.design_space.lower, dtype=float)
    box_upper = np.asarray(result.design_space.upper, dtype=float)
    spans = (box_upper - box_lower)[:2]
    square = (
        equal_aspect if equal_aspect is not None else bool(np.max(spans) <= 3.0 * np.min(spans))
    )
    # Grid predictions per record position: one map, one map per slice (None outside the
    # queried range), or one volume. Each holds every output column.
    map_cache: dict[int, tuple[tuple[np.ndarray, ...], np.ndarray]] = {}
    slice_cache: dict[int, tuple[tuple[np.ndarray, ...], list[np.ndarray | None]]] = {}
    volume_cache: dict[int, tuple[tuple[np.ndarray, ...], np.ndarray]] = {}
    figures: list[Figure] = []
    try:
        for measure_index in selected_measures:
            limits = (
                float(result.lower_limits[measure_index]),
                float(result.upper_limits[measure_index]),
            )
            any_limit = bool(np.isfinite(limits[0]) or np.isfinite(limits[1]))
            measure_name = y_names[measure_index]
            for record_index in positions:
                record = result.iterations[record_index]
                snapshot = snapshots[record_index]
                if snapshot is None:
                    # Without the pre-update model, the figure shows only measured designs.
                    observed = observed_rows[record_index]
                    # The long second line breaks into two, so the title fits every figure.
                    title = (
                        f"Round {record.iteration}: {measure_name}, model snapshot "
                        f"unavailable\n{_count(observed.shape[0], 'observed design')} from the "
                        "initial data and earlier rounds;\nno predicted boundary"
                    )
                    with plt.rc_context(cast(Any, figure_style())):
                        if use_slices:
                            _slice_figure(
                                None,
                                record_index,
                                slice_cache,
                                measure_index,
                                int(cast(int, slice_count)),
                                column_limit,
                                (box_lower, box_upper),
                                (box_lower, box_upper),
                                interpolation_points,
                                limits,
                                styles,
                                (
                                    observed,
                                    np.zeros(observed.shape[0], dtype=bool),
                                    record.selected_designs,
                                ),
                                (observed_style, evaluated_style),
                                x_names,
                                measure_name,
                                plot_domain == "training",
                                square,
                                title,
                                figure_options,
                                figures,
                            )
                        else:
                            _observation_figure(
                                (box_lower, box_upper),
                                (observed, record.selected_designs),
                                (observed_style, evaluated_style),
                                x_names,
                                square,
                                title,
                                figure_options,
                                figures,
                            )
                    continue
                model, train = snapshot
                predict = partial(
                    _batched_means, model, batch_size=batch_size, measure_count=measure_count
                )
                lower, upper = (
                    (np.min(train, axis=0), np.max(train, axis=0))
                    if plot_domain == "training"
                    else (box_lower, box_upper)
                )
                # A model without retained measures marks no violation.
                observed_measures = getattr(model, "measures", None)
                violates = (
                    np.zeros(train.shape[0], dtype=bool)
                    if observed_measures is None
                    else _limit_violation(observed_measures[:, measure_index], *limits)
                )
                counts = _count(train.shape[0], "training design")
                if observed_measures is not None:
                    counts += f", {int(np.count_nonzero(violates))} with an observed violation"
                if plot_domain == "design_space":
                    counts += "\npredicted over the whole design-space box"
                title = f"Round {record.iteration}: {measure_name}, model before the update"
                with plt.rc_context(cast(Any, figure_style())):
                    if use_slices:
                        figure = _slice_figure(
                            predict,
                            record_index,
                            slice_cache,
                            measure_index,
                            int(cast(int, slice_count)),
                            column_limit,
                            (lower, upper),
                            (box_lower, box_upper),
                            interpolation_points,
                            limits,
                            styles,
                            (train, violates, record.selected_designs),
                            (training_style, evaluated_style),
                            x_names,
                            measure_name,
                            plot_domain == "training",
                            square,
                            f"{title}\n{counts}",
                            figure_options,
                            figures,
                        )
                        continue
                    # A map of two design variables or a cube: a square figure with the
                    # legend above the plot.
                    figure = _new_figure(_PROGRESS_FIGURE_SIZE, figure_options, figures)
                    handles: list[Artist | _OverlayKey] = []
                    unreached: list[str] = []
                    if dimension == 2:
                        axis = figure.add_subplot(111)
                        if record_index not in map_cache:
                            coordinates = [
                                np.linspace(lo, hi, interpolation_points)
                                for lo, hi in zip(lower, upper, strict=True)
                            ]
                            mesh = tuple(np.meshgrid(*coordinates, indexing="xy"))
                            query = np.column_stack([coordinate.ravel() for coordinate in mesh])
                            map_cache[record_index] = mesh, predict(query)
                        mesh, values = map_cache[record_index]
                        surface = values[:, measure_index].reshape(mesh[0].shape)
                        if plot_domain == "training":
                            # The model is queried only inside the training range. The rest
                            # of the design space is grey: there, the plot predicts nothing.
                            _shade_unpredicted(axis, box_lower, box_upper, (lower, upper))
                        drawn = _draw_limit_map(axis, mesh, surface, limits, styles)
                        # The legend lists every finite limit in every iteration, so that
                        # the axes keep their place when the reader flips through iterations.
                        handles.extend(
                            _limit_map_keys(
                                measure_name, limits, styles, drawn, plot_domain == "training"
                            )
                        )
                        if plot_domain == "design_space":
                            # The prediction covers the whole box; a dotted outline shows the
                            # training range, so extrapolation beyond it stays visible. It
                            # takes the legend row of the grey region of the other mode.
                            handles.append(
                                _training_range_outline(
                                    axis, np.min(train, axis=0), np.max(train, axis=0)
                                )
                            )
                        _frame_map(axis, box_lower, box_upper, square)
                        points, crosses, chosen = _draw_designs(
                            axis,
                            train,
                            violates,
                            record.selected_designs,
                            training_style,
                            evaluated_style,
                        )
                    else:
                        (points, crosses, chosen), unreached = _draw_volume_view(
                            figure,
                            handles,
                            predict,
                            record_index,
                            volume_cache,
                            measure_index,
                            (lower, upper),
                            (box_lower, box_upper),
                            isosurface_points,
                            limits,
                            styles,
                            (train, violates, record.selected_designs),
                            (training_style, evaluated_style),
                            x_names,
                            measure_name,
                        )
                        axis = figure.axes[0]
                    # Regions and limits fill the left legend column, designs the right one.
                    region_count = len(handles)
                    if any_limit and "label" not in (training_options or {}):
                        # The title counts all training designs; the open circle alone marks
                        # those without an observed violation, so its key names that status.
                        points.set_label(f"observed within the {measure_name} limits")
                    handles.append(points)
                    if any_limit:
                        handles.append(
                            _OverlayKey(
                                (points, crosses), f"observed {measure_name} violation (bad)"
                            )
                        )
                    handles.append(chosen)
                    if dimension == 3:
                        handles.append(_depth_key(lower_style))
                    if unreached:
                        # A limit surface that the prediction does not reach is named in
                        # the title, so the legend text, and with it the layout, stays the
                        # same in every iteration.
                        counts += "; " + " and ".join(unreached) + " not reached"
                    axis.set_xlabel(x_names[0])
                    axis.set_ylabel(x_names[1])
                    # Regions and limits in the left legend column, the designs in the right;
                    # the figure title heads the legend.
                    _figure_legend(
                        figure,
                        handles[:region_count],
                        handles[region_count:],
                        title=f"{title}\n{counts}",
                    )
        for figure in figures:
            _keep_off_edges(figure)
            # A square map leaves spare height; the legend then sits directly above it. The
            # shape stays, so every iteration has the same figure size, and the legend rows
            # and title lines are the same in every iteration, so the axes keep their place.
            _fit_height_to_content(figure, lower_shape=False)
            engine = figure.get_layout_engine()
            if dimension == 3 and not use_slices and isinstance(engine, ConstrainedLayoutEngine):
                # The layout box of the 3-D axes ends above the tick labels at the front
                # corner, so these labels would touch the note. A band of 0.1 inch keeps
                # them apart; the cube shrinks by about 2 %.
                left, bottom, width, height = engine.get()["rect"]
                band = 0.1 / figure.get_figheight()
                engine.set(rect=(left, bottom + band, width, height - band))
            _fit_hatch_spacing(figure)
        return tuple(figures)
    except BaseException:
        for figure in figures:
            plt.close(figure)
        raise


def _frame_map(axis: Axes, box_lower: np.ndarray, box_upper: np.ndarray, square: bool) -> None:
    """Set the view of a map to the design-space box, with a closed frame.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        Axes of the map.
    box_lower, box_upper : ndarray
        Corners of the design-space box; the first two coordinates are drawn.
    square : bool
        True draws one unit of both coordinates with the same length.
    """
    axis.set_xlim(float(box_lower[0]), float(box_upper[0]))
    axis.set_ylim(float(box_lower[1]), float(box_upper[1]))
    # At most five round ticks per side keep the labels apart.
    for coordinate_axis in (axis.xaxis, axis.yaxis):
        coordinate_axis.set_major_locator(MaxNLocator(nbins=4, steps=_TICK_STEPS))
    if square:
        axis.set_aspect("equal", adjustable="box")
    # The map fills the plotting domain, so its frame is closed.
    for spine in axis.spines.values():
        spine.set_visible(True)
    axis.grid(False)


def _volume_axes(
    figure: Figure, box_lower: np.ndarray, box_upper: np.ndarray, x_names: tuple[str, ...]
) -> Axes3D:
    """Add the three-dimensional axes of a progress view: the design-space cube and its camera.

    The limits, the cube, and the camera fix the projection that the depth test of
    :func:`_hidden_behind` reads, so they are set before any marker is drawn.

    Parameters
    ----------
    figure : Figure
        Empty figure that receives the axes.
    box_lower, box_upper : ndarray of shape (3,)
        Corners of the design-space box.
    x_names : tuple of str
        Display names of the three design variables; the third labels the vertical axis.

    Returns
    -------
    mpl_toolkits.mplot3d.axes3d.Axes3D
        Axes with explicit drawing order (``computed_zorder=False``), the box as limits, the
        camera of :data:`_VIEW_ELEVATION` and :data:`_VIEW_AZIMUTH`, the box drawn as a cube,
        and at most four round ticks per axis.
    """
    # Light pane grids stay behind the surfaces and markers.
    with plt.rc_context({"grid.color": "#e3e3e3", "grid.linewidth": 0.6}):
        axis = cast(Axes3D, figure.add_subplot(111, projection="3d", computed_zorder=False))
    plot_axis = cast(Any, axis)
    plot_axis.set_xlim(float(box_lower[0]), float(box_upper[0]))
    plot_axis.set_ylim(float(box_lower[1]), float(box_upper[1]))
    plot_axis.set_zlim(float(box_lower[2]), float(box_upper[2]))
    plot_axis.view_init(elev=_VIEW_ELEVATION, azim=_VIEW_AZIMUTH)
    # A cube for the design box, enlarged to fill the square below the legend, and at most four
    # round ticks per axis, so that the tick labels of neighbouring axes do not collide. The
    # enlarged cube reaches past the axes rectangle; _draw_volume_view therefore turns off the
    # clipping of the drawn scene.
    plot_axis.set_box_aspect((1.0, 1.0, 1.0), zoom=1.3)
    for coordinate_axis in (plot_axis.xaxis, plot_axis.yaxis, plot_axis.zaxis):
        coordinate_axis.set_major_locator(MaxNLocator(nbins=3, steps=_TICK_STEPS))
    plot_axis.set_zlabel(x_names[2])
    # The tick labels of the second axis sit a little further out, so they stay apart from
    # those of the first axis at the shared bottom corner.
    plot_axis.yaxis.set_tick_params(pad=11.0)
    plot_axis.yaxis.labelpad = 12.0
    # The first axis label also sits further out, clear of its middle tick label.
    plot_axis.xaxis.labelpad = 10.0
    return axis


def _observation_figure(
    box: tuple[np.ndarray, np.ndarray],
    designs: tuple[np.ndarray, np.ndarray],
    design_styles: tuple[dict[str, object], dict[str, object]],
    x_names: tuple[str, ...],
    square: bool,
    title: str,
    figure_options: Mapping[str, object] | None,
    figures: list[Figure],
) -> Figure:
    """Draw the observation-only figure of a two- or three-dimensional record without a snapshot.

    Parameters
    ----------
    box : tuple of two ndarray
        Lower and upper corners of the design-space box.
    designs : tuple of two ndarray
        Observed designs (from :func:`_observed_designs`) and the selected designs of the
        record, one row per design.
    design_styles : tuple of dict
        Scatter properties of the observed and of the selected designs.
    x_names : tuple of str
        Display names of the design variables.
    square : bool
        Two dimensions: True draws one unit of both coordinates with the same length.
    title : str
        Figure title, drawn as the title of the legend.
    figure_options : mapping or None
        Caller figure properties, applied right after the figure is created.
    figures : list of Figure
        Figures of the call; the new figure is appended at once, so a later error closes it.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with one axes. Two dimensions: the box, grey everywhere, with the key
        ``"not predicted (no model snapshot)"``. Three dimensions: the empty cube and the note
        ``"no model snapshot: no predicted boundary"``. The figure has the size and the legend
        place of the predicted figures.
    """
    box_lower, box_upper = box
    observed, selected = designs
    dimension = box_lower.shape[0]
    figure = _new_figure(_PROGRESS_FIGURE_SIZE, figure_options, figures)
    regions: list[Artist | _OverlayKey] = []
    if dimension == 2:
        axis: Axes = figure.add_subplot(111)
        # Nothing is predicted, so the whole design-space box is grey.
        _shade_unpredicted(axis, box_lower, box_upper, None)
        regions.append(_no_snapshot_key())
        _frame_map(axis, box_lower, box_upper, square)
    else:
        axis = _volume_axes(figure, box_lower, box_upper, x_names)
        figure.supxlabel(
            "no model snapshot: no predicted boundary",
            fontsize=text_size("note"),
            color=NEUTRAL_COLOR,
            linespacing=NOTE_LINE_SPACING,
        )
    points, _, chosen = _draw_designs(
        axis, observed, np.zeros(observed.shape[0], dtype=bool), selected, *design_styles
    )
    axis.set_xlabel(x_names[0])
    axis.set_ylabel(x_names[1])
    # The title and the legend lie above the plot, as in the predicted figures.
    _figure_legend(figure, regions, [points, chosen], title=title)
    return figure


def _slice_figure(
    predict: Callable[[np.ndarray], np.ndarray] | None,
    record_index: int,
    cache: dict[int, tuple[tuple[np.ndarray, ...], list[np.ndarray | None]]],
    measure_index: int,
    count: int,
    max_columns: int,
    query: tuple[np.ndarray, np.ndarray],
    box: tuple[np.ndarray, np.ndarray],
    interpolation_points: int,
    limits: tuple[float, float],
    styles: tuple[dict[str, Any], dict[str, Any]],
    designs: tuple[np.ndarray, np.ndarray, np.ndarray],
    design_styles: tuple[dict[str, object], dict[str, object]],
    x_names: tuple[str, ...],
    measure_name: str,
    unpredicted: bool,
    square: bool,
    title: str,
    figure_options: Mapping[str, object] | None,
    figures: list[Figure],
) -> Figure:
    """Draw one slice figure of a three-dimensional record, predicted or observation-only.

    The slab edges divide the box range of the third design variable into ``count`` equal
    parts. A design belongs to the slab that contains its third coordinate; the upper box face
    belongs to the last slab.

    Parameters
    ----------
    predict : callable or None
        Predicted means of every output for a matrix of grid designs, from the snapshot. None
        draws the observation-only figure: no prediction, every slice grey.
    record_index : int
        Key of the record in ``cache``.
    cache : dict
        Per record: the grid and, per slice, the predicted outputs (None outside the queried
        range). Filled on first use; not used without ``predict``.
    measure_index : int
        Zero-based output column of the figure.
    count : int
        Number of slices, at least one.
    max_columns : int
        Largest number of slice panels per row, at least one.
    query, box : tuple of two ndarray
        Lower and upper corners of the queried box and of the design-space box.
    interpolation_points : int
        Grid points per coordinate of each slice.
    limits : tuple of float
        Lower and upper limits of the measure.
    styles : tuple of dict
        Contour properties of the lower and the upper limit.
    designs : tuple of ndarray
        Training (or observed) designs, their observed-violation flags, and the selected
        designs.
    design_styles : tuple of dict
        Scatter properties of the training (or observed) and the selected designs.
    x_names : tuple of str
        Display names of the three design variables.
    measure_name : str
        Display name of the measure.
    unpredicted : bool
        True greys the part of each slice outside the queried box and reserves the legend row
        of the grey key.
    square : bool
        True draws one unit of both map coordinates with the same length.
    title : str
        Figure title, drawn as the title of the legend.
    figure_options : mapping or None
        Caller figure properties, applied right after the figure is created.
    figures : list of Figure
        Figures of the call; the new figure is appended at once, so a later error closes it.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with one map per slice, at most ``max_columns`` per row, in increasing order of
        the third design variable, and a legend above them.
    """
    observation_only = predict is None
    box_lower, box_upper = box
    edges = np.linspace(float(box_lower[2]), float(box_upper[2]), count + 1)
    # An inner edge within 0.1 % of the range from zero is zero, so a title reads 0.
    edges[1:-1][np.abs(edges[1:-1]) <= 1e-3 * float(edges[-1] - edges[0])] = 0.0
    heights = 0.5 * (edges[:-1] + edges[1:])
    # A center that is zero up to rounding is written as zero.
    heights[np.abs(heights) <= 1e-9 * float(edges[-1] - edges[0])] = 0.0
    mesh: tuple[np.ndarray, ...] = ()
    predictions: list[np.ndarray | None] = [None] * count
    if predict is not None:
        if record_index not in cache:
            coordinates = [
                np.linspace(float(query[0][index]), float(query[1][index]), interpolation_points)
                for index in range(2)
            ]
            mesh = tuple(np.meshgrid(*coordinates, indexing="xy"))
            planar = np.column_stack([coordinate.ravel() for coordinate in mesh])
            predictions = []
            for height in heights:
                if not float(query[0][2]) <= height <= float(query[1][2]):
                    predictions.append(None)
                    continue
                full = np.column_stack((planar, np.full(planar.shape[0], height)))
                predictions.append(predict(full))
            cache[record_index] = mesh, predictions
        mesh, predictions = cache[record_index]
    columns = min(count, max_columns)
    rows = -(-count // columns)
    panel = (6.4 - 0.9) / columns
    # Without a snapshot, the footer has one line: no region is predicted.
    footer = (
        f"the slabs split the design-space box in {x_names[2]}; titles count the observed "
        "designs of each slab"
        if observation_only
        else f"the slabs split the design-space box in {x_names[2]}; titles count the training "
        f"designs of each slab;\nregions hold at the slice's {x_names[2]}, designs at their own "
        f"{x_names[2]}, so a design can lie on the other predicted side"
    )
    figure = _new_figure(
        _slice_figure_size(
            rows,
            panel,
            4 if unpredicted else 3,
            title.count("\n") + 1,
            footer_lines=footer.count("\n") + 1,
        ),
        figure_options,
        figures,
    )
    grid = figure.add_gridspec(rows, columns)
    # The projection caveat lies under the panels, in its own layout row.
    figure.supxlabel(
        footer, fontsize=text_size("note"), color=NEUTRAL_COLOR, linespacing=NOTE_LINE_SPACING
    )
    # Wider gaps keep the end tick labels of neighbouring panels apart.
    engine = figure.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(wspace=0.08)
    axes: list[Axes] = []
    for index in range(count):
        row, column = divmod(index, columns)
        axes.append(
            figure.add_subplot(
                grid[row, column],
                sharex=axes[0] if axes else None,
                sharey=axes[0] if axes else None,
            )
        )
    train, violates, selected = designs
    drawn: dict[str, Any] = {}
    first_designs: tuple[PathCollection, PathCollection, PathCollection] | None = None
    for index, height in enumerate(heights):
        axis = axes[index]
        values = predictions[index]
        if unpredicted or observation_only:
            _shade_unpredicted(
                axis, box_lower, box_upper, None if values is None else (query[0], query[1])
            )
        if values is not None:
            surface = values[:, measure_index].reshape(mesh[0].shape)
            for side, colors in _draw_limit_map(axis, mesh, surface, limits, styles).items():
                drawn.setdefault(side, colors)
        _frame_map(axis, box_lower, box_upper, square)
        # The last slab includes the upper face of the box.
        upper_edge = edges[index + 1] if index < count - 1 else np.inf
        in_train = (train[:, 2] >= edges[index]) & (train[:, 2] < upper_edge)
        in_selected = (selected[:, 2] >= edges[index]) & (selected[:, 2] < upper_edge)
        artists = _draw_designs(
            axis,
            train[in_train, :2],
            violates[in_train],
            selected[in_selected, :2],
            *design_styles,
        )
        first_designs = first_designs or artists
        # The second title line states the slab whose designs the panel shows.
        axis.set_title(
            f"{x_names[2]} = {_number(float(height))} "
            f"({int(np.count_nonzero(in_train))} designs)\n"
            f"slab {_tick_label(float(f'{edges[index]:.3g}'), None)} to "
            f"{_tick_label(float(f'{edges[index + 1]:.3g}'), None)}",
            fontsize=text_size("panel_title"),
        )
        for coordinate_axis in (axis.xaxis, axis.yaxis):
            coordinate_axis.set_major_locator(MaxNLocator(nbins=3, steps=_TICK_STEPS))
        row, column = divmod(index, columns)
        if row == rows - 1 or index + columns >= count:
            axis.set_xlabel(x_names[0])
        if column == 0:
            axis.set_ylabel(x_names[1])
        else:
            axis.tick_params(labelleft=False)
        if not (row == rows - 1 or index + columns >= count):
            axis.tick_params(labelbottom=False)
    regions: list[Artist | _OverlayKey] = (
        [_no_snapshot_key()]
        if observation_only
        else list(_limit_map_keys(measure_name, limits, styles, drawn, unpredicted))
    )
    points, crosses, chosen = cast(
        tuple[PathCollection, PathCollection, PathCollection], first_designs
    )
    markers: list[Artist | _OverlayKey] = [points]
    # Observed designs carry no aligned measures, so they mark no violation.
    if not observation_only and (np.isfinite(limits[0]) or np.isfinite(limits[1])):
        if design_styles[0].get("label") == "training design":
            # The open circle alone marks the designs without an observed violation.
            points.set_label(f"observed within the {measure_name} limits")
        markers.append(_OverlayKey((points, crosses), f"observed {measure_name} violation (bad)"))
    markers.append(chosen)
    # The figure title heads the legend: title, legend, and panels from the top.
    _figure_legend(figure, regions, markers, rows=4 if unpredicted else 3, title=title)
    _keep_off_edges(figure)
    return figure


def _draw_volume_view(
    figure: Figure,
    handles: list[Artist | _OverlayKey],
    predict: Callable[[np.ndarray], np.ndarray],
    record_index: int,
    cache: dict[int, tuple[tuple[np.ndarray, ...], np.ndarray]],
    measure_index: int,
    query: tuple[np.ndarray, np.ndarray],
    box: tuple[np.ndarray, np.ndarray],
    isosurface_points: int,
    limits: tuple[float, float],
    styles: tuple[dict[str, Any], dict[str, Any]],
    designs: tuple[np.ndarray, np.ndarray, np.ndarray],
    design_styles: tuple[dict[str, object], dict[str, object]],
    x_names: tuple[str, ...],
    measure_name: str,
) -> tuple[tuple[PathCollection, PathCollection, PathCollection], list[str]]:
    """Draw the three-dimensional view: limit isosurfaces, rings, box cuts, and depth-cued designs.

    Only a surface of at least :data:`_OCCLUDING_OPACITY` opacity (by default the shaded
    lower-limit surface) hides markers. Every hidden mark follows :func:`_recede`. The caller
    adds the legend key of :func:`_depth_key`.

    Parameters
    ----------
    figure : Figure
        Empty figure that receives the axes.
    handles : list
        Legend keys; the function appends one key per finite limit.
    predict : callable
        Predicted means of every output for a matrix of grid designs, from the snapshot.
    record_index : int
        Key of the record in ``cache``.
    cache : dict
        Volume predictions per record (grid and all outputs). Filled on first use.
    measure_index : int
        Zero-based output column.
    query, box : tuple of two ndarray
        Lower and upper corners of the queried box and of the design-space box.
    isosurface_points : int
        Grid points per coordinate.
    limits : tuple of float
        Lower and upper limits of the measure.
    styles : tuple of dict
        Surface-collection properties of the lower and the upper limit.
    designs : tuple of ndarray
        Training designs, their observed-violation flags, and the selected designs.
    design_styles : tuple of dict
        Scatter properties of the training and the selected designs.
    x_names : tuple of str
        Display names of the three design variables.
    measure_name : str
        Display name of the measure.

    Returns
    -------
    legend_artists : tuple of PathCollection
        Copies of the training, cross, and selected scatters of :func:`_draw_designs`, made
        before the depth cue, so the legend keys show the plain marks.
    unreached : list of str
        ``"lower limit"`` or ``"upper limit"`` for each finite limit whose surface the
        prediction does not reach in the prediction range.
    """
    box_lower, box_upper = box
    unreached: list[str] = []
    axis = _volume_axes(figure, box_lower, box_upper, x_names)
    plot_axis = cast(Any, axis)
    if record_index not in cache:
        intervals = tuple(
            np.linspace(float(query[0][index]), float(query[1][index]), isosurface_points)
            for index in range(3)
        )
        grids = tuple(np.meshgrid(*intervals, indexing="ij"))
        volume_query = np.column_stack([grid.ravel() for grid in grids])
        prediction = predict(volume_query).reshape((*grids[0].shape, -1))
        cache[record_index] = grids, prediction
    grids, prediction = cache[record_index]
    volume = prediction[..., measure_index]
    # Each drawn surface with its triangles, color, and opacity, for the depth tint.
    occluders: list[tuple[np.ndarray, np.ndarray, float]] = []
    # Whether rings and cuts at the prediction range are drawn, for the note.
    ringed = cut = False
    for limit, style, side in ((limits[0], styles[0], "lower"), (limits[1], styles[1], "upper")):
        if not np.isfinite(limit):
            continue
        triangles = _oriented_triangles(
            marching_tetrahedra(grids[0], grids[1], grids[2], volume, float(limit)),
            grids,
            volume,
            _camera_direction(_VIEW_ELEVATION, _VIEW_AZIMUTH),
        )
        surface_style = dict(style)
        if len(triangles) == 0:
            # Shading needs at least one face.
            surface_style.pop("shade", None)
        collection = Poly3DCollection(triangles, **surface_style)
        plot_axis.add_collection3d(collection)
        faces = to_rgba_array(collection.get_facecolor())
        opacity = collection.get_alpha()
        if opacity is None:
            opacity = float(np.mean(faces[:, 3])) if faces.shape[0] else 0.0
        if faces.shape[0] and len(triangles) and opacity >= _OCCLUDING_OPACITY:
            occluders.append((triangles, faces[:, :3].mean(axis=0), opacity))
        face = _first_color(style, ("facecolors", "facecolor", "fc", "color")) or to_rgba(
            NEUTRAL_COLOR
        )
        rings = side == "upper"
        if rings:
            _draw_rings(
                plot_axis, grids, volume, float(limit), face[:3], (box_upper - box_lower)[:2]
            )
            ringed = len(triangles) > 0
        # Where the surface leaves the design box, its cut edge on the box faces is drawn,
        # so the opening reads as a cut, not as a hole.
        # The shaded lower-limit region gets caps where the prediction range cuts it.
        drawn_lines = len(plot_axis.lines)
        _draw_box_cuts(
            plot_axis,
            grids,
            volume,
            float(limit),
            None if rings or opacity <= 0.0 else (*darker_color(to_hex(face), 0.85), opacity),
        )
        cut = cut or len(plot_axis.lines) > drawn_lines
        if len(triangles) == 0:
            unreached.append(f"{side} limit")
        violated = "<" if side == "lower" else ">"
        # The key keeps one color for every iteration and camera: the surface color at its
        # opacity, not the shaded color, which changes with the surface shape.
        handles.append(
            Patch(
                facecolor=(
                    (*face[:3], 0.15)
                    if rings
                    else (*darker_color(to_hex(face), 0.75), max(opacity, 0.62))
                ),
                edgecolor=face[:3] if rings else "none",
                hatch="---" if rings else None,
                linewidth=0.8 if rings else 0.0,
                label=(
                    f"predicted {measure_name} = {_number(limit)}; violated where "
                    f"{_relation(measure_name, violated, limit)}"
                ),
            )
        )
    # The note has two lines: the encodings of the surfaces, then the lines of the prediction
    # range. Each line names only what the figure draws.
    surfaces = []
    if np.isfinite(limits[0]) and np.isfinite(limits[1]):
        # The region within the limits has no fill of its own, so the note names it.
        surfaces.append(f"predicted within the {measure_name} limits: between the two surfaces")
    if ringed:
        # The rings are the second cue of the upper-limit surface, besides its color.
        surfaces.append("rings: upper-limit surface")
    boxed = bool(np.any(query[0] > box_lower) or np.any(query[1] < box_upper))
    if boxed:
        # The model is queried only inside the training range; its box is drawn, so a
        # surface that ends there reads as cut, not as open.
        _draw_cuboid(plot_axis, query[0], query[1])
    if cut:
        ranges = "grey outline: a surface cut by " + (
            "the grey box of the prediction range (training extrema)"
            if boxed
            else "a side of the prediction range"
        )
    else:
        ranges = "grey box: prediction range (training extrema)" if boxed else ""
    note = "\n".join(line for line in ("; ".join(surfaces), ranges) if line)
    # The note lies under the axes, in its own layout row, so it never meets a tick label;
    # it is written after the depth test below.
    train, violates, selected = designs
    artists = _draw_designs(axis, train, violates, selected, *design_styles)
    # A mark behind a shaded surface looks as if seen through it; the axes draw all
    # markers over the surfaces, so fading gives the depth. The neutral ring also takes
    # the surface tint; the red cross and the yellow diamond keep their hue, so their
    # meaning does not change with depth.
    # The legend keys copy the artists before the change, so they show the plain marks
    # even when the first design is hidden.
    legend_artists = (copy.copy(artists[0]), copy.copy(artists[1]), copy.copy(artists[2]))
    for collection, positions, style, covered in (
        # The training artist keeps every design (its contract), so its hidden rows are
        # made transparent and drawn again; the other two scatters are replaced. In
        # front, the white halo of a cross covers the ring of its design, so a hidden
        # violating design also shows only its cross: one glyph at every depth.
        (artists[0], train, design_styles[0], violates),
        (artists[1], train[violates], _CROSS_STYLE, None),
        (artists[2], selected, design_styles[1], None),
    ):
        if not occluders:
            break
        # A mark is hidden when any occluding surface covers it; each scatter is redrawn
        # once, in the tones of the first occluding surface (the lower-limit surface when
        # both are opaque).
        hidden = np.zeros(positions.shape[0], dtype=bool)
        for triangles, _, _ in occluders:
            hidden |= _hidden_behind(axis, triangles, positions)
        _recede(
            plot_axis, collection, positions, hidden, style, np.asarray(occluders[0][1]), covered
        )
    # The enlarged cube of _volume_axes reaches past the axes rectangle, which clips lines,
    # surfaces, and markers by default. Everything drawn lies in the design box, so without
    # clipping the scene stays inside the cube, and the box edges reach its corners. The
    # layout keeps ignoring these artists, as it ignores clipped ones, so the axes keep their
    # size.
    for artist in (*axis.lines, *axis.collections):
        artist.set_clip_on(False)
        artist.set_in_layout(False)
    # The legend shows the dimmed marks (a key, see _depth_key); the note explains the cuts.
    figure.supxlabel(
        note, fontsize=text_size("note"), color=NEUTRAL_COLOR, linespacing=NOTE_LINE_SPACING
    )
    return legend_artists, unreached


def _depth_key(lower_style: dict[str, object]) -> _PairKey:
    """Return the legend key of the depth cue: a dimmed ring and a dimmed cross side by side.

    The colors are those that a hidden training design and a hidden observed violation take
    behind the lower-limit surface of ``lower_style``. The short label
    ``"behind the solid surface"`` keeps the legend in two columns.
    """
    surface = np.asarray(
        (
            _first_color(lower_style, ("facecolors", "facecolor", "fc", "color"))
            or to_rgba(NEUTRAL_COLOR)
        )[:3]
    )
    light = tuple(0.3 * surface + 0.7)
    ring_color = 0.5 * (0.4 * surface) + 0.5 * np.asarray(to_rgba(_TRAINING_EDGE)[:3])
    cross_color = 0.5 * (0.4 * surface) + 0.5 * np.asarray(to_rgba(BAD_COLOR)[:3])
    ring = Line2D(
        [],
        [],
        linestyle="none",
        marker="o",
        markersize=6.0,
        markerfacecolor="none",
        markeredgecolor=tuple(ring_color),
        path_effects=[withStroke(linewidth=1.6, foreground=light)],
    )
    cross = Line2D(
        [],
        [],
        linestyle="none",
        marker="x",
        markersize=5.0,
        markeredgewidth=1.5,
        color=tuple(cross_color),
        path_effects=[withStroke(linewidth=2.2, foreground=light)],
    )
    return _PairKey((ring, cross), "behind the solid surface")


def _recede(
    axis: Axes3D,
    collection: PathCollection,
    positions: np.ndarray,
    hidden: np.ndarray,
    style: dict[str, object],
    surface: np.ndarray,
    covered: np.ndarray | None,
) -> None:
    """Redraw the hidden marks of a scatter as receding marks behind a surface.

    A hidden mark is blended 50 % toward a dark tone of the surface (40 % of its color), and a
    thin halo in a light tone of the surface (30 % of its color, 70 % white) replaces any white
    halo. The dark core contrasts with the lit part of the surface and the light halo with its
    shaded part, so the mark stays visible everywhere. Both tones belong to the surface, so the
    mark reads as seen through it, and the hue stays. A ring takes a thinner halo than a cross
    or a diamond, so it does not read as a bullseye.

    Parameters
    ----------
    axis : mpl_toolkits.mplot3d.axes3d.Axes3D
        Three-dimensional axes with explicit drawing order.
    collection : PathCollection
        Scatter artist with one mark per row of ``positions``.
    positions : ndarray of shape (n_marks, 3)
        Mark positions.
    hidden : ndarray of bool
        True for a mark behind the surface.
    style : dict
        Scatter properties of the marks.
    surface : ndarray of shape (3,)
        Flat color of the surface.
    covered : ndarray of bool or None
        None replaces ``collection`` with a scatter of the marks in front, because a path
        effect draws also for a transparent mark. An array keeps ``collection`` with its
        hidden marks made transparent, so it still holds every position; True marks a design
        that another mark covers (a cross over a ring), whose hidden mark is not drawn again.
    """
    if not np.any(hidden):
        return

    def rows(mask: np.ndarray) -> dict[str, object]:
        """Return ``style`` with each per-mark size, line width, or color limited to ``mask``."""
        count = positions.shape[0]
        limited: dict[str, object] = dict(style)
        if count < 2:
            return limited
        for key, value in style.items():
            if key in ("s", "sizes", "linewidths", "linewidth", "lw", "c"):
                # Numbers per mark: sizes, line widths, or color-map values.
                numbers = np.asarray(value)
                if numbers.ndim == 1 and numbers.size == count and numbers.dtype.kind in "iuf":
                    limited[key] = numbers[mask]
                    continue
            if key in ("c", "color", "facecolor", "facecolors", "edgecolor", "edgecolors"):
                # Colors per mark: one color per row (a single color gives one row).
                try:
                    colors = to_rgba_array(cast(Any, value))
                except (TypeError, ValueError):
                    continue
                if colors.shape[0] == count:
                    limited[key] = colors[mask]
        return limited

    if covered is not None:
        _tint_hidden(collection, hidden, surface, 0.0, opacity=0.0)
        hidden = hidden & ~covered
        if not np.any(hidden):
            return
    else:
        # A path effect draws also for a transparent mark, so this scatter is replaced: the
        # marks in front keep the full style.
        collection.remove()
        if not np.all(hidden):
            axis.scatter(
                *positions[~hidden].T,
                **{**rows(~hidden), "depthshade": False, "clip_on": False, "label": "_nolegend_"},
            )
    receding = axis.scatter(
        *positions[hidden].T,
        **{
            **{key: value for key, value in rows(hidden).items() if key != "path_effects"},
            # A ring (the training artist) takes a thin halo, so it does not read as a
            # bullseye; a cross or a diamond takes a wider one, so it keeps its contrast.
            "path_effects": [
                withStroke(
                    linewidth=1.6 if covered is not None else 2.2,
                    foreground=tuple(0.3 * surface + 0.7),
                )
            ],
            "depthshade": False,
            "clip_on": False,
            "label": "_nolegend_",
            "zorder": float(cast(float, style.get("zorder", 4.0))) - 0.5,
        },
    )
    _tint_hidden(receding, np.ones(int(np.count_nonzero(hidden)), dtype=bool), 0.4 * surface, 0.5)


def plot_top_down_learning_history(
    result: TopDownActiveLearningResult,
    *,
    evaluation_points: int = 4000,
    measure_indices: Sequence[int] | None = None,
    measure_names: Sequence[str] | None = None,
    seed: int = 0,
) -> Figure:
    """Plot how the predicted limit status settles and how many designs each round evaluated.

    The module docstring explains the changed-status share and its limits.

    Parameters
    ----------
    result : TopDownActiveLearningResult
        Completed result with a design space and a final model, of any design dimension.
    evaluation_points : int, default=4000
        Number of uniform random comparison designs in the design-space box, at least one.
        Tradeoff: the share is a Monte Carlo estimate with a standard error of at most
        ``50 / sqrt(n)`` percentage points (0.8 for the default). A larger value is more
        accurate and costs proportionally more predictions per snapshot.
    measure_indices : sequence of int or None, default=None
        Zero-based output columns to compare. None takes every output with at least one
        finite limit.
    measure_names : sequence of str or None, default=None
        Display names, one per output. None selects ``$f_{1}$``, ...
    seed : int, default=0
        Seed of the comparison designs; the same seed gives the same figure.

    Returns
    -------
    matplotlib.figure.Figure
        New figure with two axes that share the round axis, and a legend above them.

        ``figure.axes[0]`` holds the changed-status share in percent: one line per compared
        measure, and one "combined" line (meets all compared limits or not) when several are
        compared; it lies under the measure lines and has larger open markers, so it stays
        visible where it meets a measure line. A round without a snapshot leaves a gap, and a
        comparison design with a nonfinite prediction is left out of that round's share. The
        vertical axis is linear from zero to the resolution (one comparison design, drawn
        dotted, with a labeled tick) and logarithmic above it, so a change of a few designs
        stays visible next to a large early change. Its top tick is the first power of ten at
        or above the largest share, at most 100 %. A grey line under the title says how to
        read the axis.
        The title calls the status of the last snapshot settled only when no comparison
        design differs; otherwise it states the share that still differs. With several
        measures, the status is the combined one, and the title names each measure whose own
        last share is at or above the resolution.

        ``figure.axes[1]`` holds the number of designs evaluated in each round: a filled
        yellow bar for a limit round (designs near a predicted limit) and an open bar with a
        purple outline and dot hatch for an exploration round, so the kinds differ also
        without color. Above 40 rounds, steps
        replace the bars. The title states the initial design count.

    Raises
    ------
    ValueError
        If the result has no design space or no final model, or it completed rounds but holds
        no round records (trained with ``retain_trace=False``). If ``evaluation_points`` is
        below one, a measure selection is empty or outside the outputs, or a name sequence
        has the wrong length.
    TypeError
        If ``evaluation_points``, ``seed``, or a measure index is not an integer.
    """
    if result.design_space is None:
        raise ValueError("result does not contain its design space")
    if result.model is None:
        raise ValueError("result does not contain a final model")
    if not result.iterations and result.completed_rounds > 0:
        # Without round records the panels would show zero rounds, which is false.
        raise ValueError(
            "result holds no round records; train with retain_trace=True to plot its history"
        )
    sample_count = validate_integer(evaluation_points, "evaluation_points", minimum=1)
    measure_count = result.measures.shape[1]
    y_names = _names(measure_names, measure_count, "f", "measure")
    lower_limits = np.asarray(result.lower_limits, dtype=float)
    upper_limits = np.asarray(result.upper_limits, dtype=float)
    if measure_indices is None:
        compared = tuple(
            index
            for index in range(measure_count)
            if np.isfinite(lower_limits[index]) or np.isfinite(upper_limits[index])
        )
    else:
        compared = _selection(measure_indices, measure_count, "measure_indices")
    generator = np.random.default_rng(validate_integer(seed, "seed"))
    box_lower = np.asarray(result.design_space.lower, dtype=float)
    box_upper = np.asarray(result.design_space.upper, dtype=float)
    designs = box_lower + generator.random((sample_count, box_lower.size)) * (box_upper - box_lower)
    columns = list(compared)

    def status(model: SurrogateModel) -> tuple[np.ndarray, np.ndarray]:
        """Return the predicted violation of each compared measure, and where it is finite.

        Both arrays have shape (n_points, n_compared).
        """
        values = np.asarray(_mean_prediction(model, designs).mean, dtype=float)[:, columns]
        return (
            _limit_violation(values, lower_limits[columns], upper_limits[columns]),
            np.isfinite(values),
        )

    final_violates, final_available = status(result.model)
    numbers = np.array([record.iteration for record in result.iterations], dtype=float)
    shares = np.full((numbers.size, len(columns)), np.nan)
    combined = np.full(numbers.size, np.nan)
    for row, record in enumerate(result.iterations):
        if record.model_before_update is None or not columns:
            continue
        violates, available = status(record.model_before_update)
        usable = available & final_available
        changed = (violates != final_violates) & usable
        with np.errstate(invalid="ignore", divide="ignore"):
            shares[row] = 100.0 * changed.sum(axis=0) / usable.sum(axis=0)
        both = np.all(usable, axis=1)
        if np.any(both):
            combined[row] = 100.0 * np.mean(
                np.any(violates[both], axis=1) != np.any(final_violates[both], axis=1)
            )
    evaluated = np.array([record.selected_designs.shape[0] for record in result.iterations])
    limit_rounds = np.array(
        [str(record.mode) == "limit" for record in result.iterations], dtype=bool
    )
    dense = numbers.size > _DENSE_POINTS
    initial = 0 if result.initial_designs is None else int(result.initial_designs.shape[0])
    with plt.rc_context(cast(Any, figure_style())):
        # Two histories over the rounds: an ISO landscape. The share panel takes two thirds
        # of the height, so its three-line label fits beside it under the two-line title.
        figure = plt.figure(figsize=figure_size("iso_landscape"))
        try:
            share_axis, count_axis = figure.subplots(
                2, 1, sharex=True, gridspec_kw={"height_ratios": [2.0, 1.0]}
            )
            handles: list[Artist] = []
            line_styles = ("-", "--", "-.", ":")
            markers = ("o", "s", "^", "v")
            for position, (index, column_shares) in enumerate(zip(columns, shares.T, strict=True)):
                (line,) = share_axis.plot(
                    numbers,
                    column_shares,
                    # A light item color (cyan, yellow) is darkened for a thin line.
                    color=(
                        darker_color(item_color(position), 0.8)
                        if is_light_color(item_color(position))
                        else item_color(position)
                    ),
                    linestyle=line_styles[position % 4],
                    marker=None if dense else markers[position % 4],
                    markersize=MARKER_SIZE,
                    markeredgecolor=darker_color(item_color(position)),
                    linewidth=1.4 if dense else 1.6,
                    label=y_names[index],
                )
                handles.append(line)
            if len(columns) > 1:
                (line,) = share_axis.plot(
                    numbers,
                    combined,
                    # Wide, light, and beneath the measure lines, so it hides none of them.
                    color=PHASE_COLOR,
                    linewidth=3.0,
                    solid_capstyle="round",
                    # Open rings larger than the measure markers stay visible where the
                    # combined share equals the share of one measure.
                    marker=None if dense else "o",
                    markersize=10.0,
                    markerfacecolor="none",
                    markeredgecolor=darker_color(PHASE_COLOR),
                    markeredgewidth=1.2,
                    label="combined (meets all compared limits)",
                    zorder=1.5,
                )
                handles.append(line)
            # One comparison design is the smallest nonzero share: the resolution. A
            # symmetric logarithmic scale (linear below the resolution, logarithmic above)
            # shows the full range from 0 to 100 % and keeps small late changes visible.
            resolution = 100.0 / sample_count
            share_axis.set_yscale("symlog", linthresh=resolution, linscale=0.6)
            # The top tick is the first power of ten at or above the largest share, so small
            # shares use the height of the panel; the axis ends a little above it, so a
            # marker at the top stays whole. Zero lies a little above the frame, so a zero
            # line stays visible.
            drawn_shares = np.concatenate((shares.ravel(), combined.ravel()))
            drawn_shares = drawn_shares[np.isfinite(drawn_shares)]
            peak = max(float(np.max(drawn_shares, initial=0.0)), 2.0 * resolution)
            top = min(100.0, 10.0 ** np.ceil(np.log10(peak)))
            share_axis.set_ylim(-0.3 * resolution, 1.3 * top)
            # The resolution has a labeled tick: the linear part ends there. A power of ten
            # less than a factor of 2.5 above it is left out, so the labels do not touch.
            share_axis.yaxis.set_major_locator(
                FixedLocator(
                    [
                        0.0,
                        resolution,
                        *(
                            value
                            for value in (0.01, 0.1, 1.0, 10.0, 100.0)
                            if 2.5 * resolution <= value <= top
                        ),
                    ]
                )
            )
            share_axis.yaxis.set_minor_locator(NullLocator())
            share_axis.yaxis.set_major_formatter(FuncFormatter(_general_math_tick))
            (floor,) = share_axis.plot(
                [],
                [],
                color=NEUTRAL_COLOR,
                linestyle=":",
                linewidth=1.0,
                # Up to three significant digits without trailing zeros, such as 0.025.
                label=f"counting resolution: ${resolution:.3g}$ $\\%$ (1 of {sample_count})",
            )
            share_axis.axhline(resolution, color=NEUTRAL_COLOR, linestyle=":", linewidth=1.0)
            handles.append(floor)
            share_axis.set_ylabel("status differs from\nthe final model ($\\%$)")
            # The last snapshot tells whether the boundary settled before the last update.
            reference = combined if len(columns) > 1 else shares[:, 0] if columns else combined
            finite_last = reference[np.isfinite(reference)]
            # The status line names its subject: the combined status with several measures.
            subject = "combined status" if len(columns) > 1 else "status"

            def share_text(share: float) -> str:
                """Return a share as a count and a percentage, such as ``"1 of 4000 (0.025 %)"``.

                A share that is not a whole number of comparison designs gives the percentage alone,
                because some designs were left out for a nonfinite prediction.
                """
                count = share * sample_count / 100.0
                percent = f"${share:.3g}$ $\\%$"
                if abs(count - round(count)) <= 1e-6:
                    return f"{round(count)} of {sample_count} ({percent})"
                return percent

            if finite_last.size == 0:
                settled = "no snapshot compared"
            elif finite_last[-1] < resolution:
                settled = f"{subject} settled (last snapshot below the resolution)"
            else:
                settled = (
                    f"{subject} not settled: last snapshot differs in "
                    f"{share_text(float(finite_last[-1]))}"
                )
            # With several measures, each measure whose own last share is at or above the
            # resolution is named with that share (a measure can also change where the
            # combined status does not, for a design that violates another limit anyway).
            moving = [
                f"{y_names[index]} differs in {share_text(float(column_shares[-1]))}"
                for index, column_shares in zip(columns, shares.T, strict=True)
                # A run without rounds has no last share.
                if column_shares.size
                and np.isfinite(column_shares[-1])
                and column_shares[-1] >= resolution
            ]
            if finite_last.size and len(columns) > 1 and moving:
                if finite_last[-1] < resolution:
                    # The short form leaves room for the measures on the same line.
                    settled = f"{subject} settled, but"
                else:
                    settled += ";"
                # The measures follow, three per line, so the title stays within the figure
                # width for any number of measures.
                settled += " " + "\n".join(
                    ", ".join(moving[start : start + 3]) for start in range(0, len(moving), 3)
                )
            # The result is the title; the grey line under it says how to read the axis.
            share_axis.set_title(settled, fontsize=text_size("panel_title"), pad=20.0)
            share_axis.annotate(
                f"share of {sample_count} random designs (stability, not accuracy); "
                "linear up to the resolution, logarithmic above",
                xy=(0.5, 1.0),
                xycoords="axes fraction",
                xytext=(0.0, 5.0),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=text_size("note"),
                color=NEUTRAL_COLOR,
            )
            if not columns:
                share_axis.text(
                    0.5,
                    0.5,
                    "no measure with a finite limit",
                    transform=share_axis.transAxes,
                    ha="center",
                    color=NEUTRAL_COLOR,
                )
            # A limit round evaluates designs near a predicted limit; an exploration round
            # also evaluates designs predicted inside and outside the limits (see
            # designoptpy.surrogate.top_down). Limit rounds are filled bars.
            # Exploration rounds are open bars: a white face
            # with a dark purple outline and dot hatch (not the diagonal hatch of predicted
            # violations). The round kinds then differ by fill and texture, not only by
            # color, and the open bars carry no pink mass that could read as "bad".
            for kind, chosen, color, hatch, fill in (
                ("evaluated near a predicted limit", limit_rounds, _LIMIT_ROUND_COLOR, None, 0.5),
                (
                    "evaluated for exploration",
                    ~limit_rounds,
                    _EXPLORATION_ROUND_COLOR,
                    "..",
                    0.0,
                ),
            ):
                face = (*to_rgba(color)[:3], fill) if fill > 0.0 else (1.0, 1.0, 1.0, 1.0)
                heights = np.where(chosen, evaluated, 0)
                if dense:
                    artist: Artist = count_axis.fill_between(
                        numbers,
                        heights,
                        step="mid",
                        facecolor=face,
                        edgecolor=darker_color(color),
                        hatch=hatch,
                        linewidth=0.8,
                        label=kind,
                    )
                else:
                    artist = count_axis.bar(
                        numbers,
                        heights,
                        width=0.75,
                        # A light fill: the counts matter less than the curves above.
                        color=face,
                        edgecolor=darker_color(color),
                        hatch=hatch,
                        linewidth=0.8,
                        label=kind,
                    )
                if np.any(chosen):
                    handles.append(artist)
            count_axis.set_ylim(0.0, max(1.0, 1.15 * float(np.max(evaluated, initial=0))))
            count_axis.yaxis.set_major_locator(
                MaxNLocator(nbins=4, integer=True, steps=[1.0, 2.0, 5.0, 10.0], min_n_ticks=3)
            )
            count_axis.set_ylabel("evaluated\ndesigns")
            # The snapshot of round k is the model before its update; the reference is the
            # model after the last update, so even the last snapshot can differ from it.
            count_axis.set_xlabel("round $k$ (snapshot: model before the update of round $k$)")
            count_axis.xaxis.set_major_locator(tick_locator(8, integer=True))
            if numbers.size:
                count_axis.set_xlim(float(numbers[0]) - 0.6, float(numbers[-1]) + 0.6)
            count_axis.set_title(
                f"{_count(initial, 'initial design')}, then "
                f"{_count(int(np.sum(evaluated)), 'evaluated design')} in "
                f"{_count(numbers.size, 'round')}",
                fontsize=text_size("panel_title"),
                color=NEUTRAL_COLOR,
            )
            figure.align_ylabels()
            _figure_legend(figure, handles)
            _keep_off_edges(figure)
            return figure
        except BaseException:
            plt.close(figure)
            raise
