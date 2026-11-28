# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Plot surrogate training data, validation predictions, sections, and learning progress.

The functions use observed coordinates and public model predictions to construct each
figure.
Requirement contours or surfaces locate predicted response levels on a bounded grid.

A section varies one design coordinate while fixing the others. A contour joins points
with the same response level.
In three dimensions, points with the same response level form an isosurface.

Every function of this module creates its own figures in the shared DesignOptPy style
(:func:`designoptpy.core.plotting.style.figure_style`): Computer Modern text, a legend
above the axes, and colors with fixed meanings. Red marks only designs that violate a
requirement (bad designs); data series and predictions take the neutral item colors.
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
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    MaxNLocator,
    NullLocator,
    ScalarFormatter,
)
from matplotlib.transforms import blended_transform_factory
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import ArrayLike

from designoptpy.core.plotting.level_sets import marching_tetrahedra
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    NEUTRAL_COLOR,
    PHASE_COLOR,
    darker_color,
    figure_size,
    figure_style,
    is_light_color,
    item_color,
)
from designoptpy.core.validation import validate_integer
from designoptpy.surrogate.boundary_plotting import (
    _SURFACE_STYLE,
    _UNPREDICTED_COLOR,
    _UNPREDICTED_EDGE,
    _camera_direction,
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
    """Normalize real numeric plotting values to a sample-major matrix.

    Parameters
    ----------
    value : array_like
        Real numeric vector or matrix. Nonfinite entries remain available for plotting.
    name : str
        Input name included in validation errors.

    Returns
    -------
    ndarray
        Two-dimensional float64 array. A vector becomes one output column.

    Raises
    ------
    ValueError
        If values are not real numeric data or are neither a vector nor a matrix.

    Notes
    -----
    Sample-major arrays store one observation per row and one quantity per column.
    The function preserves NaN and infinity so plotting can handle unavailable
    observations. Regression training uses a separate finite-data boundary.
    """
    array = _real_numeric_array(value, name)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError(f"{name} must be a one- or two-dimensional array")
    return array


def _names(values: Sequence[str] | None, count: int, symbol: str, kind: str) -> tuple[str, ...]:
    """Return validated display names or indexed default symbols.

    Parameters
    ----------
    values : sequence of str or None
        Display names, one per column. None selects the defaults.
    count : int
        Number of columns.
    symbol : str
        Letter of the default names, such as ``"x"`` for design variables.
    kind : str
        Name of the quantity in the error message, such as ``"measure"``.

    Returns
    -------
    tuple of str
        ``values`` as a tuple, or the mathematical-text symbols ``"$x_{1}$"`` through
        ``"$x_{count}$"``. The defaults are deterministic (reproducible for the same
        inputs).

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
    """Return validated zero-based column indices in increasing order, without repeats.

    Parameters
    ----------
    indices : sequence of int or None
        Selected zero-based column indices. None selects every column.
    count : int
        Number of columns.
    name : str
        Argument name used in the error messages, such as ``"measure_indices"``.

    Returns
    -------
    tuple of int
        The distinct selected indices, sorted; ``0, ..., count - 1`` for None. The order
        of the selection does not change the order of the panels.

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
    """Return a count with its noun in the singular or plural form.

    Parameters
    ----------
    number : int
        Nonnegative count.
    noun : str
        Singular noun that takes a plain ``s`` plural, such as ``"sample"``.

    Returns
    -------
    str
        Text such as ``"1 measure"`` or ``"400 samples"``.
    """
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _fit_text(r_squared: float, rmse: float) -> str:
    """Return the fit text of a cross-validation panel title.

    Parameters
    ----------
    r_squared : float
        Coefficient of determination; any float. A nonfinite value, such as ``-inf``,
        is unavailable.
    rmse : float
        Root mean squared error; any float. A nonfinite value is unavailable.

    Returns
    -------
    str
        ``"$R^2$ = <value>, RMSE = <value>"`` with three significant digits, or
        ``"$R^2 = 1 - <gap>$, RMSE = <value>"`` for ``0.995 <= r_squared < 1``. An
        unavailable value reads ``"unavailable"``.

    Notes
    -----
    Near a perfect fit, the coefficient rounds to 1.00; writing it as one minus the gap
    keeps the digits of the gap.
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
    """Return the marker area and opacity of a scatter with ``count`` points.

    Parameters
    ----------
    count : int
        Number of plotted points.

    Returns
    -------
    area : float
        Marker area in square points.
    alpha : float
        Marker opacity in ``[0, 1]``.

    Notes
    -----
    Up to :data:`_DENSE_POINTS` points, each point is drawn opaque at a readable size.
    Above it, smaller half-transparent markers keep dense regions readable: overlapping
    markers add up to a darker color, so the density stays visible.
    """
    if count <= _DENSE_POINTS:
        return 22.0, 0.9
    if count <= 200:
        return 10.0, 0.6
    return 5.0, 0.5


class _OverlayKey(tuple[Artist, ...]):
    """Legend key that draws several artists on top of each other, with one label.

    Parameters
    ----------
    artists : tuple of Artist
        Artists whose legend markers are drawn at the same place.
    label : str
        Legend text of the combined key.

    Notes
    -----
    A Matplotlib legend draws a tuple of artists with the tuple handler (``HandlerTuple``);
    with one division, the markers overlap, for example a ring with a cross inside.
    """

    label: str

    def __new__(cls, artists: tuple[Artist, ...], label: str) -> _OverlayKey:
        """Create the key.

        Parameters
        ----------
        artists : tuple of Artist
            Artists drawn on top of each other.
        label : str
            Legend text.

        Returns
        -------
        _OverlayKey
            The key.
        """
        key = super().__new__(cls, artists)
        key.label = label
        return key

    def get_label(self) -> str:
        """Return the legend text.

        No inputs.

        Returns
        -------
        str
            The label given at creation.
        """
        return self.label


class _PairKey(_OverlayKey):
    """Legend key that draws several artists side by side, with one label.

    Parameters
    ----------
    artists : tuple of Artist
        Artists whose legend markers are drawn next to each other.
    label : str
        Legend text of the combined key.

    Notes
    -----
    The legend of :func:`_figure_legend` draws this key with the tuple handler without a
    fixed division count, so each artist gets its own part of the key width.
    """


# Height in inches that a legend with a fixed row count reserves at the figure top.
_LEGEND_RESERVE: WeakKeyDictionary[Figure, float] = WeakKeyDictionary()


def _slice_figure_height(
    rows: int, panel: float, legend_rows: int, title_lines: int, footer_lines: int
) -> float:
    """Return the height of a slice figure from its parts, in inches.

    Parameters
    ----------
    rows : int
        Rows of slice panels.
    panel : float
        Side length of one square panel, in inches.
    legend_rows : int
        Rows of the legend above the panels.
    title_lines : int
        Lines of the figure title (zero for none).
    footer_lines : int
        Lines of the note under the panels.

    Returns
    -------
    float
        The legend band (0.24 inch per row plus 0.08), 0.2 inch per title line, each
        panel row with 0.5 inch for its title and tick labels, 0.45 inch for the axis
        label, and 0.2 inch per footer line. Sizing the figure from its content keeps
        the panels square at the full column width, whatever the legend and title need.
    """
    return (
        0.24 * legend_rows
        + 0.08
        + 0.2 * title_lines
        + rows * (panel + 0.5)
        + 0.45
        + 0.2 * footer_lines
    )


def _tick_label(value: float, _: object) -> str:
    """Return a tick label without trailing zeros, as mathematical text.

    Parameters
    ----------
    value : float
        Tick value.
    _ : object
        Tick position (unused; the signature of a Matplotlib tick formatter).

    Returns
    -------
    str
        ``"$0$"``, ``"$0.5$"``, ``"$-1$"``, ``"$1000.001$"``; a value that would need
        ``e`` notation uses a power of ten, as :func:`_number` writes it.
    """
    if value == 0.0:
        return "$0$"
    text = f"{value:.10g}"
    return _number(value) if "e" in text else f"${text}$"


def _general_math_tick(value: float, _position: int | None) -> str:
    """Return a tick label in the shortest general format, as mathematical text.

    Parameters
    ----------
    value : float
        Tick value.
    _position : int or None
        Tick index from Matplotlib; not needed.

    Returns
    -------
    str
        ``f"${value:g}$"``, for example ``"$0.1$"`` or ``"$100$"``.

    Notes
    -----
    A module-level function, unlike a ``lambda``, can be pickled with the figure into an
    editable figure file.
    """
    return f"${value:g}$"


def _keep_off_edges(figure: Figure) -> None:
    """Keep a small empty margin between the drawn content and the figure edges.

    Parameters
    ----------
    figure : Figure
        Figure with the constrained layout of :func:`figure_style`.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The constrained layout measures text by its glyph boxes. The subscripts of
    mathematical text, such as ``$f_{1}$`` in an axis label, can reach slightly below
    that box, so a label could touch the bottom edge of a saved figure. The layout
    rectangle leaves 1.5 % of the figure free at each edge, and below the band that
    :func:`_figure_legend` reserves for a legend with a fixed row count. The function
    also gives every default (scalar) tick formatter of the figure the format of
    :func:`_tick_label`, without trailing zeros.
    """
    # One tick format in every figure: no trailing zeros ("0", "0.5", "1"), so figures
    # with steps of one and of one half look alike.
    for axes in figure.axes:
        for coordinate_axis in (axes.xaxis, axes.yaxis, getattr(axes, "zaxis", None)):
            if coordinate_axis is not None and isinstance(
                coordinate_axis.get_major_formatter(), ScalarFormatter
            ):
                coordinate_axis.set_major_formatter(FuncFormatter(_tick_label))
    engine = figure.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        # A legend outside the layout keeps its reserved band at the top.
        top = 0.985 - _LEGEND_RESERVE.get(figure, 0.0) / figure.get_figheight()
        engine.set(rect=(0.015, 0.015, 0.97, top - 0.015))


def _figure_legend(figure: Figure, *groups: Sequence[Artist | _OverlayKey], rows: int = 0) -> None:
    """Add the legend above the axes, in the most compact layout that fits the figure.

    Parameters
    ----------
    figure : Figure
        Figure that receives the legend.
    *groups : sequence of Artist or _OverlayKey
        Labeled artists, proxy artists, or overlay keys, in display order. With more than
        one group, each group first gets its own legend column.
    rows : int, default=0
        Smallest row count of the grouped layout. A positive count also reserves a fixed
        height for the legend above the layout, so the axes size is equal across figures
        whose legends differ in length or in text height.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With several groups, the legend first tries one column per group, padded to equal
    length, so an entry keeps its column from one figure to the next (for example, regions
    and limits on the left, designs on the right). Otherwise, or when that legend is wider
    than the figure, the legend tries all entries in one row and then one column fewer,
    down to one column. The canvas renderer measures the drawn text, so the layout fits
    also with mathematical text. The legend shows scatter markers opaque and at a
    readable size, also when dense data draws them small and transparent.

    With a positive ``rows``, the legend lies outside the constrained layout, at the top
    of the figure, and the layout keeps a band of fixed height free for it: ``rows``
    times 0.24 inches plus 0.12 inches, or the drawn legend height when that is larger.
    Rows with mathematical subscripts or parentheses are slightly taller than plain rows,
    so a legend sized by its content would move the axes by a few pixels between figures.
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
            columnspacing=1.4,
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
            columnspacing=1.4,
        )
        legend.set_in_layout(False)
        drawn = legend.get_window_extent().height / figure.dpi
        _LEGEND_RESERVE[figure] = max(0.24 * rows + 0.12, drawn + 0.06)
        _keep_off_edges(figure)
    if legend is not None:
        for key in legend.legend_handles:
            if isinstance(key, PathCollection):
                key.set_alpha(1.0)
                key.set_sizes([max(float(np.max(key.get_sizes(), initial=0.0)), 24.0)])


def plot_data_scatter_full(
    design_samples: ArrayLike,
    measures: ArrayLike,
    *,
    skip_lower_triangle: bool = True,
    pairs: str = "all",
    design_variable_names: Sequence[str] | None = None,
    measure_names: Sequence[str] | None = None,
    scatter_options: dict[str, object] | None = None,
) -> Figure:
    """Plot every design-variable/measure pair in a compact scatter matrix.

    Parameters
    ----------
    design_samples, measures : array_like
        Real numeric vectors or sample-major (one row per sample) matrices with equal
        row counts. Vectors are promoted to one-column matrices. NaN and infinite
        values pass validation and reach Matplotlib unchanged.
    skip_lower_triangle : bool, default=True
        Leave out self-comparisons and the redundant lower half when true; when
        false, leave out only self-comparisons. Used only with ``pairs="all"``.
    pairs : {"all", "measure_variable"}, default="all"
        ``"all"`` plots every pair of data columns. ``"measure_variable"`` plots only
        each measure against each design variable, in a grid with one row per measure
        and one column per design variable: the pairs that a surrogate learns, in a
        smaller figure, for example for one column of a paper.
    design_variable_names, measure_names : sequence of str, optional
        Display labels with one entry per corresponding data column. The defaults are
        the symbols ``$x_{1}$``, ``$x_{2}$``, ... for design variables and ``$f_{1}$``,
        ``$f_{2}$``, ... for measures.
    scatter_options : dict, optional
        Keyword properties overriding the default marker size, color, and opacity for
        every :meth:`Axes.scatter` call.

    Returns
    -------
    matplotlib.figure.Figure
        Newly created figure with a square grid layout. ``figure.axes`` holds one axes
        per plotted pair, in row-major grid order. The unused grid cells hold no axes.

    Raises
    ------
    ValueError
        If the data are not real numeric vectors or matrices, the row counts differ,
        a name sequence has the wrong length, or ``pairs`` is not a listed value.

    Notes
    -----
    Combine design and measure columns in one scatter grid. Leave out self-comparisons
    and the configured redundant triangle to reduce repeated views.

    A scatter matrix shows pairs of data columns as point plots. Opacity controls how
    transparent the markers appear.
    The caller receives the new figure and is responsible for closing it.

    The panels of one grid column show the same horizontal quantity, and the panels of
    one grid row the same vertical quantity, so each column shares its horizontal axis and
    each row its vertical axis. Only the outer panels carry axis labels and tick labels:
    in the default upper triangle, the top panel of each column and the rightmost panel
    of each row, so that no label takes room between the panels (the lowest panel of each
    column repeats the tick labels below it); in the full grid, the
    lowest panel of each column and the leftmost panel of each row carry the tick
    labels, and each empty diagonal cell names its data column (as in a pairs plot); the
    name is figure text, not an axes. The empty lower
    triangle states the sample, design-variable, and measure counts. A narrow empty track
    separates the design-variable block from the measure block, and the panels of a measure
    against a design variable have a light blue-grey background, because they show the
    response that a surrogate learns. The figure grows
    with the grid, about 1.3 inches per panel, so that many columns stay readable. Above
    40 samples, the markers become smaller and half transparent, so that dense regions
    show their density.

    A grid specification (GridSpec) defines the cells, and the function adds an axes only
    to a used cell. With ``k`` data columns and the default upper triangle, the grid has
    ``(k - 1)**2`` cells and ``k * (k - 1) / 2`` used cells. An empty cell draws nothing,
    so the picture is the same as with hidden axes in every cell, while the figure
    creates and lays out fewer axes. With 9 columns, the default grid creates 36 axes
    instead of 64.
    """

    designs = _matrix(design_samples, "design_samples")
    outputs = _matrix(measures, "measures")
    if designs.shape[0] != outputs.shape[0]:
        raise ValueError("design samples and measures must have matching rows")
    x_names = _names(design_variable_names, designs.shape[1], "x", "design variable")
    y_names = _names(measure_names, outputs.shape[1], "f", "measure")
    if pairs not in {"all", "measure_variable"}:
        raise ValueError("pairs must be all or measure_variable")
    if pairs == "measure_variable":
        return _measure_variable_matrix(designs, outputs, x_names, y_names, scatter_options)
    data = np.column_stack((designs, outputs))
    names = (*x_names, *y_names)
    column_count = data.shape[1]
    grid_size = column_count - int(skip_lower_triangle)
    # Each used cell as (data row index, data column index, grid row, grid column).
    cells = [
        (y_index, x_index, y_index, x_index - int(skip_lower_triangle))
        for y_index in range(column_count)
        for x_index in range(column_count)
        if y_index != x_index and not (skip_lower_triangle and y_index > x_index)
    ]
    cells = [cell for cell in cells if cell[2] < grid_size and 0 <= cell[3] < grid_size]
    # The upper triangle is labeled on its full outer edges, the top row and the right
    # column; the full grid on its bottom row and left column.
    pick_row, pick_column = (min, max) if skip_lower_triangle else (max, min)
    label_row = {column: pick_row(c[2] for c in cells if c[3] == column) for *_, column in cells}
    label_column = {row: pick_column(c[3] for c in cells if c[2] == row) for _, _, row, _ in cells}
    # The lowest panel of each column repeats the horizontal tick labels of the upper
    # triangle, so a value can be read without looking up to the top row.
    bottom_row = {column: max(c[2] for c in cells if c[3] == column) for *_, column in cells}
    area, alpha = _point_style(data.shape[0])
    options = _with_defaults(
        {"s": area, "alpha": alpha, "color": _PREDICTION_COLOR},
        scatter_options or {},
    )
    # A narrow empty track separates the design-variable block from the measure block: the
    # grid row and the grid column where the first measure begins.
    variable_count = designs.shape[1]
    row_split = variable_count
    column_split = variable_count - int(skip_lower_triangle)
    split_rows = 0 < row_split < grid_size
    split_columns = 0 < column_split < grid_size
    side = max(4.8, 1.1 + 1.3 * grid_size + 0.25 * (split_rows or split_columns))
    with plt.rc_context(cast(Any, figure_style())):
        figure = plt.figure(figsize=(side, side))
        try:
            heights = [1.0] * grid_size
            widths = [1.0] * grid_size
            if split_rows:
                heights.insert(row_split, _BLOCK_GAP)
            if split_columns:
                widths.insert(column_split, _BLOCK_GAP)
            grid = figure.add_gridspec(
                len(heights), len(widths), height_ratios=heights, width_ratios=widths
            )
            column_axes: dict[int, Axes] = {}
            row_axes: dict[int, Axes] = {}
            for y_index, x_index, row, column in cells:
                axis = figure.add_subplot(
                    grid[
                        row + int(split_rows and row >= row_split),
                        column + int(split_columns and column >= column_split),
                    ],
                    sharex=column_axes.get(column),
                    sharey=row_axes.get(row),
                )
                column_axes.setdefault(column, axis)
                row_axes.setdefault(row, axis)
                if (x_index < variable_count) != (y_index < variable_count):
                    # A light tint marks the panels of a measure against a design variable.
                    axis.set_facecolor(_RESPONSE_PANEL_COLOR)
                axis.scatter(data[:, x_index], data[:, y_index], **options)
                # At most three round ticks per axis keep the labels of narrow panels apart.
                axis.xaxis.set_major_locator(MaxNLocator(nbins=2, steps=_TICK_STEPS, min_n_ticks=3))
                axis.yaxis.set_major_locator(MaxNLocator(nbins=2, steps=_TICK_STEPS, min_n_ticks=3))
                axis.tick_params(labelsize=10.5 if grid_size > 3 else 12.0)
                # A closed frame, because labels sit on the top or right side of some panels.
                for spine in axis.spines.values():
                    spine.set_visible(True)
                axis.tick_params(top=True, right=True, labelbottom=False, labelleft=False)
                if row == label_row[column]:
                    # The full grid names each column on its diagonal cell instead.
                    if skip_lower_triangle:
                        axis.set_xlabel(names[x_index])
                    axis.tick_params(
                        labeltop=skip_lower_triangle, labelbottom=not skip_lower_triangle
                    )
                    axis.xaxis.set_label_position("top" if skip_lower_triangle else "bottom")
                if skip_lower_triangle and row == bottom_row[column] != label_row[column]:
                    axis.tick_params(labelbottom=True)
                if column == label_column[row]:
                    if skip_lower_triangle:
                        axis.set_ylabel(names[y_index])
                    axis.tick_params(
                        labelright=skip_lower_triangle, labelleft=not skip_lower_triangle
                    )
                    axis.yaxis.set_label_position("right" if skip_lower_triangle else "left")
            if not skip_lower_triangle and variable_count < column_count:
                figure.supxlabel(
                    f"{_count(data.shape[0], 'sample')}, "
                    f"{_count(designs.shape[1], 'design variable')}, "
                    f"{_count(outputs.shape[1], 'measure')}\n"
                    "tinted: measure against design variable",
                    fontsize=11.0,
                    color=NEUTRAL_COLOR,
                )
            if not skip_lower_triangle:
                # The empty diagonal cell of each data column holds its name: the column
                # of the cell gives the horizontal quantity of its panels, and the row the
                # vertical quantity, as in a pairs plot.
                for index, name in enumerate(names):
                    if index not in column_axes or index not in row_axes:
                        continue
                    # The text takes its horizontal position from the panels of the
                    # column and its vertical position from the panels of the row, so it
                    # lies at the center of the empty cell without an axes of its own.
                    figure.text(
                        0.5,
                        0.5,
                        name,
                        transform=blended_transform_factory(
                            column_axes[index].transAxes, row_axes[index].transAxes
                        ),
                        ha="center",
                        va="center",
                        fontsize=13.0,
                    )
            if skip_lower_triangle and grid_size > 1:
                # The empty lower triangle holds a short description of the data.
                figure.text(
                    0.06,
                    0.06,
                    f"{_count(data.shape[0], 'sample')}\n"
                    f"{_count(designs.shape[1], 'design variable')}\n"
                    f"{_count(outputs.shape[1], 'measure')}\n"
                    "tinted: measure against\ndesign variable",
                    ha="left",
                    va="bottom",
                    color=NEUTRAL_COLOR,
                    fontsize=11.0,
                )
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
        Figure with one axes per measure and design variable, in row-major order. The
        panels of a row share the vertical axis and those of a column the horizontal
        axis; only the left column and the bottom row carry labels. A line under the
        panels states the sample, design-variable, and measure counts.
    """
    rows, columns = outputs.shape[1], designs.shape[1]
    area, alpha = _point_style(designs.shape[0])
    options = _with_defaults(
        {"s": area, "alpha": alpha, "color": _PREDICTION_COLOR}, scatter_options or {}
    )
    figure_size = (max(4.8, 1.2 + 1.6 * columns), max(3.6, 1.4 + 1.6 * rows))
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
            figure.supxlabel(
                f"{_count(designs.shape[0], 'sample')}, "
                f"{_count(columns, 'design variable')}, {_count(rows, 'measure')}",
                fontsize=11.0,
                color=NEUTRAL_COLOR,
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
    """Compare observed and held-out predictions for every output measure.

    Parameters
    ----------
    result : CrossValidationResult
        Validation record containing aligned true measures and held-out
        predictions.
    measure_names : sequence of str, optional
        One display label per output column. The defaults are the symbols ``$f_{1}$``,
        ``$f_{2}$``, ...
    show_reference_line : bool, default=True
        True draws a dotted identity line (exact prediction) spanning the finite observed
        and predicted values for each output, and the zero line of the residual panels.
    show_metrics : bool, default=True
        True writes the out-of-fold coefficient of determination (:math:`R^2`) and root
        mean squared error (RMSE) above each panel, so the text never covers a point:
        the pooled metrics of ``result.metrics``, or, with ``panels="per-fold"``, the
        metrics of the panel's fold from ``result.fold_metrics``. The legend label states
        the sample and fold counts.
    show_residuals : bool, default=False
        True adds a residual panel below each observed-versus-predicted panel. It plots
        the held-out error, predicted minus observed, against the observed value, on the
        same horizontal axis.
    panels : {"pooled", "per-fold"}, default="pooled"
        Panel layout. ``"pooled"`` draws one panel per measure with the held-out rows of
        all folds. ``"per-fold"`` draws one panel per measure and fold, with the rows
        whose ``result.fold_index`` equals that fold; the folds are the sorted distinct
        values of ``result.fold_index``, and a panel title starts with ``"fold <k + 1>"``
        for the zero-based fold ``k``. All panels of one measure share one range, so the
        folds compare directly. Cost: the figure holds the measure count times the fold
        count of panels, and twice that with ``show_residuals``.
    max_columns : int, default=3
        Largest number of measures per figure row, at least one. One gives a single
        column of panels, for example for one column of a paper. With
        ``panels="per-fold"``, it is the largest number of fold panels per row, and each
        measure starts a new row.
    scatter_options : dict, optional
        Keyword properties overriding the default prediction-point style, in every panel.
    reference_line_options : dict, optional
        Keyword properties overriding the default identity-line style.

    Returns
    -------
    matplotlib.figure.Figure
        Newly created figure containing one observed-versus-predicted axes per output
        measure (``"pooled"``) or per measure and fold (``"per-fold"``, ordered by
        measure, then by fold), at most ``max_columns`` per row, and a legend above the
        axes. With ``show_residuals``, each of these axes is followed in ``figure.axes``
        by its residual axes.

    Raises
    ------
    ValueError
        If the result arrays are not real numeric data, ``measure_names`` has the
        wrong length, or ``max_columns`` is below one. If ``panels`` is not ``"pooled"``
        or ``"per-fold"``. With ``panels="per-fold"``: if the result has no held-out
        row, or, with ``show_metrics``, if ``result.fold_metrics`` does not hold one
        record per fold (its length must be the largest fold index plus one).
    TypeError
        If ``max_columns`` is not an integer.

    Notes
    -----
    Pair each observation with its held-out prediction for the same output. The identity
    line marks exact prediction and makes residual deviations visible.

    A held-out prediction uses a model fitted without that observation's validation
    group.
    The identity line marks equal observed and predicted responses. Both axes of a panel
    have the same range and the same scale, so the distance of a point from the line is
    its prediction error in the same units on both axes. The metrics are the
    out-of-fold values that :func:`~designoptpy.surrogate.validation.cross_validate`
    computed, including any diagnostic weights of that call; the plot does not compute
    them again. A metric that is not finite shows as "unavailable".

    The per-fold layout shows each fold's own held-out rows and metrics. Fold metrics
    show how much the out-of-fold error varies from one fold to another: a fold whose
    validation rows lie in a region that the other folds do not cover can have a much
    larger error. A pooled metric averages over all folds and hides that spread. The
    folds of one measure share one range, so a fold with larger errors looks wider
    around the identity line.

    A residual is the held-out prediction minus the observation. The residual panel
    enlarges the vertical scale of the errors, so it shows patterns that the identity
    line hides: a trend with the observed value (a bias at high or low responses) or a
    spread that grows with the response. Its vertical range is symmetric about zero. The
    caller is responsible for closing the returned figure.
    """

    truth = _matrix(result.true_measures, "true_measures")
    predictions = _matrix(result.predictions, "predictions")
    count = truth.shape[1]
    names = _names(measure_names, count, "f", "measure")
    column_limit = validate_integer(max_columns, "max_columns", minimum=1)
    if panels not in ("pooled", "per-fold"):
        raise ValueError("panels must be pooled or per-fold")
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
    panel_height = 3.1 + (1.9 if show_residuals else 0.0)
    figure_size = (
        (5.0, 5.4 + (1.6 if show_residuals else 0.0))
        if count == 1 and not per_fold
        else (0.6 + 3.3 * columns, 0.7 + panel_height * rows)
    )
    # About one tick interval per 0.6 inch of panel side, from three to seven, so a wide
    # single panel gets finer ticks than a narrow one in a row of three.
    panel_side = figure_size[0] / columns - 0.9
    tick_intervals = int(min(7, max(3, round(panel_side / 0.6))))
    area, alpha = _point_style(truth.shape[0])
    sample_note = f"{_count(truth.shape[0], 'sample')}, {_count(folds.size, 'fold')}"
    point_options = _with_defaults(
        {
            "s": area * 1.2,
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
                height_ratios=[1.0, 0.5] * rows if show_residuals else None,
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
                # Four intervals at most keep narrow panels readable; at least three ticks
                # keep a wide range from showing only two.
                axis.xaxis.set_major_locator(
                    MaxNLocator(nbins=tick_intervals, steps=_TICK_STEPS, min_n_ticks=3)
                )
                axis.yaxis.set_major_locator(
                    MaxNLocator(nbins=tick_intervals, steps=_TICK_STEPS, min_n_ticks=3)
                )
                # The metrics sit above the panel, so they never cover a point: the pooled
                # metrics, or those of the panel's own fold.
                title = "" if fold is None else f"fold {fold + 1}"
                if show_metrics:
                    metrics = result.metrics if fold is None else result.fold_metrics[fold]
                    fit = _fit_text(float(metrics.r_squared[index]), float(metrics.rmse[index]))
                    title = fit if fold is None else f"{title}: {fit}"
                if title:
                    axis.set_title(title, fontsize=11.0, color=NEUTRAL_COLOR)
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
                residual_axis.set_box_aspect(0.5)
                residual_axis.yaxis.set_major_locator(
                    MaxNLocator(nbins=3, steps=_TICK_STEPS, symmetric=True)
                )
                if bottom:
                    residual_axis.set_xlabel(f"observed {name}")
                if left:
                    residual_axis.set_ylabel(f"error in {name}")
            if handles:
                _figure_legend(figure, handles)
            if show_residuals:
                # The residual panels share one definition, stated once under the panels.
                figure.supxlabel(
                    "error = held-out prediction $-$ observation",
                    fontsize=11.0,
                    color=NEUTRAL_COLOR,
                )
            figure.align_ylabels()
            _keep_off_edges(figure)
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
    """Plot one-variable sections through the training-data centroid.

    Parameters
    ----------
    model : SurrogateModel
        Fitted model retaining sample-major (one row per sample) design and measure arrays.
    interpolation_points : int, default=100
        Number of coordinates in each one-variable section; must be at least two.
    design_variable_names, measure_names : sequence of str, optional
        Display labels with one entry per design or measure column (all columns, also
        the unselected ones). The defaults are the symbols ``$x_{1}$``, ... and
        ``$f_{1}$``, ...
    line_options : dict, optional
        Keyword properties overriding the default style of the prediction lines.
    show_uncertainty : bool, default=True
        True shades the band of two predicted standard deviations around each section
        when the model's ``predict`` returns standard deviations. False, or a model
        without them, draws the mean only.
    variable_indices, measure_indices : sequence of int, optional
        Zero-based design-variable and measure columns to plot, for example a few
        columns for a figure of one paper column. None (the default) plots every column.
        The panels follow the column order; the order of a selection does not change
        it. The unselected design variables stay at the training centroid.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with one axes for each selected measure/design-variable pair, one row per
        measure and one column per design variable, and a legend above the axes. Each
        axes contains the predicted centroid section, the optional uncertainty band, and
        the projected training data.

    Raises
    ------
    RuntimeError
        If the model has not retained fitted design and measure data.
    ValueError
        If ``interpolation_points`` is below two, a name sequence has the wrong
        length, or a selection is empty or holds an index outside the columns.
    TypeError
        If a selected index is not an integer.

    Notes
    -----
    Hold all other design coordinates at the training centroid while varying one
    coordinate across its observed range. Overlay training points projected onto that
    coordinate and output.

    The centroid is the mean training coordinate in each dimension. A section varies one
    coordinate while fixing all others.
    Projected training points show that coordinate and response while omitting the
    remaining coordinates. A projected point can therefore lie far from a correct section:
    its other coordinates differ from the centroid. With one design variable, the points
    are the training data themselves.

    The band spans the predicted mean plus and minus two standard deviations. For a
    Gaussian marginal prediction, it holds the response with a probability of about 95 %.
    The figure names the kind of uncertainty that the model reports: response
    uncertainty includes observation noise, and latent uncertainty excludes it. With
    one panel, the axes title states this kind and the largest band
    half-width, so that a band too narrow to see is not mistaken for a missing one; with
    several panels, a line under the panels states the largest half-width per measure
    and the kind. The
    band needs the full ``predict`` call; without it, the function uses the cheaper
    mean-only prediction where the model provides one. The legend names the projected
    training data "other variables vary": their distance from a section is not a
    prediction error.

    Panels of one row share their vertical axis and panels of one column their horizontal
    axis, so the sections of one measure are directly comparable. The figure grows with
    the panel count. The caller is responsible for closing the returned figure.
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
    figure_size = (
        (6.4, 4.8) if single else (max(6.4, 1.2 + 2.0 * columns), max(4.8, 1.4 + 1.8 * rows))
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
                    fontsize=11.0,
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
                    fontsize=11.0,
                    color=NEUTRAL_COLOR,
                )
            _figure_legend(figure, handles)
            figure.align_ylabels()
            _keep_off_edges(figure)
            return figure
        except BaseException:
            plt.close(figure)
            raise


def _first_color(
    style: dict[str, object], keys: tuple[str, ...]
) -> tuple[float, float, float, float] | None:
    """Return the first color of a surface style, for its rings and legend key.

    Parameters
    ----------
    style : dict
        Matplotlib properties of a surface collection.
    keys : tuple of str
        Property names that can hold the face color, in order of precedence, aliases
        included.

    Returns
    -------
    tuple of float or None
        Red, green, blue, and opacity of the first color. A sequence of colors gives its
        first entry. None when the style has no face color, when it is ``None``, or when
        it is ``"none"`` or an empty sequence (no visible face).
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
        An empty line collection with the color, line style, and line width of the
        style. The collection parses these properties as a contour set does, including
        sequences, arrays, ``"none"``, and the aliases ``color``, ``linestyle``, ``ls``,
        and ``linewidth``. A missing color gives the neutral dark grey.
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
    """Return a comparison such as ``"$f_{1} < 0.300$"`` as one piece of mathematical text.

    Parameters
    ----------
    name : str
        Display name of the measure; a name in ``$...$`` joins the formula.
    operator : str
        ``"<"`` or ``">"``.
    value : float
        Right-hand side.

    Returns
    -------
    str
        One formula when the name is mathematical text, so the spacing around the
        operator is that of a formula. Otherwise the plain name followed by the operator
        and the value as mathematical text. The operator is always mathematical text,
        because the Computer Modern text font has no ``<`` sign.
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
        Red, green, and blue channels of the rings.
    spans : ndarray of shape (2,)
        Side lengths of the design-space box in the first two coordinates. The view
        draws the box as a cube, so a side length maps to the same drawn length.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each ring is the contour of ``volume`` at ``level`` on one plane of constant third
    coordinate, found with the contour generator of Matplotlib (contourpy). The part of a
    ring on the camera side of its center is drawn above the surfaces; the far part is
    drawn faint and below them. The axes draw in the stated order, not by depth, so this
    split gives the correct depth cue for rings around a convex inner surface. The near
    side is found in box units (each coordinate divided by its box side), as drawn, so
    the split does not depend on the units of the design variables. The planes are the
    interior points of seven evenly spaced levels, so rings lie on up to five planes.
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
) -> None:
    """Draw where an isosurface meets the six faces of the grid box.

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
        Color of a cap that closes the region below ``level`` on each face. None draws
        no cap.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A surface that leaves the box ends at the box faces; its open edge would otherwise
    look like a hole in the surface. On each face, the cut is the contour of the face
    values at ``level``, found with the contour generator of Matplotlib (contourpy).
    The cuts are grey, so they differ from the colored contour rings of the surface.
    The lines are thin and drawn below the markers; on the three faces turned away from
    the camera they are fainter, because the surfaces lie in front of them.

    A cap fills the part of a face where the values lie below ``level``, with the filled
    contours of contourpy, holes included; a face that lies wholly below ``level`` is
    filled completely. For the lower-limit surface, this part is the cut face of the
    region predicted to violate the limit, so the region reads as a closed solid instead
    of an open shell with a hole.
    """
    from contourpy import contour_generator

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


def _draw_cuboid(axis: Axes3D, lower: np.ndarray, upper: np.ndarray) -> None:
    """Draw the twelve edges of a box as thin dotted grey lines.

    Parameters
    ----------
    axis : mpl_toolkits.mplot3d.axes3d.Axes3D
        Three-dimensional axes with explicit drawing order.
    lower, upper : ndarray of shape (3,)
        Opposite corners of the box.

    Returns
    -------
    None
        No return value.
    """
    corners = np.array(
        [[upper[i] if (k >> i) & 1 else lower[i] for i in range(3)] for k in range(8)], dtype=float
    )
    for first in range(8):
        for bit in range(3):
            second = first | (1 << bit)
            if second != first:
                segment = corners[[first, second]]
                axis.plot(*segment.T, color="#808080", linestyle=":", linewidth=0.8, zorder=0.4)


def _limit_violation(
    values: np.ndarray, lower: float | np.ndarray, upper: float | np.ndarray
) -> np.ndarray:
    """Return which response values violate inclusive lower and upper limits.

    Parameters
    ----------
    values : ndarray
        Response values of one measure.
    lower, upper : float or ndarray
        Inclusive limits, one value or one per column of ``values``; an infinite limit
        never binds.

    Returns
    -------
    ndarray of bool
        True where a value lies below ``lower`` or above ``upper``. NaN is never a
        violation.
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
        Lower and upper corners of the queried box, which stays white. None greys the
        whole box (nothing is predicted there).

    Returns
    -------
    None
        No return value.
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
    """Draw the training range of a two-dimensional map as a dotted outline.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        Axes of the map.
    lower, upper : ndarray
        Training extrema; the first two coordinates are drawn.

    Returns
    -------
    matplotlib.patches.Patch
        The legend key of the outline, ``"training range"``.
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

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        Two-dimensional axes of the map.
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
        Edge colors of the drawn contours, under ``"lower"`` and ``"upper"``. A limit
        that the prediction does not reach has no entry.

    Notes
    -----
    The region below the lower or above the upper limit gets a light red fill and a
    separate, stronger red hatch. The hatch, not the fill, separates this region from
    the grey "not predicted" region also in grayscale.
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
        Edge colors of drawn contours by side, from :func:`_draw_limit_map`. A color left
        to Matplotlib (``colors=None`` picks a colormap color) is read back from them.
    unpredicted : bool
        True adds the key of the grey "not predicted" region.

    Returns
    -------
    list of Artist
        The violation hatch (when a limit is finite), one key per finite limit, and the
        optional grey key. Every finite limit has a key, also when no contour is drawn,
        so the legend keeps its size from one iteration to the next.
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
                label="not predicted (outside training)",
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
        Two- or three-dimensional axes; the columns of the design arrays are its
        coordinates.
    training : ndarray of shape (n_training, n_coordinates)
        Training designs of the model.
    violates : ndarray of bool, shape (n_training,)
        True for a training design whose observed value violates a limit of the measure.
    selected : ndarray of shape (n_selected, n_coordinates)
        Designs selected in the iteration.
    training_style, evaluated_style : dict
        Scatter properties of the training and the selected designs.

    Returns
    -------
    training_points, crosses, selected_points : PathCollection
        The three scatter artists. Markers on a face of the design box stay whole
        (``clip_on=False``).

    Notes
    -----
    A red cross inside the training circle marks an observed violation of this
    measure's limits: such a design is bad. A white halo keeps the cross visible on the
    red hatch.

    An empty scatter keeps the default clipping: Matplotlib draws one marker at the
    figure corner for an unclipped scatter without points.
    """
    plot_axis = cast(Any, axis)
    depth = {"depthshade": False} if training.shape[1] == 3 else {}

    def unclipped(designs: np.ndarray) -> dict[str, bool]:
        """Return ``clip_on=False`` for designs to draw, and nothing for no designs.

        Parameters
        ----------
        designs : ndarray
            Designs of one scatter, one row per design.

        Returns
        -------
        dict
            ``{"clip_on": False}`` when there is at least one design, else empty.
        """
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

    Parameters
    ----------
    collection : PathCollection
        Scatter artist with one marker per entry of ``hidden``.
    hidden : ndarray of bool
        True for a marker behind the surface.
    color : ndarray of shape (3,)
        Red, green, and blue of the surface.
    alpha : float
        Strength of the color blend, in ``[0, 1]``.
    opacity : float, default=1.0
        Factor of the opacity of a hidden marker; zero hides it.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A surface of opacity ``alpha`` in front of a marker shows ``alpha * surface +
    (1 - alpha) * marker``. The markers are drawn over the surfaces, so the function
    applies this blend to their face and edge colors: a hidden marker looks as if seen
    through the surface. Invisible colors (opacity zero, such as an open face) stay.

    The colors are read with the two-dimensional :class:`PathCollection` methods, in
    marker order. A three-dimensional scatter returns its colors in drawing (depth) order,
    which is not defined before the first draw.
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
    """Return the pre-update model of a learning record and its training designs.

    Parameters
    ----------
    result : TopDownActiveLearningResult
        Result that holds ``record`` and the optional ``final_checkpoint``.
    record : TopDownIteration
        One round record of ``result.iterations``.

    Returns
    -------
    tuple of (SurrogateModel, ndarray) or None
        The snapshot model and its training designs, shape ``(n_training, n_dimensions)``.
        None when no snapshot is available.

    Notes
    -----
    The snapshot is ``record.model_before_update``. When the record keeps none, and
    ``result.final_checkpoint`` belongs to the same iteration number, the snapshot of the
    checkpoint is used: a sparse policy with ``retain_final=True`` can keep the state
    before the final update only there, because rounds without a novel design can follow
    that update. A snapshot model without training designs counts as missing, because
    the plotted query box and the training markers need them.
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

    Parameters
    ----------
    model : SurrogateModel
        Snapshot model. A model with ``predict_mean`` skips its uncertainty step.
    rows : ndarray of shape (n_rows, n_dimensions)
        Grid designs, at least one row.
    batch_size : int or None
        Largest number of rows per model call; None predicts all rows in one call.
    measure_count : int
        Number of outputs that the result records; every batch must have this width.

    Returns
    -------
    ndarray of shape (n_rows, measure_count)
        Finite predicted means, row ``i`` for grid row ``i``.

    Raises
    ------
    ValueError
        If a batch is not a :class:`~designoptpy.surrogate.Prediction`, has another row
        count than its query, or another column count than ``measure_count``. A
        nonfinite mean already raises when the model builds its ``Prediction``.

    Notes
    -----
    With batches, a model that returned a wrong row count could shift the rows of the
    later batches without an error. Each batch is therefore checked before the next one
    is predicted.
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
        Entry ``p`` belongs to ``result.iterations[p]``: the rows of
        ``result.initial_designs`` (none when it is None), followed by the
        ``selected_designs`` of every earlier record, in record order. Shape
        ``(n_observed, dimension)``.

    Notes
    -----
    This reconstruction uses measured coordinates only. It includes rejected designs (a
    signed infinite response), which the training designs of a model leave out. After
    :func:`~designoptpy.surrogate.train_top_down_mapping` resumes a fitted model,
    ``initial_designs`` is an empty matrix, so the rows then hold only the designs of
    earlier rounds.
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
        Matplotlib figure properties, applied with :meth:`Figure.set`; None applies none.
    figures : list of Figure
        Figures of the call. The new figure is appended before the properties are
        applied, so a bad property closes it with the other figures of the call.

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
    """Return the legend key of a map region that is grey because no snapshot exists.

    No inputs.

    Returns
    -------
    matplotlib.patches.Patch
        The grey key of :func:`_shade_unpredicted`, labeled
        ``"not predicted (no model snapshot)"``.
    """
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
    """Plot every selected measure/iteration boundary from top-down active learning.

    Parameters
    ----------
    result : TopDownActiveLearningResult
        Completed result retaining a two- or three-dimensional design space,
        measures, limits, and iteration records.
    interpolation_points : int, default=80
        Number of query coordinates per design dimension used for the
        two-dimensional limit contours, also in each slice; must be at least two. The
        model predicts ``interpolation_points**2`` designs per snapshot (and per slice).
        Tradeoff: a smaller value costs less and draws the contours with visible straight
        segments near sharp bends.
    isosurface_points : int, default=21
        Number of query coordinates per design dimension used for the
        three-dimensional limit isosurfaces; must be at least two. The default
        is smaller than ``interpolation_points`` because the level set is
        extracted cell by cell with marching tetrahedra.
    training_options, evaluated_options : dict, optional
        Scatter properties for model training designs and newly evaluated
        designs, respectively. They replace the defaults: grey open circles for the
        training designs and yellow diamonds for the new designs.
    lower_boundary_options, upper_boundary_options : dict, optional
        Artist properties used for finite lower and upper limits: contour
        properties in two dimensions and in slices, and surface-collection properties
        in the three-dimensional view. They replace the defaults described in the
        notes; a caller face color for the upper limit fills the surface with that color
        and draws its rings in it.
    plot_domain : {"training", "design_space"}, default="training"
        Region where the model is queried: the training extrema of each snapshot or the
        full design-space box, consistently in 2-D/3-D. The view always shows the full
        design-space box; with ``"training"``, the two-dimensional view and the slices
        grey the part outside the training extrema, where nothing is predicted. With
        ``"design_space"``, the two-dimensional view draws the training extrema as a
        dotted outline ("training range"), so extrapolation beyond them stays visible.
    measure_indices : sequence of int, optional
        Zero-based output columns to plot. None (the default) plots every output.
    iterations : sequence of int, optional
        Iteration numbers, as stored in ``TopDownIteration.iteration``, to plot. None
        (the default) plots the records whose round evaluated at least one design, and
        every record that keeps a model snapshot. A round without a novel design has no
        update and no new state, so the default leaves it out. An explicitly selected
        record is always drawn, also without designs or snapshot.
    design_variable_names : sequence of str, optional
        Axis labels, one per design variable. The defaults are ``$x_{1}$``, ...
    measure_names : sequence of str, optional
        Display names, one per output column, used in titles and legends. The defaults
        are ``$f_{1}$``, ...
    equal_aspect : bool or None, default=None
        True draws one unit of the two plotted design variables with the same length, so
        that a circle stays a circle; False fills the axes. None (the default) selects
        True when the longer side of the plotted box is at most three times the shorter
        side. Two-dimensional maps and slices only.
    slices : int or None, default=None
        Three dimensions only. None (the default) draws the three-dimensional view with
        limit isosurfaces. A positive integer ``k`` draws ``k`` two-dimensional maps
        instead: sections at fixed values of the third design variable, at the centers
        of ``k`` equal slabs of its range. Each map shows the training and selected
        designs of its slab.
    max_columns : int, default=3
        Slice figures only: the largest number of slice panels per row, at least one.
        The figure keeps its 6.4-inch width, so fewer columns give larger panels in a
        taller figure, for example 2 to inspect individual designs.
    maximum_figures : int, default=512
        Largest number of figures that one call may create, a positive integer. The
        call raises before any figure, prediction, or warning when the selected
        measures times the selected records exceed it. Each open figure keeps its
        artists in memory until the caller closes it, and a long run keeps one record
        per round, so the default selection asks for one figure per round and measure.
        Select fewer records or measures, or raise the limit.
    figure_options : mapping or None, default=None
        Matplotlib figure properties applied with :meth:`Figure.set` to every figure
        that the call creates, immediately after its creation, for example
        ``{"dpi": 72}``. None applies none.
    prediction_batch_size : int or None, default=10000
        Largest number of grid designs per model call, a positive integer. None predicts
        the grid of one map, slice, or volume in one call. The option bounds the working
        memory of each call, not the cached grid predictions. The results agree with one
        call up to floating-point rounding, because a model can group the arithmetic of
        different row counts differently.

    Returns
    -------
    tuple of matplotlib.figure.Figure
        One newly created figure per selected measure and selected record. A record
        with a model snapshot shows the predicted boundaries; a record without one gives
        an observation-only figure (see the notes). The figures are ordered by measure,
        then by iteration in the order of ``result.iterations``; the order of a selection
        does not change this order, and a repeated entry adds no figure. Zero selected
        figures give an empty tuple without a warning. The title starts with
        ``"Iteration <number>: <measure name>"``, followed by ``", model before the
        update"`` or ``", model snapshot unavailable"``, and states the design count; it
        is the title of ``figure.axes[0]``: the axes of a single map or view, or the
        empty header axes above the panels of a slice figure.

    Raises
    ------
    ValueError
        If resolutions, plot_domain, or the design dimension are invalid, or if
        ``result.iterations`` is empty (a run with ``retain_trace=False`` or zero
        rounds), or if a model snapshot holds zero training designs ("progress snapshots
        must hold at least one training design"). If a measure index lies outside the
        output columns, if an iteration number matches no record, if a name sequence has
        the wrong length, if ``slices``, ``max_columns``, ``maximum_figures``, or
        ``prediction_batch_size`` is below one, or if the selection requests more than
        ``maximum_figures`` figures.
        Also if a prediction batch is not a ``Prediction``, has another row count than
        its query, or another column count than ``result.measures``.
    TypeError
        If a measure index, an iteration number, ``slices``, ``max_columns``,
        ``maximum_figures``, or ``prediction_batch_size`` is not an integer, or if
        ``figure_options`` is not a mapping or None.

    Warns
    -----
    MissingModelSnapshotWarning
        Once per call, when at least one selected record has no model snapshot. The
        message names the sorted iteration numbers of these records.

    Notes
    -----
    Both dimensional routes use the same selected plot domain. Retain full
    models or model checkpoints during training to draw progress boundaries.
    If rendering fails, close figures created here. The caller owns returned figures.
    All checks, the selection, and the figure budget come before the first figure,
    the first prediction, and the warning.
    The call creates one figure for each selected output and each selected record.
    Each snapshot predicts ``interpolation_points**2`` (two dimensions),
    ``slices * interpolation_points**2`` (slices), or ``isosurface_points**3`` grid
    designs once, in consecutive batches of at most ``prediction_batch_size`` rows,
    and the cache keeps these predictions until the call returns. Each batch must hold
    one finite row per query design and one column per output of ``result.measures``;
    it is checked before the next batch is predicted, because a wrong row count would
    otherwise shift the rows of later batches without an error.
    Unselected snapshots are not predicted, and unselected outputs get no isosurface
    extraction. A selection therefore reduces the figure count, the open-figure memory,
    and the plotting work in proportion.

    The function uses each retained pre-update model to predict finite response limits
    over the selected plotting domain. It shows the training designs of the model and the
    new evaluations of that iteration. The snapshot of a record is its
    ``model_before_update``. When that is None and ``result.final_checkpoint`` has the
    same iteration number, the snapshot of the checkpoint is used: a sparse policy with
    ``retain_final=True`` can keep the state before the final update only there. A
    snapshot without training designs counts as missing. The function reuses each
    record's grid and complete prediction across output plots. Storing these
    intermediate results for reuse is caching; it avoids repeated predictions within
    this plotting call.

    A record without a model snapshot (sparse retention, ``METRICS_ONLY``, or a round
    without an update) gives an observation-only figure, which calls no model. Its
    observed designs are the rows of ``result.initial_designs`` followed by the
    selected designs of every earlier record of ``result.iterations``; they take the
    training style with the legend label ``"observed design"`` (a ``label`` in
    ``training_options`` still wins), and the selected designs keep their diamonds. The
    two-dimensional map and every slice are grey over the whole design-space box
    (``"not predicted (no model snapshot)"``); the three-dimensional view shows the
    empty design-space cube and the note ``"no model snapshot: no predicted boundary"``.
    ``plot_domain`` has no effect there, and no observed-violation cross is drawn,
    because the reconstructed designs carry no aligned measures. The reconstruction has
    two limits: it includes rejected designs (a signed infinite response), which the
    training designs of a model leave out, and after
    :func:`~designoptpy.surrogate.train_top_down_mapping` resumes a fitted model,
    ``initial_designs`` is an empty matrix, so only the designs of earlier rounds
    appear. Observations locate the measured designs, but a fitted boundary needs the
    model state before the update, so the figure cannot reconstruct it.

    Each figure shows one measure and the model before the update of that iteration.
    The predicted lower-limit boundary is blue and dashed, and the predicted
    upper-limit boundary is purple and solid. In a two-dimensional map, the region where
    the model predicts a violation of either limit of this measure is hatched in red: a
    design there is predicted to be bad, because a bad design violates at least one
    requirement. The unhatched region meets the limits of this measure only; other
    measures can still make a design there bad. Training designs are grey open
    circles; a red cross with a white halo inside a circle marks an observed value that
    violates a limit of this measure (a bad design). The designs that the model
    selected in this iteration, for any measure, are yellow diamonds. The limits are
    inclusive. The view is the design-space box; markers on its faces are drawn whole.
    The legend lists every finite limit in every iteration, so the axes keep their
    place from one iteration to the next; regions and limits fill its left column and
    designs its right column. The "not predicted" grey is darker than the hatched
    region on average, so the two regions differ also in grayscale.

    In the three-dimensional view, the lower-limit surface is a filled, shaded blue
    surface. The upper-limit surface is a faint flat fill with contour rings on up to
    five horizontal planes, so the two differ also without color and the lower surface
    stays visible. Where a surface leaves the design box, a thin line marks its cut on
    the box faces. The legend states the violated side as an inequality, such as
    "violated where f < 0.300". The markers are drawn over the surfaces. A training
    ring that lies behind the shaded surface, as seen from the initial camera, is tinted
    toward the surface tone, as if seen through it, and a legend key shows a dimmed ring
    with a dimmed cross ("behind the solid surface"); a mark in front keeps
    its legend look. Hidden crosses and diamonds lose
    their white halo and recede toward the surface tone but keep their hue, so their
    meaning does not change with depth. The tint is at least
    60 % strong, more than the surface opacity, so that it stays visible at print size.
    The faint upper-limit fill hides no marker. Rotating the figure interactively does
    not update the tint. The box is drawn as a cube.

    A slice is a section of the three-dimensional prediction at one value of the third
    design variable, drawn like a two-dimensional map. A slice figure shows where the
    boundaries lie inside the box, which the isosurface view shows only in projection.
    The designs of a slab are projected onto its slice, so their distance from a
    boundary in the map is approximate. Each slice predicts its own grid, so ``k``
    slices cost ``k`` times the predictions of one two-dimensional map. With
    ``plot_domain="training"``, a slice outside the training range of the third
    variable is grey: nothing is predicted there.

    An isosurface contains points with the same response value. Marching tetrahedra
    splits grid cells into four-corner solids.
    A snapshot is an independent saved model copy; checkpoints retain such copies at
    selected rounds.
    Artists are Matplotlib plot objects whose properties control appearance.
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
    if plot_domain not in {"training", "design_space"}:
        raise ValueError("plot_domain must be training or design_space")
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
                    # The title of a slice figure is narrower than the figure, and the figure
                    # grows with its title lines, so the long second line breaks there.
                    separator = ";\n" if use_slices else "; "
                    title = (
                        f"Iteration {record.iteration}: {measure_name}, model snapshot "
                        f"unavailable\n{_count(observed.shape[0], 'observed design')} from the "
                        f"initial data and earlier rounds{separator}no predicted boundary"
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
                title = f"Iteration {record.iteration}: {measure_name}, model before the update"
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
                    # A map of two design variables or a cube: a square figure.
                    figure = _new_figure(figure_size("square"), figure_options, figures)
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
                    axis.set_title(f"{title}\n{counts}", fontsize=12.0)
                    _figure_legend(
                        figure,
                        handles[:region_count],
                        handles[region_count:],
                        # Fixed rows keep the axes size equal across measures: the regions
                        # column holds the hatch, two limits, and the "not predicted" key.
                        rows=4,
                    )
        for figure in figures:
            _keep_off_edges(figure)
        return tuple(figures)
    except BaseException:
        for figure in figures:
            plt.close(figure)
        raise


def _frame_map(axis: Axes, box_lower: np.ndarray, box_upper: np.ndarray, square: bool) -> None:
    """Set the view of a two-dimensional map to the design-space box, with a closed frame.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        Axes of the map.
    box_lower, box_upper : ndarray
        Corners of the design-space box; the first two coordinates are drawn.
    square : bool
        True draws one unit of both coordinates with the same length.

    Returns
    -------
    None
        No return value.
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
    """Add the three-dimensional axes of a progress view: the design-space cube and camera.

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
        Axes with an explicit drawing order (``computed_zorder=False``), the box as
        limits, the camera of the progress views (elevation 24 degrees, azimuth -55
        degrees), the box drawn as a cube, at most four round ticks per axis, and light
        pane grids.

    Notes
    -----
    The limits, the cube, and the camera fix the projection, which the depth test of
    :func:`_hidden_behind` reads, so they are set before any marker is drawn.
    """
    # Light pane grids stay behind the surfaces and markers.
    with plt.rc_context({"grid.color": "#e3e3e3", "grid.linewidth": 0.6}):
        axis = cast(Axes3D, figure.add_subplot(111, projection="3d", computed_zorder=False))
    plot_axis = cast(Any, axis)
    plot_axis.set_xlim(float(box_lower[0]), float(box_upper[0]))
    plot_axis.set_ylim(float(box_lower[1]), float(box_upper[1]))
    plot_axis.set_zlim(float(box_lower[2]), float(box_upper[2]))
    plot_axis.view_init(elev=_VIEW_ELEVATION, azim=_VIEW_AZIMUTH)
    # A cube for the design box, and at most four round ticks per axis, so that the tick
    # labels of neighbouring axes do not collide.
    plot_axis.set_box_aspect((1.0, 1.0, 1.0), zoom=0.92)
    for coordinate_axis in (plot_axis.xaxis, plot_axis.yaxis, plot_axis.zaxis):
        coordinate_axis.set_major_locator(MaxNLocator(nbins=3, steps=_TICK_STEPS))
    plot_axis.set_zlabel(x_names[2])
    # The tick labels of the second axis sit a little further out, so they stay apart from
    # those of the first axis at the shared bottom corner.
    plot_axis.yaxis.set_tick_params(pad=7.0)
    plot_axis.yaxis.labelpad = 12.0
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
    """Draw the observation-only progress figure of a record without a model snapshot.

    Parameters
    ----------
    box : tuple of two ndarray
        Lower and upper corners of the design-space box, with two or three coordinates.
    designs : tuple of two ndarray
        Observed designs (the initial designs and the selected designs of earlier
        records) and the selected designs of the record, one row per design.
    design_styles : tuple of dict
        Scatter properties of the observed and of the selected designs.
    x_names : tuple of str
        Display names of the design variables.
    square : bool
        Two dimensions: True draws one unit of both coordinates with the same length.
    title : str
        Axes title, two lines.
    figure_options : mapping or None
        Caller figure properties, applied right after the figure is created.
    figures : list of Figure
        Figures of the call; the new figure is appended at once, so a later error closes
        it.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with one axes. Two dimensions: the design-space box, grey everywhere,
        with the legend key ``"not predicted (no model snapshot)"``. Three dimensions:
        the design-space cube without surfaces and the note
        ``"no model snapshot: no predicted boundary"`` under the axes. Both show the
        observed designs and the selected designs, and the legend keeps the row
        reservation of the predicted figures, so the axes keep their size.

    Notes
    -----
    The figure calls no model. The observed designs carry no aligned measures, so no
    observed-violation cross is drawn, and nothing is predicted, so ``plot_domain`` has
    no effect.
    """
    box_lower, box_upper = box
    observed, selected = designs
    dimension = box_lower.shape[0]
    figure = _new_figure(figure_size("square"), figure_options, figures)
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
            "no model snapshot: no predicted boundary", fontsize=10.0, color=NEUTRAL_COLOR
        )
    points, _, chosen = _draw_designs(
        axis, observed, np.zeros(observed.shape[0], dtype=bool), selected, *design_styles
    )
    axis.set_xlabel(x_names[0])
    axis.set_ylabel(x_names[1])
    # The second title line is long; with many observed designs it wraps instead of
    # leaving the figure.
    axis.set_title(title, fontsize=12.0, wrap=True)
    # The fixed rows of the predicted figures keep the axes size equal across iterations.
    _figure_legend(figure, regions, [points, chosen], rows=4)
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

    Parameters
    ----------
    predict : callable or None
        Predicted means of every output for a matrix of grid designs, from the
        pre-update model of the iteration (in checked row batches). None draws the
        observation-only figure of a record without a model snapshot: no prediction,
        every slice grey.
    record_index : int
        Key of the record in ``cache``.
    cache : dict
        Slice predictions per record: the grid and, per slice, the predicted outputs
        (None for a slice outside the queried range). Filled on first use; not used
        without ``predict``.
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
        Training designs (observed designs without ``predict``), their observed-violation
        flags, and the selected designs.
    design_styles : tuple of dict
        Scatter properties of the training (or observed) and the selected designs.
    x_names : tuple of str
        Display names of the three design variables.
    measure_name : str
        Display name of the measure.
    unpredicted : bool
        True greys the part of each slice outside the queried box and reserves the
        fourth legend row of the grey key.
    square : bool
        True draws one unit of both map coordinates with the same length.
    title : str
        Figure title.
    figure_options : mapping or None
        Caller figure properties, applied right after the figure is created.
    figures : list of Figure
        Figures of the call; the new figure is appended at once, so a later error
        closes it.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with one map axes per slice, at most ``max_columns`` per row, in
        increasing order of the third design variable, and a legend above them.

    Notes
    -----
    The slab edges divide the box range of the third design variable into ``count``
    equal parts, and each slice lies at the center of its slab. A design belongs to the
    slab that contains its third coordinate; the upper box face belongs to the last slab.
    Without ``predict``, the legend holds the grey key
    ``"not predicted (no model snapshot)"`` and the two design keys, and the footer keeps
    only its first clause, because no region is predicted.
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
        (
            6.4,
            _slice_figure_height(
                rows,
                panel,
                4 if unpredicted else 3,
                title.count("\n") + 1,
                footer_lines=footer.count("\n") + 1,
            ),
        ),
        figure_options,
        figures,
    )
    # A thin header row holds the figure title, so that the constrained layout places it
    # between the legend and the panels.
    grid = figure.add_gridspec(rows + 1, columns, height_ratios=[0.02, *([1.0] * rows)])
    header = figure.add_subplot(grid[0, :])
    header.axis("off")
    header.set_title(title, fontsize=12.0)
    # The projection caveat lies under the panels, in its own layout row.
    figure.supxlabel(footer, fontsize=10.0, color=NEUTRAL_COLOR)
    # Wider gaps keep the end tick labels of neighbouring panels apart.
    engine = figure.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(wspace=0.08)
    axes: list[Axes] = []
    for index in range(count):
        row, column = divmod(index, columns)
        axes.append(
            figure.add_subplot(
                grid[row + 1, column],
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
            fontsize=10.0,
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
        markers.append(_OverlayKey((points, crosses), f"observed {measure_name} violation (bad)"))
    markers.append(chosen)
    _figure_legend(figure, regions, markers, rows=4 if unpredicted else 3)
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
    """Draw the three-dimensional view: limit isosurfaces, rings, and tinted designs.

    Parameters
    ----------
    figure : Figure
        Empty figure that receives the axes.
    handles : list
        Legend keys; the function appends one key per finite limit.
    predict : callable
        Predicted means of every output for a matrix of grid designs, from the
        pre-update model of the iteration (in checked row batches).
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
        Legend handles of the training points, crosses, and selected points of
        :func:`_draw_designs`: copies made before the depth cue, so the keys show the
        plain marks; the axes hold the faded originals.
    unreached : list of str
        ``"lower limit"`` and ``"upper limit"`` for each finite limit whose surface the
        prediction does not reach in the prediction range.

    Notes
    -----
    Only a surface of at least 20 % opacity (the shaded lower-limit surface by default)
    hides markers; the faint upper-limit fill does not. Every hidden mark (ring, cross,
    diamond) follows one rule, see :func:`_recede`: a dimmed core and a thin light halo,
    both in tones of the surface. The caller adds the legend key of :func:`_depth_key`.
    The axes use an explicit drawing order (``computed_zorder=False``), so the markers
    lie on top of the surfaces. The limits, the cube box, and the camera are set before
    the markers, because the depth test of :func:`_hidden_behind` uses the final
    projection.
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
        # Where the surface leaves the design box, its cut edge on the box faces is drawn,
        # so the opening reads as a cut, not as a hole.
        # The shaded lower-limit region gets caps where the prediction range cuts it.
        _draw_box_cuts(
            plot_axis,
            grids,
            volume,
            float(limit),
            None if rings or opacity <= 0.0 else (*darker_color(to_hex(face), 0.85), opacity),
        )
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
    note = "grey outline: where a surface meets a side of the prediction range"
    if np.any(query[0] > box_lower) or np.any(query[1] < box_upper):
        # The model is queried only inside the training range; its box is drawn dotted, so
        # a surface that ends there reads as cut, not as open.
        _draw_cuboid(plot_axis, query[0], query[1])
        note = (
            "grey outline: where a surface meets the dotted box "
            "(prediction range = training extrema)"
        )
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
    # The legend shows the dimmed marks (a key, see _depth_key); the note explains the cuts.
    figure.supxlabel(note, fontsize=10.0, color=NEUTRAL_COLOR)
    return legend_artists, unreached


def _depth_key(lower_style: dict[str, object]) -> _PairKey:
    """Return the legend key of the depth cue: a dimmed ring and a dimmed cross.

    Parameters
    ----------
    lower_style : dict
        Surface properties of the lower-limit surface; its face color sets the tones.

    Returns
    -------
    _PairKey
        A ring and a cross side by side, in the colors that a hidden training design and
        a hidden observed violation take, labeled
        ``"behind the solid surface"`` (the shaded lower-limit surface; the short label
        keeps the legend in two columns).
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
        None replaces ``collection`` with a scatter of the marks in front. An array keeps
        ``collection`` with its hidden marks made transparent, so it still holds every
        position; True marks a design that another mark covers (a cross over a ring), so
        its hidden mark is not drawn again.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A hidden mark is a two-tone mark: its colors are blended 50 % toward a dark tone of
    the surface (40 % of its color), and a thin halo in a light tone of the surface (30 %
    of its color, 70 % white) replaces any white halo: 1.6 points around a ring, 2.2
    points around a cross or a diamond. The dark core contrasts with the
    lit part of the surface and the light halo with its shaded part, so the mark stays
    visible everywhere; both tones belong to the surface, so the mark reads as seen
    through it. The hue stays (red reddish, yellow yellowish, grey grey).
    """
    if not np.any(hidden):
        return

    def rows(mask: np.ndarray) -> dict[str, object]:
        """Return the style with per-mark values limited to the rows of a mask.

        Parameters
        ----------
        mask : ndarray of bool
            One entry per row of ``positions``.

        Returns
        -------
        dict
            ``style`` with each per-mark array (sizes, line widths, or one color per mark)
            replaced by its rows in ``mask``; a single value stays.
        """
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

    Parameters
    ----------
    result : TopDownActiveLearningResult
        Completed result with a design space and a final model. Any design dimension.
    evaluation_points : int, default=4000
        Number of uniformly random designs in the design-space box at which every model
        snapshot and the final model are compared; at least one. Tradeoff: the share is
        a Monte Carlo estimate with a standard error of at most ``50 / sqrt(n)``
        percentage points (0.8 for the default); a larger value is more accurate and
        costs proportionally more predictions per snapshot.
    measure_indices : sequence of int, optional
        Zero-based output columns to compare. None (the default) takes every output
        with at least one finite limit.
    measure_names : sequence of str, optional
        Display names, one per output column. The defaults are ``$f_{1}$``, ...
    seed : int, default=0
        Seed of the random comparison designs; the same seed gives the same figure.

    Returns
    -------
    matplotlib.figure.Figure
        Newly created figure with two axes that share the iteration axis, and a legend
        above them. ``figure.axes[0]`` holds the changed-status share in percent, one line
        per compared measure plus one for all of them together when several are compared.
        ``figure.axes[1]`` holds the number of designs evaluated in each round, colored by
        the round kind.

    Raises
    ------
    ValueError
        If the result has no design space or no final model, if it completed rounds but
        holds no round records (trained with ``retain_trace=False``), if
        ``evaluation_points`` is below one, if a measure selection is empty or outside
        the output columns, or if a name sequence has the wrong length.
    TypeError
        If ``evaluation_points``, ``seed``, or a measure index is not an integer.

    Notes
    -----
    The upper panel answers whether the learned boundary has stopped moving. For each
    model snapshot (the model before the update of a round), the function predicts the
    measures at the comparison designs and classifies each design: it meets the limits
    of a measure, or it violates them. The panel plots the percentage of comparison
    designs whose class differs from the class that the final model predicts. A curve
    that falls to zero and stays there means that later updates no longer change the
    predicted region; a late rise means that an update moved the boundary. The line
    "combined" uses the combined class, which meets all compared limits or not. The
    vertical axis spans 0 to 100 % on a symmetric logarithmic scale: linear from zero
    to the resolution (one comparison design, ``100 / evaluation_points`` percent,
    drawn as a dotted line) and logarithmic above it, so a change of a few designs late
    in the run stays visible next to a large early change. The title states the status
    of the last snapshot: settled only when no comparison design differs (the share lies
    below the resolution, which is one design), otherwise not settled with the share that
    still differs. With several measures, the status is the combined status, and the
    title names each measure whose own last share is at or above the resolution, with that
    share, on further lines (three measures per line). The status uses the last snapshot
    only, so an earlier swing of one design is visible in the curve, not in the title.
    The comparison designs are uniform in the box, so the percentage estimates the share
    of the design-space volume. A round without a snapshot leaves a gap. A comparison
    design with a nonfinite prediction is left out of that round's share.

    The lower panel shows how many designs each round evaluated: a filled yellow bar for a
    limit round (designs near a predicted boundary) and an open bar with a purple outline
    and dot hatch for an exploration round (designs in unexplored regions), so the kinds
    differ by fill and texture, not only by color. These item colors come after the blue and cyan
    of the first two measure lines above; grey stays for references. Above 40 rounds,
    steps replace the bars. The panel title states the initial design count.

    The final model is the reference, not the truth: zero disagreement means that the
    model stopped changing, not that it is correct. Compare with held-out data, for
    example with :func:`plot_cross_validation_predictions`, to judge the accuracy.
    The caller is responsible for closing the returned figure.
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
        """Return the violation class and its availability at the comparison designs.

        Parameters
        ----------
        model : SurrogateModel
            Fitted model to classify with.

        Returns
        -------
        violates, available : ndarray of bool, shape (n_points, n_compared)
            Predicted violation of each compared measure, and whether the prediction is
            finite.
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
        # Two histories over the rounds: a golden landscape.
        figure = plt.figure(figsize=figure_size("landscape"))
        try:
            share_axis, count_axis = figure.subplots(
                2, 1, sharex=True, gridspec_kw={"height_ratios": [1.6, 1.0]}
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
                    markersize=4.5,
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
                    label="combined (meets all compared limits)",
                    zorder=1.5,
                )
                handles.append(line)
            # One comparison design is the smallest nonzero share: the resolution. A
            # symmetric logarithmic scale (linear below the resolution, logarithmic above)
            # shows the full range from 0 to 100 % and keeps small late changes visible.
            resolution = 100.0 / sample_count
            share_axis.set_yscale("symlog", linthresh=resolution, linscale=0.6)
            # Zero lies a little above the frame, so a zero line stays visible.
            share_axis.set_ylim(-0.3 * resolution, 100.0)
            share_axis.yaxis.set_major_locator(
                FixedLocator(
                    [0.0, *(value for value in (0.1, 1.0, 10.0, 100.0) if value >= resolution)]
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
            # Two short slanted strokes on the vertical axis mark the change from the linear
            # part (zero to the resolution) to the logarithmic part.
            mark = blended_transform_factory(share_axis.transAxes, share_axis.transData)
            for offset in (0.35, 0.65):
                height = offset * resolution
                share_axis.plot(
                    [-0.012, 0.012],
                    [height * 0.8, height * 1.2],
                    transform=mark,
                    color="black",
                    linewidth=0.8,
                    clip_on=False,
                )
            handles.append(floor)
            share_axis.set_ylabel("status differs from model\nafter last update ($\\%$)")
            # The last snapshot tells whether the boundary settled before the last update.
            reference = combined if len(columns) > 1 else shares[:, 0] if columns else combined
            finite_last = reference[np.isfinite(reference)]
            # The status line names its subject: the combined status with several measures.
            subject = "combined status" if len(columns) > 1 else "status"

            def share_text(share: float) -> str:
                """Return a share as a design count and a percentage when it is a count.

                Parameters
                ----------
                share : float
                    Finite percentage of differing comparison designs.

                Returns
                -------
                str
                    ``"1 of 4000 (0.025 %)"`` when ``share`` is a whole number of the
                    ``sample_count`` comparison designs (every prediction was finite);
                    otherwise the percentage alone, because some designs were left out.
                """
                count = share * sample_count / 100.0
                percent = f"${share:.3g}$ $\\%$"
                if abs(count - round(count)) <= 1e-6:
                    return f"{round(count)} of {sample_count} ({percent})"
                return percent

            if finite_last.size == 0:
                settled = "no snapshot compared"
            elif finite_last[-1] < resolution:
                settled = f"{subject} settled: last snapshot below the resolution"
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
                # The measures go on further lines, three per line, so the title stays
                # within the figure width for any number of measures.
                settled += "\n" + "\n".join(
                    ", ".join(moving[start : start + 3]) for start in range(0, len(moving), 3)
                )
            share_axis.set_title(
                f"share of {sample_count} random designs (stability, not accuracy)\n"
                "scale: linear below the resolution, logarithmic above\n"
                f"{settled}",
                fontsize=11.0,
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
            # Limit rounds are filled bars. Exploration rounds are open bars: a white face
            # with a dark purple outline and dot hatch (not the diagonal hatch of predicted
            # violations). The round kinds then differ by fill and texture, not only by
            # color, and the open bars carry no pink mass that could read as "bad".
            for kind, chosen, color, hatch, fill in (
                ("limit round", limit_rounds, _LIMIT_ROUND_COLOR, None, 0.5),
                ("exploration round", ~limit_rounds, _EXPLORATION_ROUND_COLOR, "..", 0.0),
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
            count_axis.set_ylabel("designs evaluated\nin the round")
            # The snapshot of round k is the model before its update; the reference is the
            # model after the last update, so even the last snapshot can differ from it.
            count_axis.set_xlabel("iteration $k$ (snapshot: model before the update of round $k$)")
            count_axis.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
            if numbers.size:
                count_axis.set_xlim(float(numbers[0]) - 0.6, float(numbers[-1]) + 0.6)
            count_axis.set_title(
                f"{_count(initial, 'initial design')}, then "
                f"{_count(int(np.sum(evaluated)), 'evaluated design')} in "
                f"{_count(numbers.size, 'round')}",
                fontsize=11.0,
                color=NEUTRAL_COLOR,
            )
            figure.align_ylabels()
            _figure_legend(figure, handles)
            _keep_off_edges(figure)
            return figure
        except BaseException:
            plt.close(figure)
            raise
