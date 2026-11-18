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

from collections.abc import Sequence
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import to_rgba, to_rgba_array
from matplotlib.figure import Figure
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import ArrayLike

from designoptpy.core.plotting.level_sets import marching_tetrahedra
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    NEUTRAL_COLOR,
    PHASE_COLOR,
    darker_color,
    figure_style,
    item_color,
)
from designoptpy.core.validation import validate_integer
from designoptpy.surrogate.boundary_plotting import (
    _SURFACE_STYLE,
    _number,
    _oriented_triangles,
    _with_defaults,
)
from designoptpy.surrogate.model_protocols import (
    SurrogateModel,
    _mean_prediction,
    _real_numeric_array,
)
from designoptpy.surrogate.top_down import TopDownActiveLearningResult
from designoptpy.surrogate.validation import CrossValidationResult

# Above this many points, a scatter uses small, half-transparent markers so that dense
# regions stay readable and single points stay visible.
_DENSE_POINTS = 40
# Camera of the three-dimensional progress view, in degrees.
_VIEW_ELEVATION = 24.0
_VIEW_AZIMUTH = -55.0
# Hatch of the predicted violation region: the red of bad designs, 55 % opaque.
_HATCH_COLOR = (*to_rgba(BAD_COLOR)[:3], 0.55)
# Round tick steps: ticks fall on multiples of 1, 2, 2.5, or 5 times a power of ten.
_TICK_STEPS = [1.0, 2.0, 2.5, 5.0, 10.0]
# Colors of the two predicted limit boundaries of the progress view: blue for the lower
# limit and purple for the upper limit. Neither color means good or bad.
_LOWER_LIMIT_COLOR = item_color(0)
_UPPER_LIMIT_COLOR = item_color(3)
# Color of the prediction lines and of the data points of the matrix views.
_PREDICTION_COLOR = item_color(0)
# Color of the designs selected in a learning iteration (yellow, with a darker edge).
_SELECTED_COLOR = item_color(2)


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
        Smallest row count of the grouped layout. A fixed count keeps the legend height,
        and so the axes size, equal across figures whose groups differ in length.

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
                Line2D([], [], linestyle="none", label="") for _ in range(rows - len(group))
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
            handler_map={_OverlayKey: HandlerTuple(ndivide=1)},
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
        false, leave out only self-comparisons.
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
        or a name sequence has the wrong length.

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
    of each row, so that no label takes room between the panels; in the full grid, the
    lowest panel of each column and the leftmost panel of each row. The empty lower
    triangle states the sample, design-variable, and measure counts. The figure grows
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
    area, alpha = _point_style(data.shape[0])
    options = _with_defaults(
        {"s": area, "alpha": alpha, "color": _PREDICTION_COLOR},
        scatter_options or {},
    )
    side = max(4.8, 1.1 + 1.3 * grid_size)
    with plt.rc_context(cast(Any, figure_style())):
        figure = plt.figure(figsize=(side, side))
        try:
            grid = figure.add_gridspec(grid_size, grid_size)
            column_axes: dict[int, Axes] = {}
            row_axes: dict[int, Axes] = {}
            for y_index, x_index, row, column in cells:
                axis = figure.add_subplot(
                    grid[row, column],
                    sharex=column_axes.get(column),
                    sharey=row_axes.get(row),
                )
                column_axes.setdefault(column, axis)
                row_axes.setdefault(row, axis)
                axis.scatter(data[:, x_index], data[:, y_index], **options)
                # At most three round ticks per axis keep the labels of narrow panels apart.
                axis.xaxis.set_major_locator(MaxNLocator(nbins=2, steps=_TICK_STEPS))
                axis.yaxis.set_major_locator(MaxNLocator(nbins=2, steps=_TICK_STEPS))
                axis.tick_params(labelsize=10.5 if grid_size > 3 else 12.0)
                # A closed frame, because labels sit on the top or right side of some panels.
                for spine in axis.spines.values():
                    spine.set_visible(True)
                axis.tick_params(top=True, right=True, labelbottom=False, labelleft=False)
                if row == label_row[column]:
                    axis.set_xlabel(names[x_index])
                    axis.tick_params(
                        labeltop=skip_lower_triangle, labelbottom=not skip_lower_triangle
                    )
                    axis.xaxis.set_label_position("top" if skip_lower_triangle else "bottom")
                if column == label_column[row]:
                    axis.set_ylabel(names[y_index])
                    axis.tick_params(
                        labelright=skip_lower_triangle, labelleft=not skip_lower_triangle
                    )
                    axis.yaxis.set_label_position("right" if skip_lower_triangle else "left")
            if skip_lower_triangle and grid_size > 1:
                # The empty lower triangle holds a short description of the data.
                figure.text(
                    0.06,
                    0.06,
                    f"{_count(data.shape[0], 'sample')}\n"
                    f"{_count(designs.shape[1], 'design variable')}\n"
                    f"{_count(outputs.shape[1], 'measure')}",
                    ha="left",
                    va="bottom",
                    color=NEUTRAL_COLOR,
                    fontsize=11.0,
                )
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
        and predicted values for each output.
    show_metrics : bool, default=True
        True writes the out-of-fold coefficient of determination (:math:`R^2`) and root
        mean squared error (RMSE) of ``result.metrics`` into each panel.
    scatter_options : dict, optional
        Keyword properties overriding the default prediction-point style.
    reference_line_options : dict, optional
        Keyword properties overriding the default identity-line style.

    Returns
    -------
    matplotlib.figure.Figure
        Newly created figure containing one observed-versus-predicted axes per
        output measure, at most three per row, and a legend above the axes.

    Raises
    ------
    ValueError
        If the result arrays are not real numeric data, or ``measure_names`` has the
        wrong length.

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
    them again. A metric that is not finite shows as "unavailable". The caller is
    responsible for closing the returned figure.
    """

    truth = _matrix(result.true_measures, "true_measures")
    predictions = _matrix(result.predictions, "predictions")
    count = truth.shape[1]
    names = _names(measure_names, count, "f", "measure")
    columns = min(count, 3)
    rows = -(-count // columns)
    figure_size = (5.0, 5.4) if count == 1 else (0.6 + 3.3 * columns, 0.7 + 3.1 * rows)
    area, alpha = _point_style(truth.shape[0])
    point_options = _with_defaults(
        {
            "s": area * 1.2,
            "alpha": alpha,
            "color": _PREDICTION_COLOR,
            "label": "held-out prediction",
            "zorder": 2,
        },
        scatter_options or {},
    )
    line_options: dict[str, object] = {
        "color": NEUTRAL_COLOR,
        "linestyle": ":",
        "linewidth": 1.4,
        "label": "exact prediction (predicted = observed)",
        "zorder": 1,
    }
    line_options.update(reference_line_options or {})
    with plt.rc_context(cast(Any, figure_style())):
        figure, axes = plt.subplots(rows, columns, squeeze=False, figsize=figure_size)
        try:
            for unused in axes.ravel()[count:]:
                figure.delaxes(unused)
            handles: list[Artist] = []
            folds = np.unique(np.asarray(result.fold_index)).size
            sample_note = f"{_count(truth.shape[0], 'sample')}, {_count(folds, 'fold')}"
            for index, name in enumerate(names):
                axis = axes.ravel()[index]
                points = axis.scatter(truth[:, index], predictions[:, index], **point_options)
                if index == 0:
                    handles.append(points)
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
                        if index == 0:
                            handles.append(line)
                    axis.set_xlim(low - pad, high + pad)
                    axis.set_ylim(low - pad, high + pad)
                    axis.set_aspect("equal", adjustable="box")
                axis.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=_TICK_STEPS))
                axis.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=_TICK_STEPS))
                if show_metrics:
                    # A nonfinite metric, such as R^2 = -inf, is reported as unavailable.
                    r_squared = float(result.metrics.r_squared[index])
                    rmse = float(result.metrics.rmse[index])
                    r_squared = r_squared if np.isfinite(r_squared) else float("nan")
                    rmse = rmse if np.isfinite(rmse) else float("nan")
                    # Near a perfect fit, R^2 rounds to 1.00; writing it as 1 minus the gap
                    # keeps the digits of the gap.
                    fit = (
                        f"$R^2 = 1 - {_number(1.0 - r_squared).strip('$')}$"
                        if 0.995 <= r_squared < 1.0
                        else f"$R^2$ = {_number(r_squared)}"
                    )
                    axis.text(
                        0.04,
                        0.96,
                        f"{fit}\nRMSE = {_number(rmse)}\n{sample_note}",
                        transform=axis.transAxes,
                        ha="left",
                        va="top",
                        fontsize=11.0,
                        color=NEUTRAL_COLOR,
                        path_effects=[withStroke(linewidth=3.0, foreground="white")],
                    )
                axis.set_xlabel(f"observed {name}")
                axis.set_ylabel(f"predicted {name}")
            if handles:
                _figure_legend(figure, handles)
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
) -> Figure:
    """Plot one-variable sections through the training-data centroid.

    Parameters
    ----------
    model : SurrogateModel
        Fitted model retaining sample-major (one row per sample) design and measure arrays.
    interpolation_points : int, default=100
        Number of coordinates in each one-variable section; must be at least two.
    design_variable_names, measure_names : sequence of str, optional
        Display labels with one entry per design or measure column. The defaults are the
        symbols ``$x_{1}$``, ... and ``$f_{1}$``, ...
    line_options : dict, optional
        Keyword properties overriding the default style of the prediction lines.
    show_uncertainty : bool, default=True
        True shades the band of two predicted standard deviations around each section
        when the model's ``predict`` returns standard deviations. False, or a model
        without them, draws the mean only.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with one axes for each measure/design-variable pair, one row per measure
        and one column per design variable, and a legend above the axes. Each axes
        contains the predicted centroid section, the optional uncertainty band, and the
        projected training data.

    Raises
    ------
    RuntimeError
        If the model has not retained fitted design and measure data.
    ValueError
        If ``interpolation_points`` is below two, or a name sequence has the wrong
        length.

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
    The legend names the kind of uncertainty that the model reports: response
    uncertainty includes observation noise, and latent uncertainty excludes it. With
    one panel, the axes title states this kind and the largest band
    half-width, so that a band too narrow to see is not mistaken for a missing one. The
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
    rows, columns = measures.shape[1], designs.shape[1]
    single = rows == 1 and columns == 1
    figure_size = (
        (6.4, 4.8) if single else (max(6.4, 1.2 + 2.0 * columns), max(4.8, 1.4 + 1.8 * rows))
    )
    options: dict[str, object] = {"linewidth": 1.8, "color": _PREDICTION_COLOR, "zorder": 3}
    options.update(line_options or {})
    area, alpha = _point_style(designs.shape[0])
    if columns == 1:
        # The points are the training data themselves, so they are drawn opaque.
        area, alpha = max(area, 16.0), 0.9
    with plt.rc_context(cast(Any, figure_style())):
        figure, axes = plt.subplots(
            rows, columns, squeeze=False, sharex="col", sharey="row", figsize=figure_size
        )
        try:
            center = np.mean(designs, axis=0)
            handles: list[Artist] = []
            # Largest band half-width per measure, and the legend entry of the band.
            widest: dict[int, float] = {}
            band_handle: Artist | None = None
            kind = ""
            for variable_index, variable_name in enumerate(x_names):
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
                for measure_index, measure_name in enumerate(y_names):
                    axis = axes[measure_index, variable_index]
                    first = variable_index == 0 and measure_index == 0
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
                            label=(
                                "prediction $\\pm 2$ standard deviations"
                                + (f" ({kind})" if kind and not single else "")
                            )
                            if first
                            else "_nolegend_",
                        )
                        if first:
                            handles.append(band)
                            band_handle = band
                    line_label = (
                        "prediction"
                        if columns == 1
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
                            if columns == 1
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
                    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=_TICK_STEPS))
                    if measure_index == rows - 1:
                        axis.set_xlabel(variable_name)
                    if variable_index == 0:
                        axis.set_ylabel(measure_name)
            if band_handle is not None and single:
                # One panel: a note under the legend states how wide the band gets, so a
                # band too narrow to see still reads as computed, not as missing.
                axes[0, 0].set_title(
                    f"band half-width at most {_number(widest[0])}"
                    + (f"; band {kind}" if kind else ""),
                    fontsize=11.0,
                    color=NEUTRAL_COLOR,
                )
            _figure_legend(figure, handles)
            figure.align_ylabels()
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


def _limit_violation(values: np.ndarray, lower: float, upper: float) -> np.ndarray:
    """Return which response values violate inclusive lower and upper limits.

    Parameters
    ----------
    values : ndarray
        Response values of one measure.
    lower, upper : float
        Inclusive limits; an infinite limit never binds.

    Returns
    -------
    ndarray of bool
        True where a value lies below ``lower`` or above ``upper``. NaN is never a
        violation.
    """
    with np.errstate(invalid="ignore"):
        return (values < lower) | (values > upper)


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
) -> tuple[Figure, ...]:
    """Plot every selected measure/iteration boundary from top-down active learning.

    Parameters
    ----------
    result : TopDownActiveLearningResult
        Completed result retaining a two- or three-dimensional design space,
        measures, limits, and iteration records.
    interpolation_points : int, default=80
        Number of query coordinates per design dimension used for the
        two-dimensional limit contours; must be at least two. The model predicts
        ``interpolation_points**2`` designs per snapshot. Tradeoff: a smaller value
        costs less and draws the contours with visible straight segments near sharp bends.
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
        properties in two dimensions and surface-collection properties in three. They
        replace the defaults described in the notes; a caller face color for the upper
        limit fills the surface with that color and draws its rings in it.
    plot_domain : {"training", "design_space"}, default="training"
        Region where the model is queried: the training extrema of each snapshot or the
        full design-space box, consistently in 2-D/3-D. The view always shows the full
        design-space box; with ``"training"``, the two-dimensional view greys the part
        outside the training extrema, where nothing is predicted.
    measure_indices : sequence of int, optional
        Zero-based output columns to plot. None (the default) plots every output.
    iterations : sequence of int, optional
        Iteration numbers, as stored in ``TopDownIteration.iteration``, to plot. None
        (the default) plots every iteration. A selected iteration without a model
        snapshot still has no figure.
    design_variable_names : sequence of str, optional
        Axis labels, one per design variable. The defaults are ``$x_{1}$``, ...
    measure_names : sequence of str, optional
        Display names, one per output column, used in titles and legends. The defaults
        are ``$f_{1}$``, ...
    equal_aspect : bool or None, default=None
        True draws one unit of both design variables with the same length, so that a
        circle stays a circle; False fills the axes. None (the default) selects True when
        the longer side of the design-space box is at most three times the shorter side.
        Two dimensions only.

    Returns
    -------
    tuple of matplotlib.figure.Figure
        One newly created figure per selected measure and selected iteration having a
        fitted model with retained designs. A round without a model update holds no
        snapshot, so it has no figure. The figures are ordered by measure, then by
        iteration in the order of ``result.iterations``; the order of a selection does
        not change this order, and a repeated entry adds no figure. Absent model
        snapshots raise ValueError. Each axes title starts with
        ``"Iteration <number>: <measure name>"`` and states the training-design count.

    Raises
    ------
    ValueError
        If resolutions, plot_domain, design dimension, or retained snapshots are invalid.
        If a measure index lies outside the output columns, if an iteration number
        matches no record, if no selected iteration holds a model snapshot, or if a name
        sequence has the wrong length.
    TypeError
        If a measure index or an iteration number is not an integer.

    Notes
    -----
    Both dimensional routes use the same selected plot domain. Retain full
    models or model checkpoints during training to draw progress boundaries.
    If rendering fails, close figures created here. The caller owns returned figures.
    The call creates one figure for each selected output and each selected retained
    snapshot. Each snapshot predicts ``interpolation_points**2`` or
    ``isosurface_points**3`` grid designs once, and the cache keeps these predictions
    until the call returns. Unselected snapshots are not predicted, and unselected
    outputs get no isosurface extraction. A selection therefore reduces the figure
    count, the open-figure memory, and the plotting work in proportion.

    The function uses each retained pre-update model to predict finite response limits
    over the selected plotting domain. It shows the training designs of the model and the
    new evaluations of that iteration. Sparse or missing snapshots cannot reconstruct
    every requested boundary. The function reuses each record's grid and complete
    prediction across output plots. Storing these intermediate results for reuse is
    caching; it avoids repeated predictions within this plotting call.

    Each figure shows one measure and the model before the update of that iteration.
    The predicted lower-limit boundary is blue and dashed, and the predicted
    upper-limit boundary is purple and solid. In two dimensions, the region where the
    model predicts a violation of either limit of this measure is hatched in red: a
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

    In three dimensions, the lower-limit surface is a filled, shaded blue surface. The
    upper-limit surface is a faint flat fill with contour rings on up to five horizontal
    planes, so the two differ also without color and the lower surface stays visible.
    The legend states the violated side as an inequality, such as "violated where
    f < 0.300". The markers are drawn on top of the surfaces, so they keep their legend
    colors; their depth relative to a surface is therefore not shown. The box is drawn
    as a cube.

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
    if result.design_space is None:
        raise ValueError("result does not contain its design space")
    if plot_domain not in {"training", "design_space"}:
        raise ValueError("plot_domain must be training or design_space")
    if not any(record.model_before_update is not None for record in result.iterations):
        raise ValueError(
            "result does not contain model snapshots; train with a snapshot_policy in "
            "SnapshotMode.CHECKPOINTS or SnapshotMode.FULL_MODELS to plot iteration progress"
        )
    dimension = result.design_space.dimension
    if dimension not in (2, 3):
        raise ValueError("top-down progress plots require two or three design variables")
    measure_count = result.measures.shape[1]
    x_names = _names(design_variable_names, dimension, "x", "design variable")
    y_names = _names(measure_names, measure_count, "f", "measure")
    selected_measures = set(range(measure_count))
    if measure_indices is not None:
        selected_measures = {
            validate_integer(index, "measure_indices", minimum=0) for index in measure_indices
        }
        if any(index >= measure_count for index in selected_measures):
            raise ValueError(f"measure_indices must lie below the output count {measure_count}")
    records = result.iterations
    if iterations is not None:
        wanted = {validate_integer(number, "iterations") for number in iterations}
        missing = wanted - {record.iteration for record in records}
        if missing:
            raise ValueError(f"iterations {sorted(missing)} match no iteration record")
        records = tuple(record for record in records if record.iteration in wanted)
        if not any(record.model_before_update is not None for record in records):
            raise ValueError("the selected iterations hold no model snapshot")
    training_style: dict[str, object] = {
        "s": 26.0 if result.design_samples.shape[0] <= _DENSE_POINTS else 18.0,
        "marker": "o",
        "facecolors": "none",
        "edgecolors": "#5a5a5a",
        "linewidths": 0.9 if result.design_samples.shape[0] <= _DENSE_POINTS else 0.7,
        "zorder": 3,
        "label": "training design",
    }
    training_style.update(training_options or {})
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
    if dimension == 2:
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
    prediction_cache: dict[int, np.ndarray] = {}
    mesh_cache: dict[int, tuple[np.ndarray, ...]] = {}
    volume_cache: dict[int, tuple[tuple[np.ndarray, ...], np.ndarray]] = {}
    domain_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    figures: list[Figure] = []
    try:
        for measure_index in sorted(selected_measures):
            lower_limit = float(result.lower_limits[measure_index])
            upper_limit = float(result.upper_limits[measure_index])
            measure_name = y_names[measure_index]
            for record_index, record in enumerate(records):
                model = record.model_before_update
                if model is None or model.design_samples is None:
                    continue
                if record_index not in domain_cache:
                    domain_cache[record_index] = (
                        (
                            np.min(model.design_samples, axis=0),
                            np.max(model.design_samples, axis=0),
                        )
                        if plot_domain == "training"
                        else (result.design_space.lower, result.design_space.upper)
                    )
                lower, upper = domain_cache[record_index]
                train = model.design_samples
                # A model without retained measures marks no violation.
                observed = getattr(model, "measures", None)
                violates = (
                    np.zeros(train.shape[0], dtype=bool)
                    if observed is None
                    else _limit_violation(observed[:, measure_index], lower_limit, upper_limit)
                )
                handles: list[Artist | _OverlayKey] = []
                with plt.rc_context(cast(Any, figure_style())):
                    figure = plt.figure(figsize=(6.4, 6.9) if dimension == 2 else (6.4, 6.6))
                    figures.append(figure)
                    if dimension == 2:
                        axis = figure.add_subplot(111)
                        plot_axis = cast(Any, axis)
                        if record_index not in prediction_cache:
                            coordinates = [
                                np.linspace(lo, hi, interpolation_points)
                                for lo, hi in zip(lower, upper, strict=True)
                            ]
                            mesh = tuple(np.meshgrid(*coordinates, indexing="xy"))
                            query = np.column_stack([coordinate.ravel() for coordinate in mesh])
                            mesh_cache[record_index] = mesh
                            prediction_cache[record_index] = _mean_prediction(model, query).mean
                        mesh = mesh_cache[record_index]
                        surface = prediction_cache[record_index][:, measure_index].reshape(
                            mesh[0].shape
                        )
                        low, high = float(np.min(surface)), float(np.max(surface))
                        box_lower = result.design_space.lower
                        box_upper = result.design_space.upper
                        if plot_domain == "training":
                            # The model is queried only inside the training range. The rest
                            # of the design space is grey: there, the plot predicts nothing.
                            axis.add_patch(
                                Rectangle(
                                    (float(box_lower[0]), float(box_lower[1])),
                                    float(box_upper[0] - box_lower[0]),
                                    float(box_upper[1] - box_lower[1]),
                                    facecolor=(*to_rgba(PHASE_COLOR)[:3], 0.7),
                                    linewidth=0.0,
                                    zorder=-2,
                                )
                            )
                            axis.add_patch(
                                Rectangle(
                                    (float(lower[0]), float(lower[1])),
                                    float(upper[0] - lower[0]),
                                    float(upper[1] - lower[1]),
                                    facecolor="white",
                                    edgecolor="#8c8c8c",
                                    linewidth=0.8,
                                    zorder=-1,
                                )
                            )
                        # The predicted violation region: below the lower or above the
                        # upper limit, hatched in red.
                        bands: list[tuple[float, float]] = []
                        if np.isfinite(lower_limit) and low < lower_limit:
                            bands.append((low - (abs(low) + 1.0), lower_limit))
                        if np.isfinite(upper_limit) and high > upper_limit:
                            bands.append((upper_limit, high + (abs(high) + 1.0)))
                        # A light fill and a separate, stronger hatch: the hatch, not the
                        # fill, separates this region from the grey one also in grayscale.
                        for band in bands:
                            plot_axis.contourf(
                                mesh[0],
                                mesh[1],
                                surface,
                                levels=list(band),
                                colors=[BAD_COLOR],
                                alpha=0.12,
                                zorder=0,
                            )
                        with plt.rc_context({"hatch.color": _HATCH_COLOR, "hatch.linewidth": 1.0}):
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
                        # The legend lists every finite limit in every iteration, so that
                        # the axes keep their place when the reader flips through iterations.
                        if np.isfinite(lower_limit) or np.isfinite(upper_limit):
                            handles.append(
                                Patch(
                                    facecolor=(*to_rgba(BAD_COLOR)[:3], 0.12),
                                    edgecolor=_HATCH_COLOR,
                                    hatch="///",
                                    linewidth=0.0,
                                    label=f"predicted {measure_name} violation (bad)",
                                )
                            )
                        for limit, style, label_side in (
                            (lower_limit, lower_style, "lower"),
                            (upper_limit, upper_style, "upper"),
                        ):
                            if not np.isfinite(limit):
                                continue
                            key_style = dict(style)
                            if low <= limit <= high:
                                drawn = plot_axis.contour(
                                    mesh[0], mesh[1], surface, levels=[limit], **style
                                )
                                # A color left to Matplotlib (colors=None picks a colormap
                                # color) is read back from the drawn contour.
                                key_style["colors"] = drawn.get_edgecolor()
                            handles.append(
                                _contour_key(
                                    key_style,
                                    f"predicted {measure_name} = {_number(limit)} ({label_side})",
                                )
                            )
                        if plot_domain == "training":
                            handles.append(
                                Patch(
                                    facecolor=(*to_rgba(PHASE_COLOR)[:3], 0.7),
                                    edgecolor="#8c8c8c",
                                    linewidth=0.8,
                                    label="not predicted (outside training)",
                                )
                            )
                        # The view is the design space; markers on its faces stay whole.
                        axis.set_xlim(float(box_lower[0]), float(box_upper[0]))
                        axis.set_ylim(float(box_lower[1]), float(box_upper[1]))
                        spans = np.asarray(box_upper - box_lower, dtype=float)[:2]
                        if (
                            equal_aspect
                            if equal_aspect is not None
                            else bool(np.max(spans) <= 3.0 * np.min(spans))
                        ):
                            axis.set_aspect("equal", adjustable="box")
                        # The map fills the plotting domain, so its frame is closed.
                        for spine in axis.spines.values():
                            spine.set_visible(True)
                        axis.grid(False)
                        point_axes: tuple[int, ...] = (0, 1)
                    else:
                        # Explicit drawing order: the markers lie on top of the surfaces,
                        # so they keep the colors of the legend.
                        axis = figure.add_subplot(111, projection="3d", computed_zorder=False)
                        plot_axis = cast(Any, axis)
                        if record_index not in volume_cache:
                            intervals = tuple(
                                np.linspace(
                                    float(lower[index]),
                                    float(upper[index]),
                                    isosurface_points,
                                )
                                for index in range(3)
                            )
                            grids = tuple(np.meshgrid(*intervals, indexing="ij"))
                            volume_query = np.column_stack([grid.ravel() for grid in grids])
                            prediction = _mean_prediction(model, volume_query).mean.reshape(
                                (*grids[0].shape, -1)
                            )
                            volume_cache[record_index] = grids, prediction
                        grids, prediction = volume_cache[record_index]
                        volume = prediction[..., measure_index]
                        for limit, style, label_side in (
                            (lower_limit, lower_style, "lower"),
                            (upper_limit, upper_style, "upper"),
                        ):
                            if not np.isfinite(limit):
                                continue
                            triangles = _oriented_triangles(
                                marching_tetrahedra(
                                    grids[0], grids[1], grids[2], volume, float(limit)
                                ),
                                grids,
                                volume,
                                _VIEW_ELEVATION,
                                _VIEW_AZIMUTH,
                            )
                            surface_style = dict(style)
                            if len(triangles) == 0:
                                # Shading needs at least one face.
                                surface_style.pop("shade", None)
                            plot_axis.add_collection3d(Poly3DCollection(triangles, **surface_style))
                            del triangles
                            face = _first_color(
                                style, ("facecolors", "facecolor", "fc", "color")
                            ) or to_rgba(NEUTRAL_COLOR)
                            rings = label_side == "upper"
                            if rings:
                                _draw_rings(
                                    plot_axis,
                                    grids,
                                    volume,
                                    float(limit),
                                    face[:3],
                                    np.asarray(
                                        result.design_space.upper - result.design_space.lower,
                                        dtype=float,
                                    )[:2],
                                )
                            violated = "<" if label_side == "lower" else ">"
                            handles.append(
                                Patch(
                                    facecolor=(*face[:3], 0.15 if rings else 0.5),
                                    edgecolor=face[:3] if rings else "none",
                                    hatch="---" if rings else None,
                                    linewidth=0.8 if rings else 0.0,
                                    label=(
                                        f"predicted {measure_name} = {_number(limit)}; "
                                        "violated where "
                                        f"{_relation(measure_name, violated, limit)}"
                                    ),
                                )
                            )
                        plot_axis.set_xlim(
                            float(result.design_space.lower[0]),
                            float(result.design_space.upper[0]),
                        )
                        plot_axis.set_ylim(
                            float(result.design_space.lower[1]),
                            float(result.design_space.upper[1]),
                        )
                        plot_axis.set_zlim(
                            float(result.design_space.lower[2]),
                            float(result.design_space.upper[2]),
                        )
                        plot_axis.set_zlabel(x_names[2])
                        plot_axis.view_init(elev=_VIEW_ELEVATION, azim=_VIEW_AZIMUTH)
                        # The markers lie on top of the surfaces, so the figure says that
                        # their position in front of or behind a surface is not shown.
                        plot_axis.text2D(
                            0.0,
                            0.0,
                            "markers drawn over the surfaces (depth not shown)",
                            transform=plot_axis.transAxes,
                            fontsize=10.0,
                            color=NEUTRAL_COLOR,
                        )
                        # A cube for the design box, and at most four round ticks per axis, so
                        # that the tick labels of neighbouring axes do not collide.
                        plot_axis.set_box_aspect((1.0, 1.0, 1.0), zoom=0.92)
                        for coordinate_axis in (plot_axis.xaxis, plot_axis.yaxis, plot_axis.zaxis):
                            coordinate_axis.set_major_locator(
                                MaxNLocator(nbins=3, steps=_TICK_STEPS)
                            )
                        point_axes = (0, 1, 2)
                    depth = {"depthshade": False} if dimension == 3 else {}
                    # Markers on a face of the design box stay whole.
                    points = plot_axis.scatter(
                        *(train[:, index] for index in point_axes),
                        **{"clip_on": False, **depth, **training_style},
                    )
                    # A red cross inside the training circle marks an observed violation of
                    # this measure's limits: such a design is bad. A white halo keeps the
                    # cross visible on the red hatch. The legend shows ring and cross together.
                    crosses = plot_axis.scatter(
                        *(train[violates, index] for index in point_axes),
                        s=28.0,
                        marker="x",
                        color=BAD_COLOR,
                        linewidths=1.5,
                        zorder=4,
                        clip_on=False,
                        path_effects=[withStroke(linewidth=3.0, foreground="white")],
                        **depth,
                    )
                    # Regions and limits fill the left legend column, designs the right one.
                    region_count = len(handles)
                    handles.append(points)
                    if np.isfinite(lower_limit) or np.isfinite(upper_limit):
                        handles.append(
                            _OverlayKey(
                                (points, crosses),
                                f"observed {measure_name} violation (bad)",
                            )
                        )
                    selected = record.selected_designs
                    handles.append(
                        plot_axis.scatter(
                            *(selected[:, index] for index in point_axes),
                            **{"clip_on": False, **depth, **evaluated_style},
                        )
                    )
                    axis.set_xlabel(x_names[0])
                    axis.set_ylabel(x_names[1])
                    counts = _count(train.shape[0], "training design")
                    if observed is not None:
                        counts += f", {int(np.count_nonzero(violates))} with an observed violation"
                    axis.set_title(
                        f"Iteration {record.iteration}: {measure_name}, model before the update\n"
                        f"{counts}",
                        fontsize=12.0,
                    )
                    _figure_legend(
                        figure,
                        handles[:region_count],
                        handles[region_count:],
                        # Fixed rows keep the axes size equal across measures: the regions
                        # column holds the hatch, two limits, and the "not predicted" key.
                        rows=(4 if plot_domain == "training" else 3) if dimension == 2 else 0,
                    )
        return tuple(figures)
    except BaseException:
        for figure in figures:
            plt.close(figure)
        raise
