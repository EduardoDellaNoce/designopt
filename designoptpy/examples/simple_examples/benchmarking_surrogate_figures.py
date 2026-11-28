# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw the comparison, results, and snapshot figures of a stored surrogate benchmark record.

:func:`plot_benchmarking_surrogate` reads one :class:`SurrogateBenchmarkRecord` of
``benchmarking_surrogate.py``, or one that :func:`load_surrogate_record` read back. It trains no
model and evaluates no training or holdout design. It evaluates the benchmark only on a plotting
grid for the reference curve or surface; the record does not count these evaluations. It draws:

- the comparison figure: the holdout error rate of each method against its observed
  training-design count;
- the results figure (one to three design coordinates): for the last retained model of each
  method, the training designs (top row) and the holdout errors (bottom row);
- with ``case_figures``, one snapshot figure per method and retained model, the same two panels
  for that model.

With a save folder, every figure is saved there. The summary figures (comparison and results)
can also stay open (``keep_figures``); they are then pyplot figures, so ``plt.show()`` displays
them. A record holds one snapshot per checkpoint and method, so the snapshot figures are saved
and closed at once: they need a save folder and never stay open. :func:`plot_surrogate_snapshot`
draws one snapshot figure for interactive inspection. This module never calls ``plt.show()``;
the caller decides when to show. The drawing runs with pyplot interactive mode off, so no figure
displays before that step. Importing this module imports Matplotlib.

Reading the panels. A training panel shows the designs that trained the model, good (green
circles) and bad (red crosses), with labels from every output requirement. An error panel shows
the holdout designs that the model labels wrongly: false positives (bad designs that it accepts,
triangles up) and false negatives (good designs that it rejects, triangles down). With one
design coordinate, each marker sits at ``(x, displayed output)`` over the reference curve and the
finite limits of that output. With two coordinates, it sits at ``(x1, x2, displayed output)``
over the reference surface and the limit planes. With three coordinates, it sits at its design
position. A panel shows one output: in a multi-output benchmark, a marker inside the plotted
limits can be bad because another output violates its requirement.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure
from matplotlib.ticker import MaxNLocator

from designoptpy.core.arrays import FloatArray
from designoptpy.core.choices import choice_key
from designoptpy.core.plotting import figure_style, save_figure
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    GOOD_COLOR,
    ITEM_LINESTYLES,
    NEUTRAL_COLOR,
    PHASE_COLOR,
    figure_size,
    item_color,
)
from designoptpy.core.validation import validate_integer
from designoptpy.surrogate import classify_designs

if TYPE_CHECKING or __package__:
    from .benchmarking_surrogate import (
        SURROGATE_METHODS,
        SurrogateBenchmarkRecord,
        SurrogateMethodName,
        SurrogateMethodRecord,
    )
else:
    from benchmarking_surrogate import (
        SURROGATE_METHODS,
        SurrogateBenchmarkRecord,
        SurrogateMethodName,
        SurrogateMethodRecord,
    )

# Figure formats that ``save_figure`` writes.
_FIGURE_FORMATS: Final[frozenset[str]] = frozenset(
    {"png", "pdf", "svg", "eps", "jpg", "jpeg", "tif", "tiff"}
)

# Points of the reference curve and of each axis of the reference surface.
_CURVE_POINTS: Final[int] = 200
_SURFACE_POINTS: Final[int] = 50

# Free width in inches beside a legend row that is wider than the panels, both sides together.
_LEGEND_MARGIN: Final[float] = 0.2

# Marker groups: label, color, and marker. The labels are lowercase legend phrases.
_GOOD_TRAINING: Final[tuple[str, str, str]] = ("good training sample", GOOD_COLOR, "o")
_BAD_TRAINING: Final[tuple[str, str, str]] = ("bad training sample", BAD_COLOR, "x")
_FALSE_POSITIVE: Final[tuple[str, str, str]] = ("false positive (holdout)", item_color(1), "^")
_FALSE_NEGATIVE: Final[tuple[str, str, str]] = ("false negative (holdout)", item_color(3), "v")


@dataclass(frozen=True, slots=True)
class _Reference:
    """Hold the benchmark response on the plotting grid of one figure call.

    Attributes
    ----------
    coordinates : tuple of ndarray
        One variable: the 200 curve points. Two variables: the two 50 by 50 grid matrices.
        Empty for three variables, which draw no response.
    response : ndarray or None
        The displayed output on these points; None for three variables.
    """

    coordinates: tuple[FloatArray, ...]
    response: FloatArray | None


def _file_stem(key: str) -> str:
    """Return the file stem of a benchmark key, as the study names its files.

    Parameters
    ----------
    key : str
        Benchmark key.

    Returns
    -------
    str
        The key with every character outside ``[A-Za-z0-9_-]`` replaced by ``-``.
    """
    return re.sub(r"[^A-Za-z0-9_-]", "-", key)


def _response_label(record: SurrogateBenchmarkRecord, output_index: int) -> str:
    """Return the axis label of the displayed output.

    Parameters
    ----------
    record : SurrogateBenchmarkRecord
        Record with the benchmark names and units.
    output_index : int
        Displayed output.

    Returns
    -------
    str
        The output name for the unit ``dimensionless``, else ``f"{name} [{unit}]"``.
    """
    name = record.benchmark.output_names[output_index]
    unit = record.benchmark.output_units[output_index]
    return name if unit == "dimensionless" else f"{name} [{unit}]"


def _limits(record: SurrogateBenchmarkRecord) -> tuple[FloatArray, FloatArray]:
    """Return the lower and the upper limit of every output.

    Parameters
    ----------
    record : SurrogateBenchmarkRecord
        Record with the benchmark.

    Returns
    -------
    tuple of ndarray
        Lower and upper limits, one per output; ``-inf`` or ``+inf`` for an absent limit.
    """
    count = len(record.benchmark.output_names)
    return (
        np.broadcast_to(record.benchmark.desired_output_lower_limit, (count,)),
        np.broadcast_to(record.benchmark.desired_output_upper_limit, (count,)),
    )


def _check_output_index(record: SurrogateBenchmarkRecord, output_index: int) -> int:
    """Check that an output index names an output of the record's benchmark.

    Parameters
    ----------
    record : SurrogateBenchmarkRecord
        Record with the benchmark.
    output_index : int
        Zero-based output index.

    Returns
    -------
    int
        The index as a built-in integer.

    Raises
    ------
    TypeError
        If ``output_index`` is not an integer.
    ValueError
        If it is negative or at least the output count.
    """
    index = validate_integer(output_index, "output_index", minimum=0)
    outputs = len(record.benchmark.output_names)
    if index >= outputs:
        raise ValueError(
            f"output_index {index} exceeds the outputs of benchmark {record.benchmark_key!r} "
            f"({outputs} outputs)"
        )
    return index


def _reference(record: SurrogateBenchmarkRecord, output_index: int) -> _Reference:
    """Evaluate the benchmark once on the plotting grid of one figure call.

    Parameters
    ----------
    record : SurrogateBenchmarkRecord
        Record with the benchmark.
    output_index : int
        Displayed output.

    Returns
    -------
    _Reference
        The curve or surface points and the displayed output on them; no points for three
        variables. These evaluations are not reference work of the study.
    """
    lower = record.benchmark.design_space_lower_bound
    upper = record.benchmark.design_space_upper_bound
    if lower.size == 1:
        points = np.linspace(lower[0], upper[0], _CURVE_POINTS)
        designs = points[:, np.newaxis]
        coordinates: tuple[FloatArray, ...] = (points,)
    elif lower.size == 2:
        first, second = np.meshgrid(
            np.linspace(lower[0], upper[0], _SURFACE_POINTS),
            np.linspace(lower[1], upper[1], _SURFACE_POINTS),
        )
        designs = np.column_stack((first.ravel(), second.ravel()))
        coordinates = (first, second)
    else:
        return _Reference(coordinates=(), response=None)
    outputs = np.asarray(record.benchmark.function(designs), dtype=np.float64)
    outputs = outputs.reshape(designs.shape[0], -1)
    return _Reference(
        coordinates=coordinates,
        response=outputs[:, output_index].reshape(coordinates[0].shape),
    )


def _marker_group(
    axes: Axes,
    points: FloatArray,
    group: tuple[str, str, str],
) -> Artist:
    """Draw one marker group as a line without a line style, also when it is empty.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two-dimensional or 3-D axes.
    points : ndarray of shape (n, 2) or (n, 3)
        Marker positions; ``(x, y)`` on 2-D axes and ``(x, y, z)`` on 3-D axes.
    group : tuple of str
        Label, color, and marker of the group.

    Returns
    -------
    matplotlib.artist.Artist
        The ``Line2D`` (2-D) or ``Line3D`` (3-D) object. An empty group draws one NaN point, so
        it still has a legend entry.
    """
    label, color, marker = group
    width = 3 if axes.name == "3d" else 2
    data = points if points.size else np.full((1, width), np.nan)
    (line,) = axes.plot(
        *data.T,
        linestyle="none",
        marker=marker,
        markersize=5,
        color=color,
        markerfacecolor=color,
        label=label,
    )
    return line


def _draw_response(
    axes: Axes,
    record: SurrogateBenchmarkRecord,
    output_index: int,
    reference: _Reference,
) -> list[Artist]:
    """Draw the reference response and the finite limits of the displayed output.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Panel axes (2-D for one variable, 3-D otherwise).
    record : SurrogateBenchmarkRecord
        Record with the benchmark.
    output_index : int
        Displayed output.
    reference : _Reference
        Plotting grid of the call.

    Returns
    -------
    list of matplotlib.artist.Artist
        The drawn objects in drawing order (none for three variables).
    """
    lower_limits, upper_limits = _limits(record)
    lower = float(lower_limits[output_index])
    upper = float(upper_limits[output_index])
    artists: list[Artist] = []
    if reference.response is None:
        return artists
    if len(reference.coordinates) == 1:
        (curve,) = axes.plot(
            reference.coordinates[0],
            reference.response,
            color=NEUTRAL_COLOR,
            linewidth=1.5,
            label="reference response",
        )
        artists.append(curve)
        for limit, style, label in ((lower, "--", "lower limit"), (upper, ":", "upper limit")):
            if np.isfinite(limit):
                artists.append(
                    axes.axhline(
                        limit, color=NEUTRAL_COLOR, linestyle=style, linewidth=1.5, label=label
                    )
                )
        return artists
    first, second = reference.coordinates
    artists.append(
        axes.plot_surface(  # type: ignore[attr-defined]
            first,
            second,
            reference.response,
            cmap="viridis",
            alpha=0.6,
            linewidth=0,
            gid="reference-response",
            label="reference response",
        )
    )
    corners_x = np.array([[first.min(), first.max()], [first.min(), first.max()]])
    corners_y = np.array([[second.min(), second.min()], [second.max(), second.max()]])
    for limit, color, alpha, gid, label in (
        (lower, NEUTRAL_COLOR, 0.2, "lower-limit", "lower limit"),
        (upper, PHASE_COLOR, 0.35, "upper-limit", "upper limit"),
    ):
        if np.isfinite(limit):
            artists.append(
                axes.plot_surface(  # type: ignore[attr-defined]
                    corners_x,
                    corners_y,
                    np.full((2, 2), limit),
                    color=color,
                    alpha=alpha,
                    gid=gid,
                    label=label,
                )
            )
    return artists


def _positions(
    record: SurrogateBenchmarkRecord,
    designs: FloatArray,
    measures: FloatArray,
    output_index: int,
) -> FloatArray:
    """Return the marker positions of designs: on the displayed response, or in design space.

    Parameters
    ----------
    record : SurrogateBenchmarkRecord
        Record with the benchmark.
    designs : ndarray of shape (n, d)
        Designs to mark.
    measures : ndarray of shape (n, m)
        Their recorded outputs.
    output_index : int
        Displayed output.

    Returns
    -------
    ndarray of shape (n, 2) or (n, 3)
        ``(x, y)`` for one variable and ``(x1, x2, y)`` for two, with ``y`` the recorded
        displayed output; the design ``(x1, x2, x3)`` for three variables.
    """
    if record.benchmark.design_space_lower_bound.size == 3:
        return designs
    return np.column_stack((designs, measures[:, output_index]))


def _style_axes(axes: Axes, record: SurrogateBenchmarkRecord, output_index: int) -> None:
    """Set the labels, the limits, and the 3-D view of a panel.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Panel axes.
    record : SurrogateBenchmarkRecord
        Record with the benchmark.
    output_index : int
        Displayed output.

    Returns
    -------
    None
        No return value.
    """
    lower = record.benchmark.design_space_lower_bound
    upper = record.benchmark.design_space_upper_bound
    response = _response_label(record, output_index)
    axes.set_xlabel("$x_{1}$")
    if lower.size == 1:
        axes.set_ylabel(response)
        axes.set_xlim(lower[0], upper[0])
        axes.grid(True, alpha=0.25)
        return
    axes.set_ylabel("$x_{2}$")
    axes.set_zlabel("$x_{3}$" if lower.size == 3 else response)  # type: ignore[attr-defined]
    if lower.size == 3:
        axes.set_xlim(lower[0], upper[0])
        axes.set_ylim(lower[1], upper[1])
        axes.set_zlim(lower[2], upper[2])  # type: ignore[attr-defined]
    axes.view_init(elev=30, azim=45)  # type: ignore[attr-defined]


def _draw_panels(
    training_axes: Axes,
    error_axes: Axes,
    record: SurrogateBenchmarkRecord,
    method: SurrogateMethodRecord,
    model_index: int,
    output_index: int,
    reference: _Reference,
) -> tuple[list[Artist], list[Artist]]:
    """Draw the training panel and the error panel of one retained model.

    Parameters
    ----------
    training_axes, error_axes : matplotlib.axes.Axes
        Axes of the two panels.
    record : SurrogateBenchmarkRecord
        Record with the benchmark and the holdout data.
    method : SurrogateMethodRecord
        Method of the model.
    model_index : int
        Nonnegative index of the retained model.
    output_index : int
        Displayed output.
    reference : _Reference
        Plotting grid of the call.

    Returns
    -------
    tuple of list of matplotlib.artist.Artist
        The objects of the training panel and of the error panel, in drawing order: the
        reference response, the finite limits, and the marker groups. They are the legend
        entries.

    Notes
    -----
    The training panel shows the first ``sample_counts[model_index]`` training rows, the rows
    that trained the model; the error panel shows mask column ``model_index``.
    """
    count = int(method.sample_counts[model_index])
    designs = method.design_samples[:count]
    measures = method.measures[:count]
    lower_limits, upper_limits = _limits(record)
    good = classify_designs(measures, lower_limits, upper_limits)
    training = _draw_response(training_axes, record, output_index, reference)
    training.append(
        _marker_group(
            training_axes,
            _positions(record, designs[good], measures[good], output_index),
            _GOOD_TRAINING,
        )
    )
    training.append(
        _marker_group(
            training_axes,
            _positions(record, designs[~good], measures[~good], output_index),
            _BAD_TRAINING,
        )
    )
    training_axes.set_title(f"{method.name}, n = {count}")
    errors = _draw_response(error_axes, record, output_index, reference)
    for mask, group in (
        (method.false_positives[:, model_index], _FALSE_POSITIVE),
        (method.false_negatives[:, model_index], _FALSE_NEGATIVE),
    ):
        errors.append(
            _marker_group(
                error_axes,
                _positions(
                    record,
                    record.holdout_samples[mask],
                    record.holdout_measures[mask],
                    output_index,
                ),
                group,
            )
        )
    error_axes.set_title(
        f"{method.name}, {100 * float(method.error_rates[model_index]):.1f}% errors"
    )
    for axes in (training_axes, error_axes):
        _style_axes(axes, record, output_index)
    return training, errors


def _add_legends(
    figure: Figure, body: SubFigure, training: list[Artist], errors: list[Artist]
) -> None:
    """Add the two legends, one row each, and widen the figure to the wider legend row.

    The training legend sits above the panels and the error legend below them. When a legend
    row is wider than the figure, the function sets the figure width to that row plus
    :data:`_LEGEND_MARGIN`, so that a window shows every legend entry. The height stays.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure with a constrained layout that holds ``body``.
    body : matplotlib.figure.SubFigure
        Subfigure of the panels. The legends sit at its edges, so the title of the parent
        figure stays clear of the upper legend.
    training, errors : list of matplotlib.artist.Artist
        Objects of the first training panel and of the first error panel; each legend serves
        every panel of its row.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A legend row holds up to five entries: the reference response, two finite limits, and two
    marker groups. It can be wider than the panels: than one or two method columns of the
    results figure, and than the snapshot figure when both limits are finite. A centered row
    that is wider than the figure extends past both edges, and a window cuts off its outer
    entries. The size of a legend depends only on its entries and fonts, not on the layout, so
    one measurement before the first draw is sufficient. At the next draw, the constrained
    layout spreads the panels over the new width.
    """
    legends = (
        body.legend(handles=training, loc="outside upper center", ncol=len(training)),
        body.legend(handles=errors, loc="outside lower center", ncol=len(errors)),
    )
    # The window extent is in display pixels; divided by the figure dpi it is in inches.
    needed = max(legend.get_window_extent().width for legend in legends) / figure.dpi
    width, height = figure.get_size_inches()
    if needed + _LEGEND_MARGIN > width:
        figure.set_size_inches(needed + _LEGEND_MARGIN, height)


def _panel_body(figure: Figure) -> SubFigure:
    """Return one subfigure that fills the figure below its title.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure with a constrained layout and a title (``suptitle``).

    Returns
    -------
    matplotlib.figure.SubFigure
        The subfigure of the panels and their legends. The constrained layout keeps the figure
        title above it, so a legend at its upper edge does not cover the title.
    """
    # One row and one column give a single SubFigure, not an array.
    return cast(SubFigure, figure.subfigures(1, 1))


def _panel_axes(body: SubFigure, rows: int, columns: int, index: int, dimension: int) -> Axes:
    """Add one panel axes: 2-D for one design variable, 3-D for two or three.

    Parameters
    ----------
    body : matplotlib.figure.SubFigure
        Subfigure of the panels.
    rows, columns, index : int
        Subplot grid and one-based position.
    dimension : int
        Design variables of the benchmark.

    Returns
    -------
    matplotlib.axes.Axes
        The new axes.
    """
    axes: Axes = (
        body.add_subplot(rows, columns, index)
        if dimension == 1
        else body.add_subplot(rows, columns, index, projection="3d")
    )
    return axes


def _comparison_figure(record: SurrogateBenchmarkRecord) -> Figure:
    """Draw the holdout error rate of each method against its observed training designs.

    Parameters
    ----------
    record : SurrogateBenchmarkRecord
        Record with at least one method.

    Returns
    -------
    matplotlib.figure.Figure
        A pyplot figure with one line per method.

    Notes
    -----
    The observed counts can differ between methods when active learning stops early; plotting
    against them avoids the claim that every requested count was reached. Each method has an
    item color and a line style, so the lines stay apart in grayscale print.
    """
    title = f"{record.benchmark.display_name}, run {record.run}"
    figure = plt.figure(figsize=figure_size("landscape"))
    figure.set_label(f"{title}: comparison")
    axes = figure.add_subplot(1, 1, 1)
    for index, method in enumerate(record.methods):
        axes.plot(
            method.sample_counts,
            method.error_rates,
            marker="o",
            color=item_color(index),
            linestyle=ITEM_LINESTYLES[index % len(ITEM_LINESTYLES)],
            label=method.name,
        )
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.grid(True, alpha=0.25)
    axes.legend(loc="best")
    axes.set_xlabel("Observed training designs")
    axes.set_ylabel("Holdout misclassification fraction")
    # Two lines keep a long benchmark name inside the width of the figure.
    axes.set_title(f"{record.benchmark.display_name}\nrun {record.run}")
    return figure


def _results_figure(
    record: SurrogateBenchmarkRecord, output_index: int, reference: _Reference
) -> Figure:
    """Draw the training and the error panel of the last retained model of each method.

    Parameters
    ----------
    record : SurrogateBenchmarkRecord
        Record with at least one method and at most three design variables.
    output_index : int
        Displayed output.
    reference : _Reference
        Plotting grid of the call.

    Returns
    -------
    matplotlib.figure.Figure
        A pyplot figure with two rows and one column per method.
    """
    title = f"{record.benchmark.display_name}, run {record.run}"
    count = len(record.methods)
    dimension = record.benchmark.design_space_lower_bound.size
    figure = plt.figure(figsize=(3.0 * count + 0.6, 6.8), layout="constrained")
    figure.set_label(f"{title}: results")
    figure.suptitle(f"{title}: {_response_label(record, output_index)}")
    body = _panel_body(figure)
    legends: tuple[list[Artist], list[Artist]] | None = None
    for column, method in enumerate(record.methods):
        handles = _draw_panels(
            _panel_axes(body, 2, count, column + 1, dimension),
            _panel_axes(body, 2, count, count + column + 1, dimension),
            record,
            method,
            method.sample_counts.size - 1,
            output_index,
            reference,
        )
        legends = handles if legends is None else legends
    assert legends is not None
    _add_legends(figure, body, *legends)
    return figure


def _snapshot_figure(
    record: SurrogateBenchmarkRecord,
    method: SurrogateMethodRecord,
    model_index: int,
    output_index: int,
    reference: _Reference,
) -> Figure:
    """Draw the training and the error panel of one retained model.

    Parameters
    ----------
    record : SurrogateBenchmarkRecord
        Record with at most three design variables.
    method : SurrogateMethodRecord
        Method of the model.
    model_index : int
        Nonnegative index of the retained model.
    output_index : int
        Displayed output.
    reference : _Reference
        Plotting grid of the call.

    Returns
    -------
    matplotlib.figure.Figure
        A pyplot figure with the label ``"<name>, run <r>: <method>, n=<count>"``.
    """
    title = f"{record.benchmark.display_name}, run {record.run}"
    count = int(method.sample_counts[model_index])
    dimension = record.benchmark.design_space_lower_bound.size
    figure = plt.figure(figsize=(8.2, 5.6), layout="constrained")
    figure.set_label(f"{title}: {method.name}, n={count}")
    figure.suptitle(
        f"{title}: {method.name}, checkpoint {model_index + 1} of {method.sample_counts.size}"
    )
    body = _panel_body(figure)
    training, errors = _draw_panels(
        _panel_axes(body, 1, 2, 1, dimension),
        _panel_axes(body, 1, 2, 2, dimension),
        record,
        method,
        model_index,
        output_index,
        reference,
    )
    _add_legends(figure, body, training, errors)
    return figure


def plot_benchmarking_surrogate(
    record: SurrogateBenchmarkRecord,
    *,
    output_index: int = 0,
    save_folder: Path | None = None,
    figure_formats: Sequence[str] = ("png",),
    case_figures: bool = False,
    keep_figures: bool = True,
) -> tuple[Figure, ...]:
    """Draw, save, and return the figures of one benchmark record.

    Parameters
    ----------
    record : SurrogateBenchmarkRecord
        Record of one benchmark and run. A record without methods gets no figure.
    output_index : int, default=0
        Zero-based displayed output; it must be an output of the benchmark, also when no
        figure is drawn.
    save_folder : pathlib.Path, optional
        Folder of the saved figures: ``<stem>-run-<run>.<fmt>`` (comparison),
        ``<stem>-run-<run>-results.<fmt>``, and ``<stem>-run-<run>-<method>-n<count>.<fmt>``
        (snapshots). None saves nothing.
    figure_formats : sequence of str, default=("png",)
        Nonempty formats of each saved figure: ``png``, ``pdf``, ``svg``, ``eps``, ``jpg``,
        ``jpeg``, ``tif``, or ``tiff`` (choice-name rule of :mod:`designoptpy.core.choices`).
    case_figures : bool, default=False
        Also draw one snapshot figure per method and retained model (one to three design
        coordinates). Each is saved and closed at once, so it needs ``save_folder``.
    keep_figures : bool, default=True
        Keep the summary figures open and return them. False closes them after saving.

    Returns
    -------
    tuple of matplotlib.figure.Figure
        The kept summary figures: the comparison figure and, for one to three design
        coordinates, the results figure. Empty for a record without methods, when
        ``keep_figures`` is False, or when neither a save folder nor ``keep_figures`` is given.

    Raises
    ------
    TypeError
        If ``output_index`` is not an integer, or a Boolean option is not a Boolean.
    ValueError
        If ``output_index`` is not an output of the benchmark, ``case_figures`` is True without
        a save folder, or a figure format is unsupported. These checks run before any figure
        is drawn.

    Notes
    -----
    A record with more than three design coordinates gets the comparison figure only. The
    figures are pyplot figures drawn with interactive mode off and the DesignOptPy figure style.
    Each figure has a label (``figure.get_label()``): ``"<name>, run <r>: comparison"``,
    ``": results"``, and ``": <method>, n=<count>"``. The results figure is
    ``3.0 * n_methods + 0.6`` by 6.8 inches and a snapshot figure 8.2 by 5.6 inches; each gets
    wider when one row of a legend needs more width, so a window shows every legend entry. A
    failed call closes every figure that it created before the error propagates. The benchmark
    is evaluated once per call on the plotting grid, and every panel of the call reuses these
    values.
    """
    index = _check_output_index(record, output_index)
    for name, value in (("case_figures", case_figures), ("keep_figures", keep_figures)):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a bool")
    if case_figures and save_folder is None:
        raise ValueError("case figures need a save folder: they are saved and closed at once")
    formats = (figure_formats,) if isinstance(figure_formats, str) else tuple(figure_formats)
    if not formats or any(
        not isinstance(item, str) or choice_key(item) not in _FIGURE_FORMATS for item in formats
    ):
        raise ValueError(
            f"figure_formats must be nonempty formats of {sorted(_FIGURE_FORMATS)}; "
            f"received {formats!r}"
        )
    if not record.methods or (save_folder is None and not keep_figures):
        return ()
    stem = f"{_file_stem(record.benchmark_key)}-run-{record.run}"
    dimension = record.benchmark.design_space_lower_bound.size
    summary: list[Figure] = []
    existing = set(plt.get_fignums())
    try:
        # Interactive mode (plt.ion()) displays a pyplot figure when it is created. plt.ioff()
        # turns it off here and restores it on exit.
        with plt.ioff(), plt.rc_context(figure_style()):
            reference = _reference(record, index) if dimension <= 3 else None
            summary.append(_comparison_figure(record))
            if save_folder is not None:
                save_figure(summary[-1], save_folder / stem, formats=formats)
            if reference is not None:
                summary.append(_results_figure(record, index, reference))
                if save_folder is not None:
                    # A panel grid of its own size: the crop keeps the 3-D axis labels.
                    save_figure(
                        summary[-1], save_folder / f"{stem}-results", formats=formats, crop=True
                    )
            if case_figures and reference is not None:
                assert save_folder is not None
                for method in record.methods:
                    for model_index, count in enumerate(method.sample_counts):
                        case = _snapshot_figure(record, method, model_index, index, reference)
                        # A panel grid of its own size: the crop keeps the 3-D axis labels and
                        # the long title.
                        save_figure(
                            case,
                            save_folder / f"{stem}-{method.name}-n{int(count)}",
                            formats=formats,
                            crop=True,
                        )
                        plt.close(case)
    except BaseException:
        # A failed call returns no figure, so every figure that it created, also one that is
        # not finished, is closed.
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)
        raise
    if not keep_figures:
        for figure in summary:
            plt.close(figure)
        return ()
    return tuple(summary)


def plot_surrogate_snapshot(
    record: SurrogateBenchmarkRecord,
    method: SurrogateMethodName,
    model_index: int,
    *,
    output_index: int = 0,
) -> Figure:
    """Draw the snapshot figure of one retained model for interactive inspection.

    Parameters
    ----------
    record : SurrogateBenchmarkRecord
        Record with one to three design coordinates.
    method : {"random", "bayesian", "top-down", "svm"}
        A method of the record.
    model_index : int
        Zero-based index into the method's retained models; a negative value counts from the
        end, as Python sequences do.
    output_index : int, default=0
        Zero-based displayed output.

    Returns
    -------
    matplotlib.figure.Figure
        An open pyplot figure with the training and the error panel of the model. The caller
        shows or closes it.

    Raises
    ------
    TypeError
        If ``model_index`` or ``output_index`` is not an integer.
    ValueError
        If ``method`` is not a method of the record, ``model_index`` is out of range, the
        benchmark has more than three design coordinates, or ``output_index`` is not an output.
    """
    index = _check_output_index(record, output_index)
    if method not in SURROGATE_METHODS:
        raise ValueError(f"method must be among {SURROGATE_METHODS}; received {method!r}")
    found = [item for item in record.methods if item.name == method]
    if not found:
        raise ValueError(f"method {method!r} is not a method of the record")
    (selected,) = found
    position = validate_integer(model_index, "model_index")
    count = selected.sample_counts.size
    if not -count <= position < count:
        raise ValueError(f"model_index {position} is outside the {count} retained models")
    if record.benchmark.design_space_lower_bound.size > 3:
        raise ValueError("snapshot figures need one to three design coordinates")
    existing = set(plt.get_fignums())
    try:
        with plt.ioff(), plt.rc_context(figure_style()):
            return _snapshot_figure(
                record, selected, position % count, index, _reference(record, index)
            )
    except BaseException:
        # A figure that is not finished does not stay open.
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)
        raise
