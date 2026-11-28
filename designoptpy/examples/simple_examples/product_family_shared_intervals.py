# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Group products whose one-dimensional good intervals overlap, and decide every subset alone.

Problem: six products use one component with one design value. Product ``i`` accepts the values
in its good interval (:data:`SHARED_INTERVALS`). Products that share one component design need a
value inside all of their intervals. Two different questions arise:

- Which complete grouping covers every product with the fewest component variants?
- Which product subsets (commonality patterns) can share one value at all?

Assumptions: the intervals are closed and exact. Their intersection is the interval from the
largest selected lower bound to the smallest selected upper bound, and it is empty when the
lower end exceeds the upper end. No numerical search runs, so every result is exact.

Steps:

1. Greedy interval grouping (the stabbing rule): take the largest remaining lower endpoint, group
   every remaining interval that contains it, and repeat. In one dimension, this group count is
   minimal.
2. Decide every nonempty pattern of the six products by its interval intersection.
3. Take the first ``maximum_plot_patterns`` feasible patterns, in the library order (decreasing
   member count), as the figure overlays.

A call of :func:`run`, and also direct execution, prints the intervals, the grouping, the number
of feasible patterns of each size, and the overlay patterns with their shared intervals. It
records the console output in a new ``RESULTS/product_family_shared_intervals/<timestamp>``
folder below the current folder and saves the figure ``shared_intervals.png`` there. At the end
it shows the figure and waits until the window closes. ``results_folder=None``, or the script
option ``--no-save``, writes no file; ``show_figures=False``, or ``--no-show``, opens no window.

Printed product numbers are one-based ("product 1"). Arrays, pattern rows, and assignment group
labels are zero-based, as the library returns them.
"""

from __future__ import annotations

import argparse
import logging
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.io import RunArchive
from designoptpy.core.validation import validate_integer
from designoptpy.sso.family import (
    IntervalGrouping,
    all_commonality_patterns,
    group_intervals,
    interval_commonality,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def _read_only(values: list[list[float]]) -> FloatArray:
    """Return ``values`` as a read-only float array, so a module constant cannot change.

    Parameters
    ----------
    values : list[list[float]]
        Nested numbers of one rectangular shape.

    Returns
    -------
    FloatArray
        Read-only float64 copy of ``values``.
    """
    array = np.array(values, dtype=np.float64)
    array.setflags(write=False)
    return array


#: Good intervals of the six products, shape ``(2, 6)``: row 0 holds the lower and row 1 the
#: upper bounds, one column per product.
SHARED_INTERVALS: Final[FloatArray] = _read_only(
    [[1.0, 2.0, 1.0, 5.0, 4.0, 8.0], [7.0, 3.0, 9.0, 8.0, 6.0, 9.0]]
)

_PLOT_MESSAGE: Final = "maximum_plot_patterns must be a nonnegative integer"
_MARKERS: Final = ("o", "s", "D", "^")


@dataclass(frozen=True, slots=True, eq=False)
class SharedIntervalResult(ImmutableArrayRecord):
    """Results of the shared-interval lesson.

    Attributes
    ----------
    intervals : FloatArray
        Good intervals, shape ``(2, n_products)``, lower bounds first.
    grouping : IntervalGrouping
        Greedy grouping: the group label of each product and the shared interval of each group.
    patterns : BoolArray
        All nonempty patterns, shape ``(2**n_products - 1, n_products)``, in library order.
    feasible : BoolArray
        Whether each pattern has a nonempty intersection, shape ``(2**n_products - 1,)``.
    pattern_bounds : FloatArray
        Intersection of each pattern, shape ``(2**n_products - 1, 2)``, lower bound first;
        NaN rows for infeasible patterns.
    overlay_indices : IntArray
        Rows of ``patterns`` drawn as overlays, in drawing order: the first
        ``maximum_plot_patterns`` feasible rows.
    """

    intervals: FloatArray
    grouping: IntervalGrouping
    patterns: BoolArray
    feasible: BoolArray
    pattern_bounds: FloatArray
    overlay_indices: IntArray


def _products(pattern: BoolArray) -> str:
    """Return the one-based product numbers of a pattern row, such as ``"1, 3, 4, 5"``.

    Parameters
    ----------
    pattern : BoolArray
        One pattern row; entry ``i`` selects product ``i + 1``.

    Returns
    -------
    str
        Comma-separated product numbers.
    """
    return ", ".join(str(index + 1) for index in np.flatnonzero(pattern))


def _interval(lower: float, upper: float) -> str:
    """Return an interval as text such as ``"[5, 6]"``.

    Parameters
    ----------
    lower, upper : float
        Finite interval ends.

    Returns
    -------
    str
        The ends in the shortest general format, in brackets.
    """
    return f"[{lower:g}, {upper:g}]"


def _draw_figure(result: SharedIntervalResult, path: Path | None) -> Figure:
    """Draw the product intervals and the overlays of the selected feasible patterns.

    Parameters
    ----------
    result : SharedIntervalResult
        Results of the lesson.
    path : Path | None
        PNG file to save at 200 dots per inch, or ``None`` to save nothing.

    Returns
    -------
    Figure
        The pyplot figure. A figure that fails to draw or save is closed before the error
        propagates.

    Notes
    -----
    Each product interval is a light bar of width 0.8 at its product number (``gid``
    ``product-interval``). Overlay ``k`` of ``m`` draws one vertical segment per member product
    ``p`` at ``x = p + offset_k``, with ``offset_k = -0.3 + 0.6 * (k + 0.5) / m``, so the
    overlays sit side by side inside the bar. A marker at both ends keeps a degenerate interval
    such as ``[8, 8]`` visible. Every segment of overlay ``k`` has the ``gid``
    ``pattern-overlay-<k>``.
    """
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.core.plotting.style import (
        PHASE_COLOR,
        darker_color,
        figure_size,
        figure_style,
        is_light_color,
        item_color,
    )

    numbers = np.arange(1, result.intervals.shape[1] + 1)
    overlays = result.overlay_indices
    feasible_count = int(np.sum(result.feasible))
    # plt.ioff() keeps the figure hidden until the show step, also in interactive sessions.
    # figure_style() gives the figure the font, sizes, and layout of the library views.
    with plt.ioff(), plt.rc_context(figure_style()):
        figure = plt.figure(figsize=figure_size("landscape"))
        try:
            axes = figure.subplots()
            bars = axes.bar(
                numbers,
                result.intervals[1] - result.intervals[0],
                width=0.8,
                bottom=result.intervals[0],
                color=PHASE_COLOR,
                label="product interval",
            )
            for bar in bars:
                bar.set_gid("product-interval")
            for number, row in enumerate(overlays):
                color = item_color(number)
                # A light color (cyan, yellow) gets a darker marker outline, as the library
                # views do. Item colors repeat after four overlays, so a fifth is also dashed.
                edge = darker_color(color, 0.7) if is_light_color(color) else color
                offset = -0.3 + 0.6 * (number + 0.5) / len(overlays)
                lower, upper = result.pattern_bounds[row]
                label = (
                    f"products {_products(result.patterns[row])} share "
                    f"{_interval(float(lower), float(upper))}"
                )
                for member in np.flatnonzero(result.patterns[row]):
                    axes.plot(
                        [member + 1 + offset, member + 1 + offset],
                        [lower, upper],
                        color=color,
                        linestyle="-" if number < 4 else "--",
                        linewidth=2.0,
                        marker=_MARKERS[number % len(_MARKERS)],
                        markersize=6,
                        markeredgecolor=edge,
                        label=label,
                        gid=f"pattern-overlay-{number}",
                    )
                    label = "_nolegend_"
            axes.set_xticks(numbers)
            axes.set_xlim(0.4, numbers[-1] + 0.6)
            axes.set_xlabel("product")
            axes.set_ylabel("component value")
            axes.grid(visible=False, axis="x")
            figure.legend(
                loc="outside upper center",
                ncols=2,
                frameon=False,
                title=f"{len(overlays)} of {feasible_count} feasible patterns shown",
            )
            if path is not None:
                save_figure(figure, path)
        except BaseException:
            # A figure that fails to draw or save does not stay open.
            plt.close(figure)
            raise
    return figure


def run(
    *,
    maximum_plot_patterns: int = 4,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> SharedIntervalResult:
    """Group the six product intervals and decide every product subset by its intersection.

    The call runs the greedy interval grouping of the library, decides all 63 nonempty patterns,
    and prints both results. It then draws one figure: the product intervals and, side by side
    inside them, the shared intervals of the first ``maximum_plot_patterns`` feasible patterns.

    Parameters
    ----------
    maximum_plot_patterns : int, default=4
        Nonnegative number of feasible patterns drawn as overlays. It changes no result; ``0``
        draws no overlay.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/product_family_shared_intervals/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output, and ``shared_intervals.png``, a
        Portable Network Graphics (PNG) file. None writes no file.
    show_figures : bool, default=True
        Show the figure in a window after the run folder closes. Without ``keep_figures``,
        the call waits until the window closes, and then closes the figure.
    keep_figures : bool, default=False
        Leave the figure open in pyplot after the call returns. With ``show_figures``, the
        window opens and the call returns without waiting.

    Returns
    -------
    SharedIntervalResult
        Intervals, the grouping, every pattern with its feasibility and bounds, and the rows of
        the overlays.

    Raises
    ------
    TypeError
        If ``maximum_plot_patterns`` is not an integer (also a Boolean), before the run folder
        exists.
    ValueError
        If ``maximum_plot_patterns`` is negative, before the run folder exists.
    RuntimeError
        If the grouping does not give three groups with nonempty shared intervals. A correct
        library never raises it.

    Notes
    -----
    Expected result: group labels ``(0, 1, 2, 2, 0, 2)`` with the shared intervals ``[4, 6]``,
    ``[2, 3]``, and ``[8, 8]``; 23 feasible patterns (6 singletons, 10 pairs, 6 triples, and
    1 quadruple). The first feasible pattern is the quadruple of products 1, 3, 4, and 5, which
    share ``[5, 6]``.

    Why the greedy count is minimal (an exchange argument): any grouping must cover the
    interval with the largest lower endpoint at or above that endpoint. Moving that value down
    to the endpoint keeps every other interval it covered, because their lower bounds are no
    larger. Repeating the step on the rest gives the greedy grouping.

    The two outputs answer different questions: the grouping is one complete cover with few
    groups; the pattern table decides each subset alone and is the input of an assignment
    search. With ``results_folder=None`` and both figure options false, no figure is drawn.
    """
    maximum = validate_integer(maximum_plot_patterns, "maximum_plot_patterns")
    if maximum < 0:
        raise ValueError(_PLOT_MESSAGE)
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("product_family_shared_intervals", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        intervals = SHARED_INTERVALS
        number_products = intervals.shape[1]
        for index in range(number_products):
            print(
                f"product {index + 1}: good interval "
                f"{_interval(float(intervals[0, index]), float(intervals[1, index]))}",
                flush=True,
            )

        # Step 1: one complete grouping with the fewest groups (greedy stabbing rule).
        grouping = group_intervals(intervals)
        shared = grouping.bounds
        if grouping.assignment.number_of_groups != 3 or np.any(shared[0] > shared[1]):
            raise RuntimeError("the greedy grouping must give three nonempty shared intervals")
        print(f"Greedy grouping: labels {grouping.assignment.groups}", flush=True)
        for group, members in enumerate(grouping.assignment.memberships):
            products = ", ".join(str(member + 1) for member in members)
            interval = _interval(float(shared[0, group]), float(shared[1, group]))
            if len(members) == 1:
                print(f"  group {group}: product {products} uses {interval}", flush=True)
            else:
                print(f"  group {group}: products {products} share {interval}", flush=True)
        print(
            f"{grouping.assignment.number_of_groups} groups; minimal for one-dimensional "
            "intervals.",
            flush=True,
        )

        # Step 2: decide every nonempty pattern alone by its intersection.
        patterns = all_commonality_patterns(number_products)
        feasible, bounds = interval_commonality(intervals, patterns)
        sizes = np.sum(patterns[feasible], axis=1)
        counts = ", ".join(
            f"{int(np.sum(sizes == size))} of size {size}" for size in np.unique(sizes)
        )
        print(
            f"Feasible patterns: {int(np.sum(feasible))} of {patterns.shape[0]} ({counts}).",
            flush=True,
        )

        # Step 3: the first feasible patterns in library order become the overlays.
        overlay_indices = np.flatnonzero(feasible)[:maximum].astype(np.int64)
        for row in overlay_indices:
            print(
                f"  overlay: products {_products(patterns[row])} share "
                f"{_interval(float(bounds[row, 0]), float(bounds[row, 1]))}",
                flush=True,
            )
        print(
            "The grouping answers which complete cover needs the fewest component variants. "
            "The pattern table answers which product subsets can share one value at all.",
            flush=True,
        )
        result = SharedIntervalResult(
            intervals=intervals,
            grouping=grouping,
            patterns=patterns,
            feasible=feasible,
            pattern_bounds=bounds,
            overlay_indices=overlay_indices,
        )
        # The figure is drawn only when it is saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            path = None if archive is None or archive.path is None else archive.path
            figures.append(
                _draw_figure(result, None if path is None else path / "shared_intervals.png")
            )
    if figures:
        import matplotlib.pyplot as plt

        if show_figures:
            # A blocking show returns when the user closes the window.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Group six product intervals, decide every product subset, record the run below "
            "RESULTS in the current folder, and show its figure."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    # The library adds no log handlers. Display its INFO records, if any, while the run works.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
