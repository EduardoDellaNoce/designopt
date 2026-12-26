# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why spatial branch-and-bound splits a box even after finding a low cost.

Run ``python examples/simple_examples/spatial_branch_and_bound.py`` from ``designoptpy``.
The search minimizes ``f(x) = (x² - 1)²`` on [-2, 2]. The cost is a square.
It reaches zero at both -1 and 1. Can the solver prove this in three boxes?

The second derivative ``12x² - 4`` lies in [-4, 44] throughout the box.
On an interval [a, b], adding ``2(x - a)(x - b)`` raises the second derivative
by 4. The resulting curve is convex and stays below or on the cost curve.
Such a curve is a convex underestimator. Its largest downward correction
is half the squared width, at the midpoint. Halving the width therefore
reduces this correction to a quarter of its original size.

On the full interval the underestimator is ``x⁴ - 7``. Its minimum is -7.
After splitting at zero, the two curves together give ``x⁴ - 4|x| + 1``.
Each half has a horizontal tangent at its midpoint, where the value is -2.
Convexity on each half makes these tangents lower bounds. Both halves must
be checked before the global lower bound can rise. See
:mod:`~designoptpy.point.methods.spatial_branch_and_bound`.

The script saves console output and a figure under
``RESULTS/spatial_branch_and_bound/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect each box and the global bound from ``designoptpy``::

    from examples.simple_examples.spatial_branch_and_bound import run
    result = run(results_folder=None, keep_figures=True)
    for box in result.history:
        print(box.bounds, box.alpha, box.node_bound, box.lower_bound)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import ITEM_COLORS
from designoptpy.point import (
    Interval,
    OptimizationProblem,
    OptimizationStatus,
    SpatialBranchAndBoundIteration,
    SpatialBranchAndBoundOptions,
    SpatialBranchAndBoundResult,
    spatial_branch_and_bound,
)


def _draw(
    figure: Figure,
    result: SpatialBranchAndBoundResult,
    boxes: list[SpatialBranchAndBoundIteration],
) -> None:
    """Compare the recorded relaxation curves on the same cost scale."""
    ink, gray = "#12283d", "#42566e"
    blue, gold = ITEM_COLORS[0], "#956300"
    figure.suptitle(
        "How does splitting a box raise the lower bound?", y=0.965, fontsize=22, color=ink
    )
    figure.text(
        0.5,
        0.865,
        r"On $[a,b]$, the correction $2(x-a)(x-b)\leq 0$ adds 4 to $f''(x)\geq -4$, "
        "making the curve convex.",
        ha="center",
        color=gray,
        fontsize=16,
    )
    figure.legend(
        handles=[
            Line2D([], [], lw=3, color=ink, label=r"Cost $f(x)=(x^2-1)^2$"),
            Line2D([], [], lw=3, color=blue, label="Convex underestimator per box"),
            Line2D([], [], lw=2, color=gold, ls="--", label="Checked lower bound"),
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.797),
        ncols=3,
        frameon=False,
        labelcolor=ink,
    )
    for center, title, indices in (
        (0.27, "Original box of width 4", (0,)),
        (0.75, "Two halves of width 2", (1, 2)),
    ):
        axes = figure.add_axes((center - 0.197, 0.263, 0.394, 0.42))
        axes.set_title(title, fontsize=17, pad=12, color=ink)
        axes.set(
            xlim=(-2.1, 2.1),
            ylim=(-8.0, 10.0),
            xticks=[-2, -1, 0, 1, 2],
            yticks=[-7, -2, 0, 4, 9],
            xlabel="Design $x$",
        )
        if indices == (0,):
            axes.set_ylabel("Value", color=ink)
        axes.xaxis.label.set_color(ink)
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0, colors=gray, pad=6)
        axes.grid(False)
        axes.grid(axis="y", color="#dce5ef", lw=1)
        bound = boxes[indices[-1]].lower_bound
        assert bound is not None
        axes.hlines(bound, -2, 2, color=gold, lw=2, ls="--", zorder=3)
        for i in indices:
            box = boxes[i].bounds
            relaxation = result.relaxation_runs[i].result
            x = np.linspace(box.lower[0], box.upper[0], 301)
            cost = result.merit_function(x[:, None])
            curve = relaxation.merit_function(x[:, None])
            axes.fill_between(x, curve, cost, color="#e2eff8")
            axes.plot(x, cost, lw=3, color=ink)
            axes.plot(x, curve, lw=2.6, color=blue)
            mid = relaxation.point[0]
            axes.plot(mid, bound, "o", ms=11, color=gold, mec="white", mew=1.5, zorder=4)
            if len(indices) == 2 and mid < 0:
                continue  # The gap bracket marks this drop beside the best design.
            axes.annotate(
                "",
                xy=(mid, bound),
                xytext=(mid, float(result.merit_function([mid])[0])),
                arrowprops={"arrowstyle": "->", "lw": 1.8, "color": ink, "shrinkB": 6},
            )
        if len(indices) == 2:
            x_best, best = result.point[0], result.objective_value
            axes.plot(x_best, best, "D", color=ink, ms=10, mec="white", mew=1.5, zorder=5)
            axes.annotate(
                f"Best cost {best:g}",
                xy=(x_best, best),
                xytext=(x_best, 2.8),
                ha="center",
                color=ink,
                arrowprops={"arrowstyle": "-", "color": ink, "shrinkB": 6},
            )
            axes.plot([-1.7, -1.8, -1.8, -1.7], [best, best, bound, bound], color=ink, lw=1.6)
            axes.text(-1.75, bound - 1.4, f"Gap {result.absolute_gap:g}", ha="center", color=ink)
        width = boxes[indices[0]].bounds.width[0]
        correction = boxes[indices[0]].alpha[0] * width**2 / 4
        figure.text(
            center,
            0.143,
            rf"Midpoint drop   $\mathrm{{width}}^2/2 = {width:g}^2/2 = {correction:g}$",
            color=ink,
            ha="center",
        )
        figure.text(
            center,
            0.099,
            f"Global lower bound   ${bound:g}$",
            color=gold,
            ha="center",
        )
    figure.text(
        0.5,
        0.029,
        "The search stops after the original box and its two halves. "
        f"The gap is still ${result.objective_value:g} - ({result.lower_bound:g})"
        f" = {result.absolute_gap:g}$.",
        ha="center",
        color=ink,
        fontsize=15,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> SpatialBranchAndBoundResult:
    """Compare the original box and its first two children.

    Parameters
    ----------
    results_folder : str, Path or None, default="RESULTS"
        Parent of the run folder. None writes no files.
    show_figures : bool, default=True
        Show the figure after recording the run.
    keep_figures : bool, default=False
        Leave the figure open for inspection and return without waiting.

    Returns
    -------
    SpatialBranchAndBoundResult
        Checked lower bounds, best design and local results for all three boxes.

    Raises
    ------
    ArithmeticError
        The recorded evidence disagrees with the analytic minima or the box limit.
    """
    problem = OptimizationProblem.from_bounds(lambda x: (x[:, 0] ** 2 - 1) ** 2, [0], [-2], [2])
    result = spatial_branch_and_bound(
        problem,
        options=SpatialBranchAndBoundOptions(max_iterations=3),
        gradient_function=lambda scalar, x: 4 * x * (x**2 - 1),
        interval_hessians=lambda box: [[[Interval(-4, 44)]]],
    )
    boxes = [row for row in result.history if isinstance(row, SpatialBranchAndBoundIteration)]
    if not (
        result.status is OptimizationStatus.MAX_ITERATIONS
        and result.bound_rigorous
        and [row.node_bound for row in boxes] == [-7, -2, -2]
        and [row.lower_bound for row in boxes] == [-7, -7, -2]
        and result.objective_value == 0
        and abs(result.point[0]) == 1
        and result.absolute_gap == 2
    ):
        raise ArithmeticError("The third box must raise the global bound from -7 to -2.")
    for box, run_record in zip(boxes, result.relaxation_runs, strict=True):
        midpoint = (box.bounds.lower[0] + box.bounds.upper[0]) / 2
        if run_record.result.point[0] != midpoint or box.alpha[0] != 2:
            raise ArithmeticError("Each shifted curve must have its minimum at the midpoint.")

    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("spatial_branch_and_bound", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print("The curvature is at least -4. The quadratic correction adds 4 to it.")
            for box in boxes:
                print(
                    f"Box [{box.bounds.lower[0]:g}, {box.bounds.upper[0]:g}] "
                    f"has lower bound {box.node_bound:g}. "
                    f"The global lower bound is {box.lower_bound:g}."
                )
            print(
                f"The best cost is {result.objective_value:g} at x = {result.point[0]:g}. "
                f"The search stops at the box limit with a gap of {result.absolute_gap:g}."
            )
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=14)):
                    figure = plt.figure(figsize=(12.8, 7.7), layout="none")
                    _draw(figure, result, boxes)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "spatial_branch_and_bound.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return result


def _main() -> None:
    """Run the lesson with optional recording and display."""
    parser = argparse.ArgumentParser(description="Inspect one spatial branch-and-bound split.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)


if __name__ == "__main__":
    _main()
