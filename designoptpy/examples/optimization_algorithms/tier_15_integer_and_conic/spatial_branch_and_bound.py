# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why spatial branch-and-bound splits a box even after finding a low cost.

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

The full search recomputes the curvature interval on each smaller box.
If the lower endpoint becomes nonnegative, the cost is already convex there.
The solver needs no correction on that box.

Compare decision.png with a run that stops after those first three boxes.
How much improvement does the global bound still allow?::

    from examples.optimization_algorithms.tier_15_integer_and_conic import (
        spatial_branch_and_bound as lesson,
    )
    short = lesson.run(results_folder=None,show_figures=False, max_boxes=3)
    print(short.point, short.status, short.absolute_gap)

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip the run folder. After import, run(keep_figures=True)
leaves the views open for inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from designoptpy.core.io import RunArchive
from designoptpy.core.plotting.style import ITEM_COLORS
from designoptpy.point import (
    OptimizationProblem,
    OptimizationStatus,
    SpatialBranchAndBoundIteration,
    SpatialBranchAndBoundOptions,
    SpatialBranchAndBoundResult,
    spatial_branch_and_bound,
)


def run(
    *,
    max_boxes: int = 100,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> SpatialBranchAndBoundResult:
    """Check the first split and the final bound against the two known minima.

    Parameters
    ----------
    max_boxes : int
        Nonnegative limit on visited boxes.
    results_folder : str, Path or None, default="RESULTS"
        Parent of the run folder. None writes no files.
    show_figures : bool, default=True
        Show the figures after recording the run.
    keep_figures : bool, default=False
        Leave the figures open for inspection and return without waiting.
    animate : bool
        False selects still figures only.
    save_gifs : bool
        Save each replay alongside its still image.

    Returns
    -------
    SpatialBranchAndBoundResult
        Full search with lower bounds and local results for each box.

    Raises
    ------
    ArithmeticError
        The recorded evidence disagrees with the analytic minima.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("spatial_branch_and_bound", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(lambda x: (x[:, 0] ** 2 - 1) ** 2, [0], [-2], [2])
        result = spatial_branch_and_bound(
            problem,
            options=SpatialBranchAndBoundOptions(max_iterations=max_boxes),
            gradient_function=lambda scalar, x: 4 * x * (x**2 - 1),
            interval_hessians=lambda box: [[[12 * box[0] ** 2 - 4]]],
        )
        explain_steps(result)
        boxes = check_solution(result) if result.status is OptimizationStatus.OPTIMAL else ([])
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                boxes,
                folder,
                show_figures,
                keep_figures,
                animate=animate,
                save_gifs=save_gifs,
            )
        return result


def explain_steps(result: SpatialBranchAndBoundResult) -> None:
    """Trace the decisions and check the recorded result."""
    for box in result.history[:3]:
        assert isinstance(box, SpatialBranchAndBoundIteration)
        a, b = box.bounds.lower[0], box.bounds.upper[0]
        midpoint = (a + b) / 2
        # The corrected derivative vanishes here for the original box and its two halves.
        minimum = (midpoint**2 - 1) ** 2 - (b - a) ** 2 / 2
        print(
            f"Box [{a:g}, {b:g}] gives {minimum:g} at x = {midpoint:g} after correction.",
            "Checked bound",
            box.node_bound,
            "Global bound",
            box.lower_bound,
        )
    print(
        result.status.value,
        result.point,
        "Cost",
        result.objective_value,
        "Gap",
        result.absolute_gap,
        "Boxes",
        result.n_iterations,
        "Objective evaluations",
        result.counts.objective,
    )


def check_solution(result: SpatialBranchAndBoundResult) -> list[SpatialBranchAndBoundIteration]:
    """Check the full run and return the data for the decision figure."""
    boxes = [row for row in result.history[:3] if isinstance(row, SpatialBranchAndBoundIteration)]
    if not (
        result.status is OptimizationStatus.OPTIMAL
        and result.feasible
        and result.bound_rigorous
        and np.allclose(np.array([row.node_bound for row in boxes], dtype=float), [-7, -2, -2])
        and np.allclose(np.array([row.lower_bound for row in boxes], dtype=float), [-7, -7, -2])
        and boxes[2].objective_value == 0
        and result.objective_value == 0
        and abs(result.point[0]) == 1
        and result.lower_bound is not None
        and result.lower_bound <= 0
        and result.absolute_gap is not None
        and 0 <= result.absolute_gap <= 1e-5
    ):
        raise ArithmeticError(
            "The first split must tighten the bound and the full run must certify zero."
        )
    for box, local in zip(boxes, result.relaxation_runs[:3], strict=True):
        midpoint = (box.bounds.lower[0] + box.bounds.upper[0]) / 2
        if not (np.isclose(local.result.point[0], midpoint) and np.isclose(box.alpha[0], 2)):
            raise ArithmeticError(
                "The first three corrected curves must reach their minima at the midpoints."
            )
    print("The third box leaves a gap of 2. Final lower bound", result.lower_bound)
    return boxes


def plot_run(
    result: SpatialBranchAndBoundResult,
    boxes: list[SpatialBranchAndBoundIteration],
    folder: Path | None,
    show: bool,
    keep: bool,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting import figure_style
    from designoptpy.point import plotting as plots

    method = "Spatial branch-and-bound"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        record(
            "constraints",
            plots.plot_constraint_optimization_progress(
                result, optimization_method=method, animate=None if animate else False
            ),
        )
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        if boxes:
            with plt.rc_context(figure_style(font_size=14)):
                figure = plt.figure(figsize=(12.8, 7.7), layout="none")
                _draw(figure, result, boxes)
            record("decision", figure)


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
            x_best, best = boxes[2].point[0], boxes[2].objective_value
            gap = best - bound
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
            axes.text(-1.75, bound - 1.4, f"Gap {gap:g}", ha="center", color=ink)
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
        "After the first split the gap is still $0 - (-2) = 2$. "
        f"The full search checks {result.n_iterations} boxes.",
        ha="center",
        color=ink,
        fontsize=15,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="open no windows")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--static", action="store_true", help="disable animation and sliders")
    parser.add_argument("--no-gif", action="store_true", help="skip GIF export")
    args = parser.parse_args()
    run(
        results_folder=None if args.no_save else "RESULTS",
        show_figures=not args.no_show,
        animate=not args.static,
        save_gifs=not args.no_gif,
    )
