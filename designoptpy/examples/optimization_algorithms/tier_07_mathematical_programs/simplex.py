# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how the dual simplex reassigns three hours after a bound changes.

A workshop can spend six hours on two jobs. Each hour on job x saves two
cost units. Each hour on job y saves one. The workshop minimizes the remaining
cost ``12 - 2x - y`` with nonnegative hours and ``x + y <= 6``.

The cold run starts at the origin, a feasible vertex. A pivot exchanges
a basic variable with another variable and can move to an adjacent vertex.
On the revised problem the first pivot spends three hours on x, the
better saving per hour. The next pivot assigns the remaining hours to y.

The original optimum assigns all six hours to x. The simplex basis identifies
the variable determined by the constraint row. Here the row gives
``x = 6 - y - s``, where the slack s counts idle hours. Both y and s are zero.
Substitution gives the cost ``y + 2s``. The coefficients 1 and 2 are the
reduced costs. Both are nonnegative, so the basis is dual feasible.

A new limit of three hours on x makes the plan infeasible. It leaves the
reduced costs unchanged. Increasing either y or s by one reduces x by one.
The dual ratio test chooses y because it costs less per hour of repair.
One pivot puts x at its new upper bound and lets the row determine y.
The new plan attains the lower bound ``12 - (x + y) - x >= 12 - 6 - 3 = 3``.

The comparison counts pivots on the revised problem only. It excludes the
original solve and the work to reconstruct the basis. A warm start can take
more pivots on other programs. See :mod:`designoptpy.point.methods.simplex`.

Compare run().history[0].point with run().point. Why is the first
plan feasible but still too expensive? In decision.png compare both starts.

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip the run folder. After import, run(keep_figures=True)
leaves the views open for inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from itertools import pairwise
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting.style import GOOD_COLOR, ITEM_COLORS, darker_color
from designoptpy.point import LinearProgrammingResult, simplex


def _warm_start() -> tuple[LinearProgrammingResult, LinearProgrammingResult]:
    """Reuse the original basis after reducing the hours available on x."""
    rows = ([-2.0, -1.0], 12.0, [[1.0, 1.0]], [6.0], None, None, [0.0, 0.0])
    old = simplex(*rows, None)
    assert old.basis is not None
    warm = simplex(*rows, [3.0, np.inf], warm_start=old.basis)
    excess = old.point[0] - 3
    print("Reassign", excess, "hours. Cost if idle", 2 * excess, "Cost on y", excess)
    print("Warm start", warm.status.value, warm.point, "Pivots", warm.n_iterations)
    return old, warm


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> LinearProgrammingResult:
    """Run the lesson and optionally draw the recorded steps.

    Parameters
    ----------
    results_folder : str or Path or None
        Parent of the run folder. None disables recording.
    show_figures : bool
        Open the figures. Close the windows to resume unless keep_figures is true.
    keep_figures : bool
        Leave the figures open for interactive work.
    animate : bool
        False selects still figures only.
    save_gifs : bool
        Save each replay alongside its still image.

    Returns
    -------
    LinearProgrammingResult
        Full solve of the revised problem from the origin.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("simplex", results_folder=Path(results_folder))
    ) as archive:
        result = simplex(
            [-2.0, -1.0], 12.0, [[1.0, 1.0]], [6.0], None, None, [0.0, 0.0], [3.0, np.inf]
        )
        explain_steps(result)
        old, warm = check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                old,
                warm,
                folder,
                show_figures,
                keep_figures,
                animate=animate,
                save_gifs=save_gifs,
            )
        return result


def explain_steps(result: LinearProgrammingResult) -> None:
    """Trace the decisions and check the recorded result."""
    # Job x saves more per hour. The first limit reached ends this pivot.
    first_x = min(3.0, 6.0)
    print("Predicted first vertex", [first_x, 0.0], "Recorded", result.history[0].point)
    print("Hours left for y", 6 - first_x, "Final plan", result.point)
    x, y = result.point
    print("Largest violation", max(0.0, -x, -y, x - 3, x + y - 6))
    print(
        "Cost above 12 - 6 - 3", (12 - 2 * x - y) - 3, "Solver lower bound", result.dual_lower_bound
    )


def check_solution(
    result: LinearProgrammingResult,
) -> tuple[LinearProgrammingResult, LinearProgrammingResult]:
    """Check the full run and return the data for the decision figure."""
    print(result.status.value, result.point, "Cost", result.objective_value)
    print("Iterations", result.n_iterations)
    old, warm = _warm_start()
    return old, warm


def plot_run(
    result: LinearProgrammingResult,
    old: LinearProgrammingResult,
    warm: LinearProgrammingResult,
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

    method = "Simplex"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        with plt.rc_context(figure_style(font_size=14)):
            figure = plt.figure(figsize=(13.2, 7.8), layout="none")
            _draw(figure, old, warm, result, np.array([3.0, 0.0]), 6.0)
        record("decision", figure)


def _draw(
    figure: Figure,
    old: LinearProgrammingResult,
    warm: LinearProgrammingResult,
    cold: LinearProgrammingResult,
    idle: FloatArray,
    idle_cost: float,
) -> None:
    """Compare the basis repair with the recorded cold pivots on the same region."""
    ink, gray = "#12283d", "#42566e"
    blue, purple, green = darker_color(ITEM_COLORS[0], 0.75), "#833978", darker_color(GOOD_COLOR)
    figure.suptitle(
        "How should the workshop reassign three hours?", fontsize=22, color=ink, y=0.967
    )
    figure.text(
        0.5,
        0.875,
        r"Minimize cost $12 - 2x - y$ with $x + y \leq 6$ hours and $x,y \geq 0$."
        r"   The new limit is $x \leq 3$.",
        color=gray,
        fontsize=16,
        ha="center",
    )
    left = figure.add_axes((0.075, 0.3, 0.40, 0.47))
    right = figure.add_axes((0.565, 0.3, 0.40, 0.47))
    left.set_title(
        f"Warm start from the old basis ({warm.n_iterations} dual pivot)",
        fontsize=17,
        color=ink,
        pad=13,
    )
    right.set_title(
        f"Cold start from zero ({cold.n_iterations} primal pivots)", fontsize=17, color=ink, pad=13
    )
    for axes, result in ((left, warm), (right, cold)):
        axes.set(
            xlim=(-0.2, 6.7),
            ylim=(-0.2, 6.6),
            xticks=range(7),
            yticks=range(7),
            xlabel="Hours on job $x$",
            ylabel="Hours on job $y$",
        )
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0, colors=gray)
        axes.xaxis.label.set_color(ink)
        axes.yaxis.label.set_color(ink)
        axes.grid(False)
        axes.fill([0, 3, 3, 0], [0, 0, 3, 6], color="#e1f1eb")
        axes.fill([3, 6, 3], [0, 0, 3], color="#f4e8f1")
        axes.plot([0, 0, 6, 0], [6, 0, 0, 6], lw=1.6, color=gray)
        axes.vlines(3, 3 if axes is right else 0, 6.2, color=purple, lw=2, linestyles="--")
        axes.text(3.2, 5.85, "New limit  $x=3$", va="center", color=purple)
        axes.text(1.48, 5.22, "$x+y=6$", ha="center", va="center", color=gray, rotation=-35)
        axes.text(1.23, 2.84, "Feasible", color=green, ha="center")
        axes.text(3.96, 0.69, "Excluded", color=purple, ha="center")

        # The old row still gives x = 6. The warm result's initial_point is clipped
        # to the box, so use the old basic solution to show the violation.
        start = old.point if result is warm else cold.initial_point
        path = [start, *(step.point for step in result.history)]
        for origin, target in pairwise(path):
            axes.annotate(
                "",
                xy=(target[0], target[1]),
                xytext=(origin[0], origin[1]),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": blue,
                    "lw": 3,
                    "shrinkA": 6,
                    "shrinkB": 8,
                    "mutation_scale": 20,
                },
            )
        axes.plot(*start, "o", ms=12, mec="white", mew=1.5, color=ink, zorder=4)
        axes.plot(*result.point, "D", color=green, ms=13, mec="white", mew=1.5, zorder=5)
        axes.text(
            3.23,
            3.37,
            f"Best plan (3, 3)\nCost {result.objective_value:g}",
            va="center",
            linespacing=1.3,
            color=green,
        )

    left.annotate(
        "Old plan (6, 0)\nCost 0\nNow infeasible",
        xy=(old.point[0], old.point[1]),
        xytext=(5.65, 1.9),
        ha="center",
        color=ink,
        arrowprops={"arrowstyle": "-", "color": ink, "shrinkB": 8},
    )
    left.plot(*idle, "o", ms=10, markerfacecolor="white", mec=gray, mew=1.8, zorder=4)
    left.annotate(
        f"Rejected repair\n3 h idle, cost {idle_cost:g}",
        xy=(idle[0], idle[1]),
        xytext=(1.38, 0.92),
        color=gray,
        ha="center",
        arrowprops={"arrowstyle": "-", "color": gray, "shrinkB": 7},
    )
    first = cold.history[0]
    right.plot(*first.point, "o", color=blue, ms=11, mec="white", mew=1.5, zorder=4)
    right.text(0.15, 0.35, "Start (0, 0)\nCost 12", color=ink)
    for step, (x, y) in enumerate(((1.5, 0), (3, 1.5)), start=1):
        right.text(
            x,
            y,
            str(step),
            ha="center",
            va="center",
            color="white",
            fontsize=12,
            bbox={"boxstyle": "circle,pad=0.16", "fc": blue, "ec": "none"},
            zorder=5,
        )
    right.annotate(
        f"Pivot 1 (3, 0)\nCost {first.objective_value:g}",
        xy=(first.point[0], first.point[1]),
        xytext=(1.48, 1.32),
        ha="center",
        color=blue,
        arrowprops={"arrowstyle": "-", "color": blue, "shrinkB": 8},
    )
    for level, warm_line, cold_line in (
        (
            0.18,
            "Each hour cut from $x$ costs 1 on $y$ or 2 if idle.",
            "The origin is feasible. Each pivot cuts cost.",
        ),
        (
            0.145,
            "The limit leaves both reduced costs positive.",
            "Pivot 1 assigns 3 hours to job $x$.",
        ),
        (
            0.11,
            "The dual feasible basis needs one pivot to shift 3 hours to $y$.",
            "Pivot 2 assigns the remaining 3 hours to job $y$.",
        ),
    ):
        figure.text(0.275, level, warm_line, ha="center", color=ink, fontsize=15)
        figure.text(0.765, level, cold_line, ha="center", color=ink, fontsize=15)
    figure.text(
        0.5,
        0.039,
        r"Both solves reach cost 3, the lower bound from $12-(x+y)-x \geq 12-6-3$."
        "   Counts exclude the original solve.",
        ha="center",
        color=gray,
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
