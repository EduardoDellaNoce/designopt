# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how the dual simplex reassigns three hours after a bound changes.

Run ``python examples/simple_examples/simplex_warm_start.py`` from ``designoptpy``.
A workshop can spend six hours on two jobs. Each hour on job x saves two
cost units. Each hour on job y saves one. The workshop minimizes the remaining
cost ``12 - 2x - y`` with nonnegative hours and ``x + y <= 6``.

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

The script saves console output and a figure in ``RESULTS/simplex_warm_start/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the saved rows and bound choices from ``designoptpy``::

    from examples.simple_examples.simplex_warm_start import run
    old, warm, cold = run(results_folder=None, keep_figures=True)
    print(old.basis, old.tableau)
    print(warm.basis, warm.dual_lower_bound)
    print(warm.n_iterations, cold.n_iterations)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import GOOD_COLOR, ITEM_COLORS, darker_color
from designoptpy.point import LinearProgrammingResult, OptimizationStatus, simplex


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


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> tuple[LinearProgrammingResult, LinearProgrammingResult, LinearProgrammingResult]:
    """Tighten one bound and compare a dual pivot with a fresh solve.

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
    old, warm, cold : LinearProgrammingResult
        Original result and both solutions of the revised problem, in that order.

    Raises
    ------
    ArithmeticError
        The saved basis, pivot paths or certified costs disagree with the illustration.
    """
    rows = ([-2.0, -1.0], 12.0, [[1.0, 1.0]], [6.0], None, None, [0.0, 0.0])
    old = simplex(*rows, None)
    if not (
        old.status is OptimizationStatus.OPTIMAL
        and old.basis is not None
        and old.basis.columns.tolist() == [0]
        and old.tableau is not None
        and np.allclose(old.tableau, [[1, 1, 1, 6]])
        and np.allclose(old.point, [6, 0])
    ):
        raise ArithmeticError("The original basis must give x = 6 - y - s.")

    upper = [3.0, np.inf]
    warm = simplex(*rows, upper, warm_start=old.basis)
    cold = simplex(*rows, upper)
    idle = np.array([upper[0], 0.0])
    idle_cost = 12 - 2 * idle[0]
    # Since x + y <= 6 and x <= 3, no plan costs less than 12 - 6 - 3.
    bound = 12 - 6 - upper[0]
    for result in (warm, cold):
        if not (
            result.status is OptimizationStatus.OPTIMAL
            and result.feasible
            and np.allclose(result.point, [3, 3])
            and np.isclose(result.objective_value, bound)
            and result.dual_lower_bound is not None
            and np.isclose(result.dual_lower_bound, bound)
        ):
            raise ArithmeticError("Both final plans must attain the independent cost bound.")
    if not (
        warm.n_iterations == len(warm.history) == 1
        and warm.basis is not None
        and warm.basis.columns.tolist() == [1]
        and warm.basis.at_upper[0]
        and np.allclose(warm.history[0].point, warm.point)
        and cold.n_iterations == len(cold.history) == 2
        and np.allclose(cold.initial_point, [0, 0])
        and np.allclose(cold.history[0].point, idle)
        and np.isclose(cold.history[0].objective_value, idle_cost)
        and np.allclose(cold.history[1].point, cold.point)
    ):
        raise ArithmeticError("The recorded pivots must follow the illustrated paths.")

    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("simplex_warm_start", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(f"The old plan {old.point} exceeds the new limit on x by 3 hours.")
            print(f"Leaving 3 hours idle costs {idle_cost:g}. Moving them to y costs {bound:g}.")
            for name, result in (("Warm", warm), ("Cold", cold)):
                unit = "pivot" if result.n_iterations == 1 else "pivots"
                print(f"{name} start used {result.n_iterations} {unit} on the revised problem.")
                for step in result.history:
                    print(
                        f"  Pivot {step.iteration} reached {step.point} at cost "
                        f"{step.objective_value:g}."
                    )
                print(f"The verified lower bound is {result.dual_lower_bound}.")
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=14)):
                    figure = plt.figure(figsize=(13.2, 7.8), layout="none")
                    _draw(figure, old, warm, cold, idle, idle_cost)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "simplex_warm_start.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return old, warm, cold


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare simplex starts after a bound changes.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)
