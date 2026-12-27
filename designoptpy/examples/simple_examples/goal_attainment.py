# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how goal attainment moves the minimax solution.

Run ``python examples/simple_examples/goal_attainment.py`` from ``designoptpy``.
The objectives x and 1 - x pull the design in opposite directions.
Minimax lowers an upper bound t on both objectives. Their sum is one,
so their maximum is at least 0.50. They reach this bound when they tie.

Now set upper goals of 0.60 and 0.90. With unit weights, goal attainment
lowers an upper bound gamma on both deviations from their goals. The
deviations sum to -0.50, so their maximum is at least -0.25. They tie
at x = 0.35. Both objectives lie 0.25 below their goals at this design.

The shaded regions show all feasible bounds within the plotted ranges.
Sequential quadratic programming finds the marked designs. The constant
sums above explain why they minimize these particular problems.
See :mod:`designoptpy.point.methods.goal_attainment` for other weights.

The script saves console output and a figure in ``RESULTS/goal_attainment/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the two final constraint records in Python from ``designoptpy``::

    from examples.simple_examples.goal_attainment import run
    minimax, goals = run(results_folder=None, keep_figures=True)
    for result in (minimax, goals):
        print(result.point, result.final_constraints.inequality)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.point import (
    ConstrainedOptimizationResult,
    OptimizationProblem,
    goal_attainment_problem,
    goal_outcomes,
    minimax_problem,
    sequential_quadratic_programming,
)

_GOALS = (0.60, 0.90)


def _objectives(points: FloatArray) -> FloatArray:
    """Return two objective values that sum to one at each design."""
    x = points[:, 0]
    return np.column_stack((x, 1 - x))


def _draw(
    figure: Figure,
    minimax: ConstrainedOptimizationResult,
    goals: ConstrainedOptimizationResult,
) -> None:
    """Show the lowest feasible upper bound before and after subtracting the goals."""
    ink, gray = "#12283d", "#465971"
    blue, rust = "#006795", "#a63e14"
    figure.text(
        0.5,
        0.945,
        "How goals move the minimax solution",
        ha="center",
        fontsize=20,
        color=ink,
    )
    figure.text(
        0.5,
        0.89,
        "An upper bound must lie on or above both lines. The lowest feasible bound is marked.",
        ha="center",
        fontsize=13,
        color=gray,
    )
    left, right = figure.subplots(1, 2)
    figure.subplots_adjust(left=0.09, right=0.975, bottom=0.215, top=0.75, wspace=0.35)
    left.set_title("Minimax", fontsize=16, pad=32, color=ink)
    right.set_title("Goal attainment with unit weights", fontsize=16, pad=32, color=ink)
    left.text(
        0.5,
        1.035,
        "The objectives tie at the minimum",
        transform=left.transAxes,
        color=gray,
        ha="center",
        fontsize=13,
    )
    right.text(
        0.5,
        1.035,
        rf"Goals of ${_GOALS[0]:.2f}$ for $f_1$ and ${_GOALS[1]:.2f}$ for $f_2$",
        transform=right.transAxes,
        color=gray,
        ha="center",
        fontsize=13,
    )
    left.set_ylabel("Bound on objectives  $t$", color=ink)
    right.set_ylabel(r"Bound on deviations  $\gamma$", color=ink)
    x = np.linspace(0, 1, 201)
    values = _objectives(x[:, None])
    halo = [withStroke(linewidth=5, foreground="white")]
    for axes, result, lines, symbol in (
        (left, minimax, values, "t"),
        (right, goals, values - _GOALS, r"\gamma"),
    ):
        design, bound = result.point
        axes.set(
            xlim=(0, 1),
            ylim=(bound - 0.65, bound + 0.65),
            xticks=np.linspace(0, 1, 5),
            yticks=np.round(bound + np.linspace(-0.5, 0.5, 5), 2),
        )
        axes.set_xlabel("Design $x$", color=ink, labelpad=6)
        axes.spines[["top", "left", "right"]].set_visible(False)
        axes.spines["bottom"].set_color("#b5c3d0")
        axes.tick_params(length=0, pad=7, colors=gray)
        axes.grid(False)
        axes.grid(axis="y", color="#dce3eb", alpha=1, lw=0.8)
        axes.fill_between(x, lines.max(axis=1), bound + 0.65, color="#dceff6", zorder=1)
        axes.plot(x, lines[:, 0], color=blue, lw=2.8)
        axes.plot(x, lines[:, 1], color=rust, lw=2.8, ls=(0, (5.5, 2.5)))
        axes.text(
            design,
            bound + 0.44,
            "Feasible bounds",
            ha="center",
            fontsize=13,
            color=ink,
        )
        axes.plot(design, bound, "o", ms=13, color=ink, markeredgecolor="white", zorder=5)
        axes.text(
            design,
            bound - 0.24,
            f"$x={design:.2f}$\n${symbol}={bound:.2f}$",
            ha="center",
            va="center",
            linespacing=1.5,
            color=ink,
            fontsize=14,
            path_effects=halo,
        )
    left.text(0.09, 0.29, "$f_1=x$", color=blue, fontsize=14, path_effects=halo)
    left.text(0.70, 0.35, "$f_2=1-x$", color=rust, fontsize=14, path_effects=halo)
    right.text(0.02, -0.35, "$f_1-0.60$", color=blue, fontsize=14, path_effects=halo)
    right.text(0.64, -0.43, "$f_2-0.90$", color=rust, fontsize=14, path_effects=halo)
    right.hlines(0, 0, 1, lw=1.3, color=gray, ls=":", zorder=2)
    right.text(0.835, 0.037, "Goal threshold", ha="center", color=gray, fontsize=12)
    right.annotate(
        "",
        xy=(goals.point[0], goals.point[1]),
        xytext=(goals.point[0], 0),
        arrowprops={"arrowstyle": "-|>", "color": ink, "lw": 1.6, "shrinkA": 0, "shrinkB": 7},
    )
    right.text(
        goals.point[0] + 0.025,
        goals.point[1] / 3,
        f"${-goals.objective_value:.2f}$",
        color=ink,
        va="center",
        fontsize=13,
    )
    figure.text(
        0.5,
        0.076,
        "Shaded points on or below the dotted line meet both goals.",
        ha="center",
        fontsize=13,
        color=ink,
    )
    figure.text(
        0.5,
        0.027,
        rf"At $x={goals.point[0]:.2f}$, the deviations tie. Both objectives lie "
        rf"${-goals.objective_value:.2f}$ below their goals.",
        ha="center",
        fontsize=14,
        color=ink,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> tuple[ConstrainedOptimizationResult, ConstrainedOptimizationResult]:
    """Solve the minimax and goal attainment problems and compare their bounds.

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
    tuple of ConstrainedOptimizationResult
        Minimax and goal attainment results in that order. Each point holds
        the design and the upper bound.

    Raises
    ------
    ArithmeticError
        A solve misses the predicted tie or a goal remains unmet.
    """
    problem = OptimizationProblem.from_bounds(_objectives, [0.2], [0], [1])
    minimax = sequential_quadratic_programming(minimax_problem(problem))
    goals = sequential_quadratic_programming(goal_attainment_problem(problem, _GOALS, [1, 1]))
    for result, targets in ((minimax, (0.0, 0.0)), (goals, _GOALS)):
        deviations = _objectives(result.point[None, :1])[0] - targets
        if not (
            result.success
            and result.feasible
            and result.final_constraints is not None
            and np.allclose(result.final_constraints.inequality, 0, atol=1e-7)
            and np.allclose(deviations, result.point[1], rtol=0, atol=1e-7)
            and np.isclose(result.objective_value, result.point[1], rtol=0, atol=1e-7)
        ):
            raise ArithmeticError("Both constraints must be active at each solution.")
    if goal_outcomes(goals) != (True, True):
        raise ArithmeticError("Both objectives must meet their goals.")

    figure: Figure | None = None
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("goal_attainment", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(f"Minimax gives x = {minimax.point[0]:.2f} and t = {minimax.point[1]:.2f}.")
            print(
                f"Goal attainment gives x = {goals.point[0]:.2f} and gamma = {goals.point[1]:.2f}."
            )
            print(f"Both objectives lie {-goals.objective_value:.2f} below their goals.")
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                    figure = plt.figure(figsize=(10.5, 7), layout="none")
                    _draw(figure, minimax, goals)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "goal_attainment.png")
        if show_figures:
            plt.show(block=not keep_figures)
    except BaseException:
        if figure is not None:
            plt.close(figure)
        raise
    if figure is not None and not keep_figures:
        plt.close(figure)
    return minimax, goals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare goal attainment with minimax.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
