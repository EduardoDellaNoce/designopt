# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how one Gomory cut can prove an integer optimum at the root.

Run ``python examples/simple_examples/branch_and_bound.py`` from ``designoptpy``.
Minimize ``-x - y`` for integers in ``-3 <= x <= 4`` and ``-2 <= y <= 6``
subject to ``3x + 3y <= 17``. The points with integer coordinates form a
lattice. The example checks every lattice point in this box.

Branch-and-bound starts with a relaxation that allows fractional coordinates.
At the root, the entire segment ``x + y = 17/3`` inside the box minimizes
the relaxed cost. At its upper end, ``y = 6`` and ``x = -1/3``. Branching
on x splits the search into ``x <= -1`` and ``x >= 0``. The first child
finds (-1, 6). The second still contains part of the minimizing segment.
The search must exclude any improvement there before it can stop.

Branch-and-cut can remove that entire segment in one step. The slack
``s = 17 - 3x - 3y`` measures the unused allowance. Each integer design
uses a multiple of three. A feasible one therefore leaves at least two
units unused. Here the Gomory mixed-integer cut ``s >= 2`` reduces to
``x + y <= 5``. It raises the lower bound on cost to -5. The design
(-1, 6) attains that bound. The cut needs another linear program at the
root, so a smaller tree alone does not measure running time.
See :mod:`designoptpy.point.methods.branch_and_bound`.

The script saves console output and a figure in ``RESULTS/branch_and_bound/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect each node from ``designoptpy``::

    from examples.simple_examples.branch_and_bound import run
    plain, cut = run(results_folder=None, keep_figures=True)
    for step in plain.history:
        print(step.iteration, step.branch_variable, step.incumbent, step.lower_bound)
    print(cut.history[0].global_cuts, cut.absolute_gap)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.arrays import IntArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import GOOD_COLOR, ITEM_COLORS, darker_color
from designoptpy.point import (
    Bounds,
    BranchAndBoundIteration,
    BranchAndBoundOptions,
    BranchAndBoundResult,
    LinearProgram,
    OptimizationStatus,
    branch_and_bound,
)


def _draw(
    figure: Figure,
    feasible: IntArray,
    nodes: list[BranchAndBoundIteration],
    root: BranchAndBoundIteration,
    splits: int,
) -> None:
    """Compare the removed strip with the gap left by ordinary branching."""
    ink, gray = "#12283d", "#42566e"
    blue, green, purple = darker_color(ITEM_COLORS[0], 0.75), darker_color(GOOD_COLOR), "#833978"
    figure.suptitle(
        f"How can one Gomory cut replace {splits} splits?", fontsize=22, color=ink, y=0.965
    )
    figure.text(
        0.5,
        0.87,
        r"Minimize $-x-y$ for integers $x$ and $y$ with $3x+3y\leq 17$, "
        r"$-3\leq x\leq 4$ and $-2\leq y\leq 6$.",
        ha="center",
        color=gray,
        fontsize=16,
    )
    lattice = figure.add_axes((0.07, 0.303, 0.375, 0.45))
    search = figure.add_axes((0.55, 0.303, 0.405, 0.45))
    lattice.set_title("The cut removes the hatched strip", pad=15, color=ink, fontsize=17)
    search.set_title("When does each search close the gap?", pad=15, color=ink, fontsize=17)
    for axes in (lattice, search):
        axes.spines[:].set_visible(False)
        axes.grid(False)
        axes.tick_params(length=0, colors=gray)
        axes.xaxis.label.set_color(ink)
        axes.yaxis.label.set_color(ink)

    lattice.set(
        xlim=(-3.35, 4.35),
        ylim=(-2.45, 6.5),
        xticks=range(-3, 5),
        yticks=range(-2, 7),
        xlabel="$x$",
        ylabel="$y$",
    )
    lattice.fill([-3, -3, -1, 4, 4], [-2, 6, 6, 1, -2], color="#ecf3f9")
    lattice.fill([-1, -1 / 3, 4, 4], [6, 6, 5 / 3, 1], fc="#efd6e8", ec=purple, hatch="///", lw=0)
    lattice.plot([-1 / 3, 4], [6, 5 / 3], "--", color=purple, lw=2)
    lattice.plot([-1, 4], [6, 1], color=green, lw=2.5)
    best = feasible.sum(axis=1) == 5
    for points, dot_color, size in ((feasible[~best], blue, 7), (feasible[best], green, 11)):
        lattice.plot(*points.T, "o", ms=size, mec="white", mew=1, color=dot_color)
    lattice.annotate(
        "Relaxed optima\n" r"$x+y = 17/3$",
        xy=(1.1, 17 / 3 - 1.1),
        xytext=(2.65, 5.2),
        ha="center",
        color=purple,
        linespacing=1.35,
        arrowprops={"arrowstyle": "->", "color": purple, "lw": 1.6},
    )

    visits = [step.iteration for step in nodes]
    lower = np.array([step.lower_bound for step in nodes], dtype=float)
    costs = np.array([step.incumbent for step in nodes], dtype=float)
    last = visits[-1]
    search.set(
        xlim=(0, last + 1),
        ylim=(-5.95, -4.74),
        xticks=[1, 5, 10, 15, last],
        yticks=[-17 / 3, -5],
        yticklabels=["$-17/3$", "$-5$"],
        xlabel="Nodes visited",
        ylabel="Cost",
    )
    search.step(visits, lower, where="post", marker="o", ms=5, color=blue, lw=2.5)
    search.plot(visits, costs, "o-", color=green, ms=5, lw=2.5)
    search.text(last / 2, -4.9, "Best integer cost without cut", ha="center", color=green)
    search.text(last / 2, -5.83, "Global lower bound without cut", ha="center", color=blue)
    search.annotate(
        "",
        xy=(last / 2, -5),
        xytext=(last / 2, -17 / 3),
        arrowprops={"arrowstyle": "<->", "color": gray, "lw": 1.7, "shrinkA": 5, "shrinkB": 5},
    )
    search.text(last / 2 + 0.7, -16 / 3, "Gap  $2/3$", va="center", color=ink)
    assert root.incumbent is not None
    for node, cost, label, offset, color in (
        (root.iteration, root.incumbent, "With cut", 2.8, purple),
        (last, costs[-1], "Without cut", -2.8, ink),
    ):
        search.plot(node, cost, "D", color=color, ms=11, mec="white")
        search.annotate(
            f"{label}\nNode {node}",
            xy=(node, cost),
            xytext=(node + offset, -5.28),
            color=color,
            ha="center",
            linespacing=1.3,
            arrowprops={"arrowstyle": "-", "shrinkB": 8, "color": color},
        )
    figure.text(
        0.255,
        0.14,
        r"The largest multiple of 3 up to 17 is 15, so $x+y\leq 5$."
        "\n"
        f"All {len(feasible)} integer solutions remain. The {best.sum()} large dots have $x+y=5$.",
        ha="center",
        linespacing=1.5,
        color=ink,
    )
    figure.text(
        0.75,
        0.14,
        f"Node {nodes[1].iteration} finds cost $-5$. Node {last} proves it optimal.\n"
        rf"One root plus two children per split gives $1 + 2 \times {splits} = {last}$ nodes.",
        ha="center",
        linespacing=1.5,
        color=ink,
    )
    figure.text(
        0.5,
        0.038,
        rf"With the cut $x+y\leq 5$, the bound and best cost agree at node {root.iteration}. "
        "Both are $-5$.",
        ha="center",
        color=ink,
        fontsize=16,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> tuple[BranchAndBoundResult, BranchAndBoundResult]:
    """Compare two searches against every integer pair in the box.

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
    plain, cut : BranchAndBoundResult
        Results with ordinary branching and with a Gomory cut, respectively.

    Raises
    ------
    ArithmeticError
        A recorded search or optimum disagrees with the illustrated geometry.
    """
    model = LinearProgram(
        np.array([-1.0, -1.0]),
        0.0,
        Bounds(np.array([-3.0, -2.0]), np.array([4.0, 6.0])),
        inequality_matrix=np.array([[3.0, 3.0]]),
        inequality_rhs=np.array([17.0]),
        integer_variables=np.array([0, 1]),
    )
    plain = branch_and_bound(model)
    cut = branch_and_bound(model, options=BranchAndBoundOptions(cuts="gomory"))

    pairs = np.array([(x, y) for x in range(-3, 5) for y in range(-2, 7)], dtype=np.int64)
    totals = pairs.sum(axis=1)
    original = 3 * totals <= 17
    if not np.array_equal(original, totals <= 5):
        raise ArithmeticError("The cut must preserve every feasible integer pair.")
    feasible = pairs[original]
    optimum = -totals[original].max()
    for result in (plain, cut):
        if not (
            result.status is OptimizationStatus.OPTIMAL
            and result.objective_value == result.lower_bound == optimum
            and result.absolute_gap == 0
            and np.any(np.all(feasible == result.point, axis=1))
            and -result.point.sum() == optimum
            and len(result.history) == result.n_iterations
        ):
            raise ArithmeticError("The checked gap must close at the enumerated optimum.")

    nodes = [step for step in plain.history if isinstance(step, BranchAndBoundIteration)]
    splits = sum(step.branch_variable is not None for step in nodes)
    root = cut.history[0]
    if not (
        isinstance(root, BranchAndBoundIteration)
        and len(cut.history) == 1
        and root.global_cuts == 1
        and root.lower_bound == root.incumbent == optimum
        and root.branch_variable is None
        and len(nodes) == 2 * splits + 1 > 2
        and nodes[0].branch_variable == 0
        and nodes[0].incumbent is None
        and np.array_equal(nodes[1].point, [-1, 6])
        and all(step.incumbent == optimum for step in nodes[1:])
        and all(step.lower_bound == -17 / 3 for step in nodes[:-1])
        and nodes[-1].lower_bound == optimum
    ):
        raise ArithmeticError("The node histories must show when each search closed the gap.")

    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("branch_and_bound", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(f"The cut x + y <= 5 keeps all {len(feasible)} feasible integer pairs.")
            print(f"After branching on x, node 2 finds {nodes[1].point} at cost {optimum}.")
            print(f"The global lower bound stays at -17/3 until node {len(nodes)}.")
            for label, result in (("Branch-and-bound", plain), ("Branch-and-cut", cut)):
                unit = "node" if len(result.history) == 1 else "nodes"
                print(
                    f"{label} visited {len(result.history)} {unit} and solved "
                    f"{result.counts.subproblems} linear programs. "
                    f"The final gap is {result.absolute_gap}."
                )
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=14)):
                    figure = plt.figure(figsize=(13.2, 7.6), layout="none")
                    _draw(figure, feasible, nodes, root, splits)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "branch_and_bound.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return plain, cut


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare branching with a Gomory cut.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)
