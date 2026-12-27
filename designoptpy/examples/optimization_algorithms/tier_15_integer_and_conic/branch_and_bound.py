# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how one Gomory cut can prove an integer optimum at the root.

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

In decision.png, compare the hatched strip with the gap between the bounds.
The history plots show the best integer design so far, called the incumbent.
The start stands in for it until the solver finds the first incumbent.

Try stopping after the first child. Can the search rule out a better design?::

    from examples.optimization_algorithms.tier_15_integer_and_conic import (
        branch_and_bound as lesson,
    )
    short = lesson.search(max_nodes=2)
    print(short.status, short.point, short.lower_bound, short.absolute_gap)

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

from designoptpy.core.arrays import IntArray
from designoptpy.core.io import RunArchive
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


def search(*, max_nodes: int = 10_000, use_cut: bool = False) -> BranchAndBoundResult:
    """Search the lattice with a nonnegative node limit and optional Gomory cuts."""
    model = LinearProgram(
        np.array([-1.0, -1.0]),
        0.0,
        Bounds(np.array([-3.0, -2.0]), np.array([4.0, 6.0])),
        inequality_matrix=np.array([[3.0, 3.0]]),
        inequality_rhs=np.array([17.0]),
        integer_variables=np.array([0, 1]),
    )

    options = BranchAndBoundOptions(max_nodes=max_nodes, cuts="gomory" if use_cut else "none")
    return branch_and_bound(model, options=options)


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> tuple[BranchAndBoundResult, BranchAndBoundResult]:
    """Compare two searches against every integer pair in the box.

    Parameters
    ----------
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
    plain, cut : BranchAndBoundResult
        Results with ordinary branching and with a Gomory cut, respectively.

    Raises
    ------
    ArithmeticError
        A recorded search or optimum disagrees with the illustrated geometry.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("branch_and_bound", results_folder=Path(results_folder))
    ) as archive:
        plain = search()
        cut = search(use_cut=True)
        explain_steps(plain, cut)
        feasible, nodes, root, splits = check_solution(plain, cut)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                plain,
                feasible,
                nodes,
                root,
                splits,
                folder,
                show_figures,
                keep_figures,
                animate=animate,
                save_gifs=save_gifs,
            )
        return plain, cut


def explain_steps(plain: BranchAndBoundResult, cut: BranchAndBoundResult) -> None:
    """Trace the decisions and check the recorded result."""
    # Where the relaxed edge meets y = 6, x lies strictly between two integers.
    x = 17 / 3 - 6
    print(f"At y = 6 the relaxation gives x = {x:.4f}.")
    print(f"Split at x <= {np.floor(x):g} and x >= {np.ceil(x):zg}.")
    first = plain.history[1]
    assert isinstance(first, BranchAndBoundIteration)
    print(
        "First incumbent",
        first.point,
        "Cost",
        first.incumbent,
        "Global lower bound",
        first.lower_bound,
    )
    bound = -(17 // 3)
    print(f"The cut gives cost >= {bound}. No branch can improve on that cost once we reach it.")
    for label, result in (("Branch-and-bound", plain), ("Branch-and-cut", cut)):
        print(
            label,
            result.status.value,
            result.point,
            "Cost",
            result.objective_value,
            "Gap",
            result.absolute_gap,
            "Nodes",
            result.n_iterations,
            "Linear programs",
            result.counts.subproblems,
        )


def check_solution(
    plain: BranchAndBoundResult, cut: BranchAndBoundResult
) -> tuple[IntArray, list[BranchAndBoundIteration], BranchAndBoundIteration, int]:
    """Check the full run and return the data for the decision figure."""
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
            and result.feasible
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
    print(f"The cut keeps all {len(feasible)} feasible integer pairs. Minimum cost {optimum}.")
    print(f"Without cuts, the global lower bound stays at -17/3 until node {len(nodes)}.")
    return feasible, nodes, root, splits


def plot_run(
    result: BranchAndBoundResult,
    feasible: IntArray,
    nodes: list[BranchAndBoundIteration],
    root: BranchAndBoundIteration,
    splits: int,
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

    method = "Branch-and-bound without cuts"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record(
            "contour",
            plots.plot_point_optimization_contour_2d(
                result.problem.objective, result.problem.bounds
            ),
        )
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        with plt.rc_context(figure_style(font_size=14)):
            figure = plt.figure(figsize=(13.2, 7.6), layout="none")
            _draw(figure, feasible, nodes, root, splits)
        record("decision", figure)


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
