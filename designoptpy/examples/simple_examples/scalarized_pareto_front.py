# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how two scalarizations choose different points on the same front.

Run ``python examples/simple_examples/scalarized_pareto_front.py`` from ``designoptpy``.
Both objectives of the Zitzler-Deb-Thiele problem 1 (ZDT1) are minimized.
On its reference front, ``f2 = 1 - sqrt(f1)``. Lowering either objective
increases the other. Minimizing each objective separately gives the payoff
table. Its rows are the endpoints (0, 1) and (1, 0).

Scalarization turns a choice of tradeoff into one scalar optimization problem.
Here each grid has two intervals. The figure compares the middle grid points.

* Epsilon constraints limit f2 to 0.5 and minimize f1. The blue region
  contains attainable pairs within the limit. No design reaches a point
  below the reference front. The leftmost allowed point has ``f1 = (1 - 0.5)**2``.
* Equal Chebyshev weights minimize the larger deviation from the ideal (0, 0).
  With both weights equal to 0.5, the auxiliary bound t gives a square of
  side 2t. The first square to touch the front has ``f1 = f2`` at contact.
  This example turns off augmentation to isolate the maximum.

The curve comes from the benchmark formula. The markers come from local
solves. The driver checks dominance among observed feasible points.
See :mod:`designoptpy.point.methods.scalarized_pareto_front`.

The script saves console output and a figure in ``RESULTS/scalarized_pareto_front/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the bound and the two objectives in Python from ``designoptpy``::

    from examples.simple_examples.scalarized_pareto_front import run
    epsilon, chebyshev = run(results_folder=None, keep_figures=True)
    print(epsilon.payoff_table)
    for row in chebyshev.subproblems:
        if row.method == "chebyshev":
            print(row.parameters, row.result.point[-1], row.objectives, row.result.status)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.point import (
    OptimizationProblem,
    OptimizationStatus,
    ScalarizedParetoFrontOptions,
    ScalarizedParetoFrontResult,
    scalarized_pareto_front,
)
from designoptpy.point.benchmarks import pareto_reference_front, zdt


def _selection(front: ScalarizedParetoFrontResult, method: str) -> tuple[FloatArray, float]:
    """Check the illustrated payoff rows and recover the middle grid observation."""
    if (
        front.status is not OptimizationStatus.EVALUATIONS_COMPLETED
        or not np.allclose(front.payoff_table, [[0, 1], [1, 0]], atol=1e-6)
        or front.ideal is None
        or not np.allclose(front.ideal, [0, 0], atol=1e-6)
    ):
        raise ArithmeticError("The illustration requires a complete grid and both ZDT1 endpoints.")
    for index in front.archive_indices:
        row = front.subproblems[index]
        if row.method != method or not np.allclose(row.parameters, 0.5):
            continue
        if row.objectives is None or not row.result.feasible:
            break
        if method == "epsilon-constraint":
            limit = float(row.parameters[0])
            expected = [(1 - limit) ** 2, limit]
        else:
            limit = float(row.result.point[-1] / row.parameters[0])
            expected = [limit, limit]
        reference = pareto_reference_front("ZDT1", row.objectives[None, :1])
        if np.allclose(row.objectives, expected) and np.allclose(row.objectives, reference[0]):
            return row.objectives, limit
    raise ArithmeticError(f"The {method} archive lacks the expected middle grid point.")


def _draw(
    figure: Figure,
    endpoints: FloatArray,
    limited: FloatArray,
    epsilon: float,
    balanced: FloatArray,
    side: float,
) -> None:
    """Compare the active objective limit with the smallest touching square."""
    ink, gray = "#12283d", "#465971"
    blue, orange = "#006795", "#a63e14"
    figure.text(
        0.5,
        0.945,
        "Two ways to choose a tradeoff on the ZDT1 front",
        ha="center",
        color=ink,
        fontsize=20,
    )
    figure.text(
        0.5,
        0.89,
        "The dark curve is the reference front. Open squares mark the individual minima.",
        ha="center",
        color=gray,
        fontsize=13,
    )
    left, right = figure.subplots(1, 2)
    figure.subplots_adjust(left=0.075, right=0.97, top=0.77, bottom=0.23, wspace=0.24)
    curve = pareto_reference_front("ZDT1", np.linspace(0, 1, 501)[:, None] ** 2)
    for axes in (left, right):
        axes.spines[:].set_visible(False)
        axes.grid(False)
        axes.set_aspect("equal")
        ticks = [0, 0.25, 0.5, 0.75, 1]
        axes.set(xlim=(-0.035, 1.035), ylim=(-0.035, 1.035), xticks=ticks, yticks=ticks)
        axes.tick_params(colors=gray, length=0, pad=5, labelsize=11)
        axes.set_xlabel("First objective $f_1$", color=ink, fontsize=13)
        axes.set_ylabel("Second objective $f_2$", color=ink, fontsize=13)
        axes.plot([0, 0, 1], [1, 0, 0], color="#91a2b3", lw=1.2, zorder=1)
        axes.plot(*curve.T, lw=2.8, color=ink, zorder=3)
        axes.plot(
            *endpoints.T,
            "s",
            color=ink,
            markerfacecolor="white",
            markeredgewidth=2,
            markersize=9,
            zorder=4,
        )
    left.set_title("Epsilon constraint", fontsize=16, color=blue, pad=13)
    left.fill_between(
        *curve.T,
        epsilon,
        where=curve[:, 1] <= epsilon,
        interpolate=True,
        color="#d4edf7",
        zorder=0,
    )
    left.plot([0, limited[0]], [epsilon, epsilon], color=blue, lw=1.8, ls="--")
    left.annotate(
        "",
        xy=limited,
        xytext=(1, epsilon),
        arrowprops={
            "arrowstyle": "-|>",
            "color": blue,
            "lw": 2,
            "mutation_scale": 17,
            "shrinkA": 0,
            "shrinkB": 10,
        },
    )
    left.text(0.68, 0.55, rf"Limit $f_2 \leq {epsilon:.2f}$", ha="center", fontsize=13, color=blue)
    left.text(
        0.745,
        0.355,
        "Attainable and\nwithin the limit",
        linespacing=1.4,
        ha="center",
        va="center",
        fontsize=12,
        color=blue,
    )
    left.plot(*limited, "o", ms=13, color=blue, markeredgecolor="white", mew=1.5, zorder=5)
    left.annotate(
        f"({limited[0]:.2f}, {limited[1]:.2f})",
        xy=limited,
        xytext=(0.48, 0.8),
        ha="center",
        fontsize=15,
        color=blue,
        arrowprops={"arrowstyle": "-", "color": blue, "lw": 1.3, "shrinkB": 9},
    )

    right.set_title("Chebyshev with equal weights", fontsize=16, color=orange, pad=13)
    right.add_patch(
        Rectangle((0, 0), side, side, facecolor="#ffe7ce", edgecolor=orange, lw=2, zorder=2)
    )
    right.annotate(
        "",
        xy=balanced,
        xytext=(0, 0),
        arrowprops={"arrowstyle": "-|>", "color": orange, "lw": 2, "shrinkB": 9},
    )
    right.plot(*balanced, "D", ms=12, color=orange, markeredgecolor="white", mew=1.5, zorder=5)
    right.annotate(
        f"({balanced[0]:.3f}, {balanced[1]:.3f})",
        xy=balanced,
        xytext=(0.54, 0.8),
        ha="center",
        fontsize=15,
        color=orange,
        arrowprops={"arrowstyle": "-", "color": orange, "lw": 1.3, "shrinkB": 9},
    )
    right.plot(0, 0, "o", color=ink, ms=7, zorder=4)
    right.text(0.128, 0.024, "Ideal", ha="center", fontsize=12, color=ink)
    right.text(
        0.74,
        0.55,
        r"Minimize $\max(f_1, f_2)$",
        ha="center",
        fontsize=13,
        color=orange,
    )
    for axes, explanation in (
        (left, "Move left along the limit to find\nthe smallest feasible $f_1$."),
        (
            right,
            "Grow a square from the ideal point.\nStop when its corner touches the front.",
        ),
    ):
        figure.text(
            axes.get_position().x0 + axes.get_position().width / 2,
            0.075,
            explanation,
            ha="center",
            va="center",
            color=ink,
            fontsize=13,
            linespacing=1.35,
        )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> tuple[ScalarizedParetoFrontResult, ScalarizedParetoFrontResult]:
    """Compare an epsilon constraint and equal Chebyshev weights on ZDT1.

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
    tuple[ScalarizedParetoFrontResult, ScalarizedParetoFrontResult]
        Epsilon and Chebyshev results, each with its payoff table and local runs.

    Raises
    ------
    ArithmeticError
        A payoff table or selected archive point differs from the reference geometry.
    """
    problem = OptimizationProblem.from_bounds(zdt, [0.5, 0], [0, 0], [1, 1])
    options = ScalarizedParetoFrontOptions(partitions=2, augmentation=0)
    epsilon = scalarized_pareto_front(problem, method="epsilon-constraint", options=options)
    chebyshev = scalarized_pareto_front(problem, method="chebyshev", options=options)
    limited, cap = _selection(epsilon, "epsilon-constraint")
    balanced, side = _selection(chebyshev, "chebyshev")

    figure: Figure | None = None
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("scalarized_pareto_front", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(f"The two payoff endpoints are\n{epsilon.payoff_table.round(6)}")
            print(f"Limiting f2 to {cap:.2f} gives {limited.round(6)}.")
            print(f"Equal weights give {balanced.round(6)} with square side {side:.6f}.")
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                    figure = plt.figure(figsize=(10.5, 7), layout="none")
                    _draw(figure, epsilon.payoff_table, limited, cap, balanced, side)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "scalarized_pareto_front.png")
        if show_figures:
            plt.show(block=not keep_figures)
    except BaseException:
        if figure is not None:
            plt.close(figure)
        raise
    if figure is not None and not keep_figures:
        plt.close(figure)
    return epsilon, chebyshev


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two scalarizations on the ZDT1 front.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
