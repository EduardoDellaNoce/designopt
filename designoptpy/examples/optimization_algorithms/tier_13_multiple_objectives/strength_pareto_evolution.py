# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why the Strength Pareto Evolutionary Algorithm 2 (SPEA2) updates neighbor distances.

Choose a location x between 0 and 8. Minimize its distances to both ends.
Moving closer to one end increases the other distance. All six initial locations
are nondominated, but the mating archive has only four places.

SPEA2 removes one crowded location at a time. Compare distances to the closest
neighbor first. If several locations tie for the minimum, compare their next
distances. Here the Euclidean distance between objective vectors equals the gap
in x times the square root of two. The figure uses gaps to simplify the comparison.

Three runs select the initial archive with six, five and four places. This isolates
the two removals before any mating. Design 4 would go second if the algorithm
used the original distances. Removing design 3 doubles its nearest gap.
See :mod:`designoptpy.point.methods.strength_pareto_evolution` for the selection rules.

Next, minimize squared distances to (0, 0) and (1, 0). At each x, y = 0
minimizes both distances. Along this segment reducing one cost increases
the other. The exact front satisfies sqrt(f1) + sqrt(f2) = 1. Its dominated
area up to (1, 1) is the integral of 2 sqrt(u) - u from 0 to 1, or 5/6.
The residual checks proximity. The area also detects gaps in coverage.

Try archive_size=8 in solve(). How does the largest gap in the front change?
The archive now also faces dominated candidates. Each contributes to the
strength of every design that dominates it. A dominated design inherits
the sum of its dominators' strengths as a cost.

Run this file directly. Use --no-show to save the figures without windows.
Use --no-save to skip recording. After import, run(keep_figures=True)
leaves the views open for inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    MultiobjectiveOptimizationResult,
    OptimizationProblem,
    StrengthParetoEvolutionOptions,
    pareto_hypervolume,
    strength_pareto_evolution,
)
from designoptpy.point import plotting as plots


def _objectives(points: FloatArray) -> FloatArray:
    """Measure distance to each end of the interval."""
    return np.hstack((points, 8 - points))


def _gaps(result: MultiobjectiveOptimizationResult) -> dict[int, list[int]]:
    """Read neighbor distances from the selected front in units of one location gap."""
    front = result.pareto_objectives
    distances = np.linalg.norm(front[:, None] - front, axis=2)
    gaps = np.abs(front[:, None, 0] - front[:, 0])
    if not np.allclose(distances, np.sqrt(2) * gaps):
        raise ArithmeticError("Each gap must scale to the Euclidean objective distance.")
    return {
        int(x): sorted(int(gap) for gap in row if gap > 0)
        for x, row in zip(front[:, 0], gaps, strict=True)
    }


def _draw(
    figure: Figure,
    results: dict[int, MultiobjectiveOptimizationResult],
    gaps: dict[int, dict[int, list[int]]],
) -> None:
    """Compare the two archive decisions and the changing distance from design 4."""
    ink, gray = "#12283d", "#42566e"
    blue, purple = "#265c90", TOL_BRIGHT["purple"]
    figure.suptitle("Why design 4 survives the second removal", fontsize=20, y=0.965, color=ink)
    figure.text(
        0.5,
        0.885,
        r"SPEA2 keeps four of six designs labeled by $x$. "
        r"A gap of 1 in $x$ spans $\sqrt{2}$ on the front.",
        ha="center",
        color=gray,
        fontsize=13,
    )
    figure.text(
        0.5,
        0.845,
        "The tables show all designs tied for the smallest gap and track design 4 in blue.",
        ha="center",
        color=gray,
        fontsize=13,
    )
    left, right = figure.subplots(1, 2)
    figure.subplots_adjust(left=0.065, right=0.98, bottom=0.192, top=0.76, wspace=0.145)
    for axes, size, title, caption in (
        (
            left,
            6,
            "First, remove design 3",
            "Designs 1, 3 and 4 tie on the first three gaps.\n"
            "Design 3 has the smallest fourth gap.",
        ),
        (
            right,
            5,
            "Next, remove design 1",
            "Only designs 0 and 1 still have a gap of 1.\nDesign 1 has the smaller second gap.",
        ),
    ):
        (removed,) = gaps[size].keys() - gaps[size - 1].keys()
        neighbor = min((x for x in gaps[size] if x != 4), key=lambda x: abs(x - 4))
        axes.set_title(title, fontsize=16, pad=10, color=ink)
        axes.set_aspect("equal")
        axes.set(xlim=(-0.6, 8.6), ylim=(-0.6, 8.6), xticks=range(0, 9, 2), yticks=range(0, 9, 2))
        axes.set_xlabel(r"Distance to 0, $f_1=x$")
        axes.set_ylabel(r"Distance to 8, $f_2=8-x$")
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0, colors=gray)
        axes.grid(False)
        front = results[size].pareto_objectives
        axes.plot(*front.T, color="#b4c1ce", linewidth=1.6)
        axes.plot([4, neighbor], [4, 8 - neighbor], lw=4, color=blue)
        for x, y in front:
            marker, color = ("D", blue) if x == 4 else ("o", ink)
            if x == removed:
                marker, color = "X", purple
            axes.plot(
                x,
                y,
                marker,
                color=color,
                markersize=13 if marker != "o" else 10,
                markeredgecolor="white",
                zorder=3,
            )
            axes.annotate(
                f"{x:g}",
                xy=(x, y),
                xytext=(12, 10),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=14,
                color=color,
            )
        midpoint = (4 + neighbor) / 2
        axes.annotate(
            f"Nearest gap for design 4\n"
            f"{gaps[size][4][0]} {'unit' if size == 6 else 'units'} to design {neighbor}",
            xy=(midpoint, 8 - midpoint),
            xytext=(6.1, 7.15),
            ha="center",
            va="center",
            linespacing=1.4,
            fontsize=13,
            color=blue,
            arrowprops={"arrowstyle": "->", "color": blue, "lw": 1.3, "shrinkB": 4},
        )

        # Preserve the first tie for display, including designs eliminated from later ties.
        nearest = gaps[size][removed][0]
        tied = sorted(x for x, row_gaps in gaps[size].items() if row_gaps[0] == nearest)
        displayed = sorted(set(tied) | {4})
        for rank, distance in enumerate(gaps[size][removed], start=1):
            closest = [x for x in tied if gaps[size][x][rank - 1] == distance]
            if len(closest) == 1:
                break
            tied = closest
        else:
            raise ArithmeticError("The illustration requires a unique smallest distance list.")
        axes.text(0.35, 3.21, "Gaps in $x$, nearest first", color=gray, fontsize=12)
        columns = np.arange(rank + 1) * 0.92 + 0.67
        axes.fill_between([0.3, 1.04], 2.32 - 0.64 * len(displayed), 2.95, color="#edf2f7", lw=0)
        for col, label in enumerate(["$x$", "1st", "2nd", "3rd", "4th"][: rank + 1]):
            axes.text(columns[col], 2.55, label, ha="center", color=gray, fontsize=12)
        axes.hlines(2.38, 0.3, columns[-1] + 0.36, color="#aebcca", linewidth=1)
        for row, design in enumerate(displayed):
            y = 2.0 - 0.64 * row
            for col, value in enumerate([design, *gaps[size][design][:rank]]):
                highlight = col == rank and design == removed
                if design == 4 and col == 1:
                    axes.plot(columns[col], y, "o", markersize=18, mfc="white", mec=blue, mew=1.5)
                if highlight:
                    axes.plot(columns[col], y, "o", markersize=18, color=purple)
                color = purple if design == removed else blue if design == 4 else ink
                axes.text(
                    columns[col],
                    y - 0.035,
                    str(value),
                    color="white" if highlight else color,
                    ha="center",
                    va="center",
                    fontsize=13,
                )
        axes.text(
            0.5,
            -0.165,
            caption,
            transform=axes.transAxes,
            ha="center",
            va="top",
            fontsize=13,
            color=ink,
            linespacing=1.4,
        )


def _decision(draw: bool) -> Figure | None:
    """Check one selection and optionally illustrate it with the recorded values."""
    problem = OptimizationProblem.from_bounds(_objectives, [[0], [1], [3], [4], [6], [8]], [0], [8])
    results: dict[int, MultiobjectiveOptimizationResult] = {}
    for size in (6, 5, 4):
        options = StrengthParetoEvolutionOptions(
            population_size=6, archive_size=size, max_iterations=0, rng=3
        )
        results[size] = strength_pareto_evolution(problem, options=options)
    gaps = {size: _gaps(result) for size, result in results.items()}
    for size, removed in ((6, 3), (5, 1)):
        ranking = sorted(gaps[size], key=gaps[size].__getitem__)
        if ranking[0] != removed or set(ranking[1:]) != gaps[size - 1].keys():
            raise ArithmeticError("The archive must remove the most crowded design.")
    if not (
        sorted(gaps[6], key=gaps[6].__getitem__)[1] == 4
        and gaps[6][0][:2] == [1, 3]
        and gaps[6][4][:2] == [1, 2]
        and gaps[5][4][:2] == [2, 3]
    ):
        raise ArithmeticError("Removing design 3 must change the second choice.")

    for size in (6, 5, 4):
        print(f"{size} places keep designs {sorted(gaps[size])}.")
    print("Removing design 3 doubles the nearest gap for design 4, so design 1 goes next.")
    if not draw:
        return None
    with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
        figure = plt.figure(figsize=(10.5, 7.0), layout="none")
        _draw(figure, results, gaps)
    return figure


def solve() -> MultiobjectiveOptimizationResult:
    """Return the full search for the segment joining the two targets."""

    def distances(points: FloatArray) -> FloatArray:
        x, y = points.T
        return np.column_stack((x**2 + y**2, (1 - x) ** 2 + y**2))

    problem = OptimizationProblem.from_bounds(distances, np.empty((0, 2)), [0, -0.5], [1, 0.5])
    options = StrengthParetoEvolutionOptions(
        population_size=20, archive_size=16, max_iterations=20, rng=7
    )
    result = strength_pareto_evolution(problem, options=options)
    costs = result.pareto_objectives
    residual = np.sqrt(costs).sum(axis=1) - 1
    area = pareto_hypervolume(costs, np.ones(2))
    print("Full search", result.status.value, result.counts.objective, "evaluations")
    print(len(costs), "archived designs. Largest absolute front residual", np.max(np.abs(residual)))
    print("Dominated area up to (1, 1)", area, "Exact area", 5 / 6)
    return result


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> MultiobjectiveOptimizationResult:
    """Run the lesson and compare the result with the known solution.

    Parameters
    ----------
    results_folder : str or Path or None
        Parent of the run folder. None disables recording.
    show_figures : bool
        Open the figures. Close the windows to resume unless keep_figures is true.
    keep_figures : bool
        Leave the figures open for interactive work.

    Returns
    -------
    MultiobjectiveOptimizationResult
        Observed front and generation history for the two squared distances.

    Raises
    ------
    ArithmeticError
        A recorded decision disagrees with the worked example.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("strength_pareto_evolution", results_folder=Path(results_folder))
    ) as archive:
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        existing = set(plt.get_fignums())
        try:
            draw = folder is not None or show_figures or keep_figures
            decision = _decision(draw)
            result = solve()
            if draw:
                with plt.ioff():
                    views = {
                        "front": plots.plot_point_multiobjective_optimization_results(result).figure
                    }
                    assert decision is not None
                    views["selection"] = decision
                    if folder is not None:
                        for label, view in views.items():
                            save_figure(view, folder / f"{label}.png")
            if show_figures:
                plt.show(block=not keep_figures)
            return result
        except BaseException:
            keep_figures = False
            raise
        finally:
            if not keep_figures:
                for number in set(plt.get_fignums()) - existing:
                    plt.close(number)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="open no windows")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    args = parser.parse_args()
    run(results_folder=None if args.no_save else "RESULTS", show_figures=not args.no_show)
