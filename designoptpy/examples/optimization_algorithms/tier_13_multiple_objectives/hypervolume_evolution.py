# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why hypervolume selection measures one front at a time.

Four integer choices give four pairs of costs. Both costs should be small.
The S metric selection evolutionary multiobjective algorithm (SMS-EMOA)
adds a child to three parents. One of these four designs must leave.

The reference point closes the rectangle above and to the right of each pair.
In two objectives, hypervolume is the area of the union of these rectangles.
A design's exclusive area disappears when that design leaves. The first
front covers the entire region. Including it would give designs A, B and C
zero exclusive area. Within the worst front, removing A costs one square
unit of area. Removing B would cost nine and removing C would cost two.
See :mod:`designoptpy.point.methods.hypervolume_evolution` for the selection rule.

Next, minimize squared distances to (0, 0) and (1, 0). At each x, y = 0
minimizes both distances. Along this segment reducing one cost increases
the other. The exact front satisfies sqrt(f1) + sqrt(f2) = 1. Its dominated
area up to (1, 1) is the integral of 2 sqrt(u) - u from 0 to 1, or 5/6.
The residual checks proximity. The area also detects gaps in coverage.

Move the reference in solve() farther from the front. How does that change
the exclusive areas of the outermost designs?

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
from matplotlib.patches import Rectangle

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.point import (
    HypervolumeEvolutionIteration,
    HypervolumeEvolutionOptions,
    MultiobjectiveOptimizationResult,
    OptimizationProblem,
    hypervolume_contributions,
    hypervolume_evolution,
    pareto_hypervolume,
)
from designoptpy.point import plotting as plots


def _costs(designs: FloatArray) -> FloatArray:
    """Look up the two costs of each integer choice."""
    table = np.array([[0, 0], [2, 6], [3, 3], [6, 1]], dtype=float)
    return np.take(table, designs[:, 0].astype(int), axis=0)


def _draw(figure: Figure, combined: FloatArray, step: HypervolumeEvolutionIteration) -> None:
    """Contrast coverage by all four designs with the three exclusive rectangles."""
    ink, gray = "#12283d", "#465a70"
    blue, purple = "#1c5985", "#962158"
    reference = step.reference_point
    assert reference is not None and step.contributions is not None
    figure.set_layout_engine("constrained", h_pad=0.17, w_pad=0.12)
    left, right = figure.subplots(1, 2)
    figure.suptitle(
        "SMS-EMOA compares exclusive area only within the worst front", fontsize=18, color=ink
    )
    for axes, title, caption in (
        (left, "1. Rank the four designs", "The design at (0, 0) dominates A, B and C."),
        (right, "2. Remove the smallest contributor", "Each number is the area lost on removal."),
    ):
        axes.set_title(title, fontsize=15, color=ink, pad=31)
        axes.text(0.5, 1.035, caption, transform=axes.transAxes, ha="center", color=gray)
        axes.set_aspect("equal")
        axes.set(xlim=(-0.3, 7.3), ylim=(-0.3, 7.55), xticks=range(8), yticks=range(8))
        axes.set_xlabel("First cost (minimize)")
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0)
        axes.grid(color="#e1e7ee", alpha=1, linewidth=0.7)
        axes.plot(*reference, "D", color=ink, markeredgecolor="white", markersize=9, zorder=5)
        axes.text(6.8, 7.16, "Reference (7, 7)", ha="right", color=ink)
    left.set_ylabel("Second cost (minimize)")

    left.add_patch(Rectangle((0, 0), *reference, facecolor="#e8eff6", edgecolor="#748ea7"))
    left.plot(*combined[0], "s", markersize=11, color=ink, markeredgecolor="white")
    left.text(0.25, 0.68, "First front (0, 0)", color=ink, fontsize=13)
    left.text(0.25, 0.25, "This design covers the entire square.", color=ink)
    left.text(0.4, 4.65, "A, B and C form the worst front.", color=ink, fontsize=14)
    left.text(0.4, 4.18, "Each adds zero area in the full population.", color=gray)
    right.plot(*combined[0], "s", markersize=11, color="#8094a9", markeredgecolor="white")
    right.text(
        0.25,
        0.25,
        "First front, not compared",
        color=gray,
        bbox={"fc": "white", "ec": "none", "pad": 1.5},
    )

    front = combined[step.candidate_indices]
    # The next x and the previous y bound each exclusive rectangle.
    limits = np.column_stack(
        (np.r_[front[1:, 0], reference[0]], np.r_[reference[1], front[:-1, 1]])
    )
    sizes = limits - front
    if not np.array_equal(sizes.prod(axis=1), step.contributions):
        raise ArithmeticError("The rectangles must match the measured contributions.")
    for x, y in front:
        right.add_patch(
            Rectangle((x, y), reference[0] - x, reference[1] - y, color="#e5e9ef", lw=0)
        )
    right.text(4.85, 6.5, "Shared area", ha="center", va="center", color=gray)
    for i, (x, y) in enumerate(front):
        left.plot(x, y, "o", markersize=10, color=gray, markeredgecolor="white")
        label = ("A", "B", "C (child)")[i]
        left.text(x - 0.2, y, label, ha="right", va="center", color=ink, fontsize=13)
        width, height = sizes[i]
        removed = step.candidate_indices[i] == step.removed_index
        color = purple if removed else blue
        right.add_patch(
            Rectangle(
                (x, y),
                width,
                height,
                facecolor="#f5d6e5" if removed else "#cde8f7",
                edgecolor=color,
                linewidth=1.5,
            )
        )
        right.text(
            x + width / 2,
            y + height / 2,
            f"{step.contributions[i]:g}",
            color=color,
            fontsize=19,
            ha="center",
            va="center",
        )
        right.plot(
            x,
            y,
            "X" if removed else "o",
            color=color,
            markersize=12,
            markeredgecolor="white",
            zorder=4,
        )
        decision = "Remove" if removed else "Keep"
        right.text(
            x - 0.22,
            y,
            f"{decision} {label}",
            color=color,
            fontsize=13,
            ha="right",
            va="center",
            bbox={"fc": "white", "ec": "none", "pad": 1.5},
        )


def _decision(draw: bool) -> Figure | None:
    """Check one selection and optionally illustrate it with the recorded values."""
    problem = OptimizationProblem.from_bounds(
        _costs, [[0], [1], [2]], [0], [3], integer_variables=[0]
    )
    options = HypervolumeEvolutionOptions(
        population_size=3,
        max_iterations=1,
        hypervolume_reference_point=np.array([7.0, 7.0]),
        mutation_index=0,
        rng=10,
    )
    result = hypervolume_evolution(problem, options=options)
    step = result.history[0]
    assert isinstance(step, HypervolumeEvolutionIteration)
    combined = np.vstack((_costs(problem.initial_design), step.offspring_objectives))
    if not (
        np.array_equal(step.offspring, [[3]])
        and step.reference_point is not None
        and np.array_equal(step.reference_point, [7, 7])
        and np.array_equal(step.candidate_indices, [1, 2, 3])
        and step.contributions is not None
        and np.array_equal(step.contributions, [1, 9, 2])
        and step.removed_index == 1
        and np.array_equal(result.final_population_objectives, combined[[0, 2, 3]])
        and np.array_equal(result.pareto_objectives, [[0, 0]])
    ):
        raise ArithmeticError("Expected child C to replace A in the worst front.")
    full = hypervolume_contributions(combined, step.reference_point)
    if full is None or np.any(full[step.candidate_indices] != 0):
        raise ArithmeticError("The first front must cover all three candidates.")

    # The worst front is ordered by increasing first objective.
    x, y = combined[1:].T
    areas = (np.r_[x[1:], 7] - x) * (np.r_[7, y[:-1]] - y)
    print("Exclusive rectangle areas", areas)
    if not np.allclose(areas, step.contributions):
        raise ArithmeticError("The recorded contributions differ from the exclusive areas.")
    print(f"Exclusive areas of A, B and C among all four designs: {full[1:]}")
    print(f"Exclusive areas within the worst front: {step.contributions}")
    print("The child C replaces A. Only (0, 0) reaches the archive.")
    if not draw:
        return None
    with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
        figure = plt.figure(figsize=(10.5, 7))
        _draw(figure, combined, step)
    return figure


def solve() -> MultiobjectiveOptimizationResult:
    """Return the full search for the segment joining the two targets."""

    def distances(points: FloatArray) -> FloatArray:
        x, y = points.T
        return np.column_stack((x**2 + y**2, (1 - x) ** 2 + y**2))

    problem = OptimizationProblem.from_bounds(distances, np.empty((0, 2)), [0, -0.5], [1, 0.5])
    options = HypervolumeEvolutionOptions(
        population_size=16,
        max_iterations=150,
        hypervolume_reference_point=np.array([1.3, 1.3]),
        rng=7,
    )
    result = hypervolume_evolution(problem, options=options)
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
        else RunArchive("hypervolume_evolution", results_folder=Path(results_folder))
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
