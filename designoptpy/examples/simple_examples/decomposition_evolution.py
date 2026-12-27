# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why one child wins two different subproblems in decomposition evolution.

Run ``python examples/simple_examples/decomposition_evolution.py`` from ``designoptpy``.
The multiobjective evolutionary algorithm based on decomposition (MOEA/D)
assigns a population slot to each pair of objective weights. Here the objectives
are the coordinates themselves. Both should be small, but their sum must reach 2.

The figure stops at the first child, generated for A. Slot A uses the three nearest weight pairs,
including its own. B and C are equally far from A in weight space. D lies farther
away. Differential variation produces the child A + (B - C) = (0, 2).

The ideal point combines the smallest observed value of each objective.
The child lowers the first minimum to zero. The new ideal point (0, 0)
violates the constraint. It serves only as a reference for scoring.
Each neighbor weights the two distances from this point. Its Tchebycheff
score is the larger weighted distance. The lower score wins each comparison.
See :mod:`designoptpy.point.methods.decomposition_evolution` for the update rules.

The script saves output and a figure in ``RESULTS/decomposition_evolution/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect later children in a Python session started in ``designoptpy``.
Rows 0 to 3 correspond to A through D. A replacement index of -1 marks an unused entry::

    from examples.simple_examples.decomposition_evolution import run
    result = run(results_folder=None, keep_figures=True)
    generation = result.history[0]
    print(generation.parents, generation.offspring, generation.replacements)
    print(generation.population, result.pareto_designs)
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
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    DecompositionEvolutionIteration,
    DecompositionEvolutionOptions,
    LinearConstraints,
    MultiobjectiveOptimizationResult,
    OptimizationProblem,
    decomposition_evolution,
)


def _draw(
    figure: Figure,
    initial: FloatArray,
    generation: DecompositionEvolutionIteration,
    old_ideal: FloatArray,
    ideal: FloatArray,
    old_score: float,
    current_scores: FloatArray,
    child_scores: FloatArray,
) -> None:
    """Connect the ideal point movement to each recorded replacement."""
    ink, gray = "#12283d", "#42566e"
    blue, purple = TOL_BRIGHT["blue"], TOL_BRIGHT["purple"]
    child = generation.offspring_objectives[0]
    figure.suptitle("One child replaces two neighbors in MOEA/D", y=0.965, fontsize=20, color=ink)
    figure.text(
        0.5,
        0.877,
        r"Minimize both objectives with $f_1 + f_2 \geq 2$. "
        "The child generated for A competes only in slots A, B and C.",
        ha="center",
        color=gray,
        fontsize=14,
    )
    for x, title, detail in (
        (0.27, "1   Update the ideal point", "Take the lowest value seen for each objective."),
        (
            0.744,
            "2   Compare scores at the new ideal point",
            r"$s = \max\{w_1(f_1-z_1),\,w_2(f_2-z_2)\}$    Lower wins.",
        ),
    ):
        figure.text(x, 0.78, title, ha="center", color=ink, fontsize=16)
        figure.text(x, 0.727, detail, ha="center", color=gray, fontsize=12.5)

    plane = figure.add_axes((0.082, 0.235, 0.399, 0.442))
    plane.set_aspect("equal")
    plane.set(
        xlim=(-0.25, 5.25),
        ylim=(-0.5, 3.55),
        xticks=range(6),
        yticks=range(4),
        xlabel=r"First objective $f_1$",
        ylabel=r"Second objective $f_2$",
    )
    plane.spines[:].set_visible(False)
    plane.tick_params(length=0)
    plane.fill([0, 2, 0], [0, 0, 2], color="#f0f3f6")
    plane.plot([0, 2], [2, 0], "--", color="#8494a6", lw=1.5)
    plane.text(0.17, 0.49, "Infeasible", color=gray, fontsize=12)
    halo = [withStroke(linewidth=4, foreground="white")]
    for slot, point in zip("ABCD", initial, strict=True):
        color = gray if slot == "D" else blue
        plane.plot(*point, "o", ms=11, mfc="white" if slot == "D" else color, mec=color, mew=1.5)
        plane.annotate(
            slot,
            xy=tuple(point),
            xytext=(0, 15),
            textcoords="offset points",
            ha="center",
            va="center",
            color=color,
            fontsize=14,
            path_effects=halo,
        )
    plane.text(
        3.72,
        2.73,
        f"Weights $({generation.weights[3, 0]:g}, {generation.weights[3, 1]:g})$\n"
        "Outside A's neighborhood",
        linespacing=1.35,
        ha="center",
        va="top",
        color=gray,
        path_effects=halo,
    )
    plane.plot(*child, "D", color=purple, ms=10, zorder=4)
    plane.text(0.17, 2.08, "Child for A", color=purple, fontsize=14, path_effects=halo)
    plane.annotate(
        "",
        xy=tuple(ideal),
        xytext=tuple(old_ideal),
        arrowprops={"arrowstyle": "-|>", "color": ink, "lw": 2.2, "shrinkA": 6, "shrinkB": 6},
    )
    for point, label in ((old_ideal, "Old ideal"), (ideal, r"New ideal $z$")):
        plane.plot(*point, "s", mfc="white", mec=ink, mew=1.8, ms=9, zorder=4)
        plane.annotate(
            label,
            xy=tuple(point),
            xytext=(-3, -15),
            textcoords="offset points",
            ha="left",
            va="center",
            color=ink,
            fontsize=12.5,
        )

    scores = figure.add_axes((0.656, 0.237, 0.235, 0.36))
    scores.set(
        xlim=(0, 4), ylim=(-0.55, 2.55), xticks=range(5), yticks=[], xlabel="Tchebycheff score"
    )
    scores.spines[:].set_visible(False)
    scores.tick_params(length=0)
    scores.plot([], [], "o", color=blue, ms=9, label="Current design")
    scores.plot([], [], "D", color=purple, ms=8, label="Child for A")
    scores.legend(loc="lower center", bbox_to_anchor=(0.65, 1.02), ncol=2, fontsize=12.5)
    scores.text(-1.16, 2.85, r"Weights $(w_1, w_2)$", ha="center", va="center", color=gray)
    scores.plot([-2.14, -0.18], [2.65, 2.65], color="#aebdcb", lw=1, clip_on=False)
    scores.plot(old_score, 2, "o", ms=9, mfc="white", mec=blue, mew=1.6)
    scores.annotate(
        f"{old_score:.2f} at old ideal",
        xy=(old_score, 2),
        xytext=(2, 20),
        textcoords="offset points",
        ha="center",
        va="center",
        color=blue,
        path_effects=halo,
    )
    scores.annotate(
        "",
        xy=(current_scores[0], 2),
        xytext=(old_score, 2),
        arrowprops={
            "arrowstyle": "-|>",
            "color": blue,
            "lw": 1.6,
            "connectionstyle": "arc3,rad=-0.5",
            "shrinkA": 6,
            "shrinkB": 6,
        },
    )
    for index, slot in enumerate("ABC"):
        y = 2 - index
        weight = generation.weights[index]
        scores.text(
            -1.16, y + 0.13, f"Slot {slot}", ha="center", va="center", color=ink, fontsize=14
        )
        scores.text(
            -1.16,
            y - 0.15,
            rf"$({weight[0]:.2f}, {weight[1]:.2f})$",
            ha="center",
            va="center",
            color=gray,
        )
        current, candidate = current_scores[index], child_scores[index]
        scores.plot([current, candidate], [y, y], color="#aebdcb", lw=2.2)
        for value, marker, color in ((current, "o", blue), (candidate, "D", purple)):
            scores.plot(value, y, marker, ms=9, color=color)
            updated = index == 0 and marker == "o"
            scores.annotate(
                f"{value:.2f} at new ideal" if updated else f"{value:.2f}",
                xy=(value, y),
                xytext=(59, 20) if updated else (0, 15 if marker == "o" else -15),
                textcoords="offset points",
                ha="center",
                va="center",
                color=color,
                arrowprops={"arrowstyle": "-", "color": blue, "shrinkB": 6} if updated else None,
                path_effects=halo,
            )
        changed = index in generation.replacements[0]
        scores.text(
            4.16,
            y,
            "Replace" if changed else "Keep",
            va="center",
            color=purple if changed else blue,
            fontsize=13,
        )

    figure.text(
        0.5,
        0.095,
        f"Moving the ideal point changes A's score from {old_score:.2f} to "
        f"{current_scores[0]:.2f}. The child scores {child_scores[0]:.2f} and replaces A.",
        ha="center",
        color=ink,
        fontsize=14,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> MultiobjectiveOptimizationResult:
    """Run one generation and illustrate its first neighborhood update.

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
    MultiobjectiveOptimizationResult
        Population and archive after all four children.

    Raises
    ------
    ArithmeticError
        The first child, ideal point or replacements differ from the illustration.
    """
    initial = np.array([[3.0, 1.0], [2.0, 1.0], [5.0, 0.0], [4.0, 3.0]])
    problem = OptimizationProblem.from_bounds(
        lambda points: points,
        initial,
        [0, 0],
        [5, 4],
        linear_constraints=LinearConstraints(
            dimension=2,
            inequality_matrix=np.array([[-1.0, -1.0]]),
            inequality_rhs=np.array([-2.0]),
        ),
    )
    options = DecompositionEvolutionOptions(
        weights=np.array([[2.0, 2.0], [1.0, 3.0], [3.0, 1.0], [4.0, 0.0]]),
        neighborhood_size=3,
        neighborhood_probability=1.0,
        variation="differential",
        differential_weight=1.0,
        mutation_rate=0.0,
        max_iterations=1,
        rng=1,
    )
    result = decomposition_evolution(problem, options=options)
    generation = result.history[0]
    assert isinstance(generation, DecompositionEvolutionIteration)
    child = generation.offspring_objectives[0]
    old_ideal = initial.min(axis=0)
    ideal = np.minimum(old_ideal, child)
    weights = generation.weights
    nearest = np.argsort(np.linalg.norm(weights - weights[0], axis=1))[:3]
    if not (
        np.array_equal(np.sort(nearest), [0, 1, 2])
        and np.array_equal(generation.parents[0], [1, 2])
        and np.array_equal(child, initial[0] + initial[1] - initial[2])
        and np.array_equal(ideal, [0, 0])
        and generation.ideal_point is not None
        and np.array_equal(ideal, generation.ideal_point)
    ):
        raise ArithmeticError("The first child must move the ideal point to the origin.")

    old_score = float(np.max(weights[0] * (initial[0] - old_ideal)))
    current_scores = np.max(weights[:3] * (initial[:3] - ideal), axis=1)
    child_scores = np.max(weights[:3] * (child - ideal), axis=1)
    winners = np.flatnonzero(child_scores < current_scores)
    if not (
        np.array_equal(winners, [0, 2])
        and np.array_equal(winners, np.sort(generation.replacements[0]))
        and old_score < child_scores[0] < current_scores[0]
    ):
        raise ArithmeticError("The first child must replace the designs in A and C.")

    figure: Figure | None = None
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("decomposition_evolution", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(f"The first child {child} moves the ideal point from {old_ideal} to {ideal}.")
            for i, slot in enumerate("ABC"):
                print(
                    f"Slot {slot} weights {weights[i]}   Current score {current_scores[i]:.2f}"
                    f"   Child score {child_scores[i]:.2f}"
                )
            print("The child replaces the designs in A and C. D is outside the neighborhood.")
            print(
                f"After one generation the archive contains {len(result.pareto_designs)} designs."
            )
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                    figure = plt.figure(figsize=(10.5, 7), layout="none")
                    _draw(
                        figure,
                        initial,
                        generation,
                        old_ideal,
                        ideal,
                        old_score,
                        current_scores,
                        child_scores,
                    )
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "decomposition_evolution.png")
        if show_figures:
            plt.show(block=not keep_figures)
    except BaseException:
        if figure is not None:
            plt.close(figure)
        raise
    if figure is not None and not keep_figures:
        plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect one MOEA/D neighborhood update.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
