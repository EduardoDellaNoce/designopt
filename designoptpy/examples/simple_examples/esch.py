# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how one Cauchy mutation lets a child beat both parents.

Run ``python examples/simple_examples/esch.py`` from ``designoptpy``.
The evolutionary strategy with Cauchy distribution (ESCH) minimizes
``f(x, y, z) = x² + y² + z²`` over integers from -5 to 5.
One generation makes one child from two parents. The two designs with
the lowest costs survive. This short run illustrates selection and
gives no optimality certificate.

Single-point recombination cuts after y. The child copies x and y from
parent A (1, -4, 2) and z from parent B (2, 2, 3). The formula gives
the child (1, -4, 3) a cost of 26. Without mutation both parents would
survive. The solver evaluates the child only after mutation.

Mutation replaces y with a fresh draw centered at the interval midpoint.
The Cauchy scale is one tenth of the interval width, so it equals 1 here.
On [-5, 5] the density is proportional to ``1 / (1 + y²)``. Draws near
zero are most likely, but the tails still give distant values a chance.
The solver rounds each draw to the nearest integer. The area from 0.5
to 1.5 gives the probability of replacing y with 1.

The saved random state lets us recover the draw before rounding.
It is about 0.62, so the new y is 1. This changes the contribution of
y from 16 to 1. The child wins with cost 11. Parent B survives at 17
and parent A leaves at 21. See :mod:`designoptpy.point.methods.esch`.

The script saves console output and a figure in ``RESULTS/esch/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the child and the selection from ``designoptpy``::

    from examples.simple_examples.esch import run
    result = run(results_folder=None, keep_figures=True)
    step = result.history[0]
    print(step.parent_indices, step.crossover_points, step.offspring)
    print(step.mutation_indices, step.mutation_values, step.mutated)
    print(step.survivor_indices, step.population_objectives)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from math import atan, tan
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.point import (
    EschIteration,
    EschOptions,
    OptimizationProblem,
    OptimizationStatus,
    PopulationOptimizationResult,
    esch,
)
from designoptpy.point.benchmarks import sphere


def _draw(
    figure: Figure,
    result: PopulationOptimizationResult,
    step: EschIteration,
    before: float,
    draw: float,
    probability: float,
) -> None:
    """Compare the inherited coordinates with the replacement and its probability."""
    ink, gray = "#12283d", "#42566e"
    blue, gold, green = "#205d94", "#895700", "#146340"
    figure.suptitle(
        "How can one ESCH mutation move a child from last to first?",
        fontsize=23,
        color=ink,
        y=0.965,
    )
    figure.text(
        0.5,
        0.865,
        r"Minimize $x^2 + y^2 + z^2$ over integers from $-5$ to $5$. "
        "The two lowest costs survive.",
        ha="center",
        fontsize=16,
        color=gray,
    )
    table = figure.add_axes((0.025, 0.285, 0.478, 0.45))
    table.set_title("Crossover, mutation and selection", color=ink, fontsize=18, pad=18)
    table.set(xlim=(0, 1), ylim=(0, 1))
    table.set_axis_off()
    columns = (0.30, 0.40, 0.54)
    for column, heading in zip(
        (*columns, 0.675, 0.875), ("$x$", "$y$", "$z$", "Cost", "Selection"), strict=True
    ):
        table.text(column, 0.93, heading, ha="center", va="center", color=gray, fontsize=16)
    table.text(0.01, 0.93, "Design", va="center", color=gray, fontsize=16)
    table.hlines((0.84, 0.46), 0, 1, color="#b6c6d3", lw=1.2)
    table.text(0.47, 0.985, "Cut", ha="center", va="center", color=gray, fontsize=15)
    table.vlines(0.47, 0.22, 0.92, color=gray, lw=1.6, ls="--")
    costs = result.initial_population_objectives
    child_cost = step.offspring_objectives[0]
    fills = {blue: "#e1edf8", gold: "#fff0ce", green: "#c5ecd8"}
    for row, name, point, cost, colors, index in (
        (0.74, "Parent A", result.initial_population[0], costs[0], (blue, blue, ink), 0),
        (0.56, "Parent B", result.initial_population[1], costs[1], (ink, ink, gold), 1),
        (0.32, "Child before\nmutation", step.offspring[0], before, (blue, blue, gold), None),
        (0.10, "Child after\nmutation", step.mutated[0], child_cost, (blue, green, gold), 2),
    ):
        table.text(0.01, row, name, va="center", color=ink, fontsize=16)
        for column, value, color in zip(columns, point, colors, strict=True):
            if color in fills:
                table.add_patch(
                    Rectangle((column - 0.044, row - 0.073), 0.088, 0.146, color=fills[color], lw=0)
                )
            table.text(
                column, row, f"${value:g}$", ha="center", va="center", color=color, fontsize=18
            )
        if index is None:
            verdict, color = "Not evaluated", gray
        elif index in step.survivor_indices:
            verdict, color = "Survives", ink
        else:
            verdict, color = "Removed", ink
        table.text(0.675, row, f"${cost:g}$", ha="center", va="center", color=color, fontsize=18)
        table.text(
            0.875,
            row,
            verdict,
            ha="center",
            va="center",
            color=color,
            fontsize=15,
            bbox={"facecolor": "#e9eef4", "edgecolor": "none", "pad": 4}
            if verdict == "Survives"
            else None,
        )

    curve = figure.add_axes((0.60, 0.30, 0.365, 0.435))
    curve.set_title("Replace $y$ with a Cauchy draw on $[-5, 5]$", color=ink, fontsize=18, pad=18)
    curve.set(
        xlim=(-5, 5),
        ylim=(0, 0.42),
        xticks=range(-5, 6),
        yticks=[0, 0.1, 0.2, 0.3, 0.4],
        xlabel="Draw before rounding",
    )
    curve.set_ylabel("Probability density", labelpad=13, color=ink)
    curve.spines[:].set_visible(False)
    curve.tick_params(length=0, colors=gray, pad=12)
    curve.xaxis.label.set_color(ink)
    curve.grid(False)
    curve.axhline(0, color=gray, lw=1.5)
    grid = np.linspace(-5, 5, 1001)
    density = 1 / (2 * atan(5) * (1 + grid**2))
    curve.fill_between(grid, density, where=(grid >= 0.5) & (grid <= 1.5), color="#a6dfc3")
    curve.plot(grid, density, lw=2.7, color=blue)
    curve.text(-3.1, 0.29, "Center 0\nScale 1", ha="center", color=blue, linespacing=1.3)
    height = 1 / (2 * atan(5) * (1 + draw**2))
    curve.plot(draw, height, "o", ms=11, color=green, mec="white", mew=1.4, zorder=4)
    curve.annotate(
        f"Draw {draw:.2f}\nrounds to 1",
        xy=(draw, height),
        xytext=(3.1, 0.315),
        ha="center",
        color=green,
        linespacing=1.3,
        arrowprops={"arrowstyle": "->", "color": green, "lw": 1.6, "shrinkB": 6},
    )
    for center, note in (
        (
            0.264,
            "The child inherits $x$ and $y$ from A and $z$ from B.\n"
            "Without mutation, both parents would survive.",
        ),
        (
            0.78,
            "Draws between 0.5 and 1.5 round to 1.\n"
            f"The shaded area gives their probability of {probability:.1%}.",
        ),
    ):
        figure.text(center, 0.122, note, ha="center", color=ink, fontsize=15, linespacing=1.4)
    figure.text(
        0.5,
        0.035,
        f"The child wins with cost {child_cost:g} and replaces parent A ({costs[0]:g}). "
        f"Parent B survives at {costs[1]:g}.",
        ha="center",
        fontsize=19,
        color=green,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> PopulationOptimizationResult:
    """Check one child's inheritance, Cauchy replacement and final rank.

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
    PopulationOptimizationResult
        Two parents, one generation and the selected population.

    Raises
    ------
    ArithmeticError
        The recorded generation differs from the illustrated calculation.
    """
    problem = OptimizationProblem.from_bounds(
        sphere, [[1, -4, 2], [2, 2, 3]], [-5] * 3, [5] * 3, integer_variables=[0, 1, 2]
    )
    options = EschOptions(
        population_size=2, offspring_count=1, mutation_count=1, max_iterations=1, rng=14
    )
    result = esch(problem, options=options)
    if not (
        result.status is OptimizationStatus.MAX_ITERATIONS
        and not result.success
        and result.counts.objective == 3
        and len(result.history) == 1
    ):
        raise ArithmeticError("The run must evaluate two parents and one child.")
    step = result.history[0]
    assert isinstance(step, EschIteration) and result.initial_rng_state is not None
    # Both parents were supplied. Replay the parent, cut and mutation choices
    # to recover the uniform probability that generated the replacement.
    rng = np.random.default_rng()
    rng.bit_generator.state = dict(result.initial_rng_state)
    parents = rng.integers(2, size=(1, 2))
    cut = rng.integers(1, 4)
    row, column = int(rng.integers(1)), int(rng.integers(3))
    draw = tan((2 * rng.random() - 1) * atan(5))
    probability = (atan(1.5) - atan(0.5)) / (2 * atan(5))
    if not (
        np.array_equal(parents, [[0, 1]])
        and np.array_equal(step.parent_indices, parents)
        and np.array_equal(step.crossover_points, [cut])
        and cut == 2
        and np.array_equal(step.offspring, [[1, -4, 3]])
        and np.array_equal(step.mutation_indices, [[row, column]])
        and (row, column) == (0, 1)
        and 0.5 < draw < 1.5
        and np.array_equal(step.mutation_values, [round(draw)])
        and np.array_equal(step.mutated, [[1, 1, 3]])
    ):
        raise ArithmeticError("The cut must follow y, and the Cauchy draw must round to 1.")
    before = float(step.offspring[0] @ step.offspring[0])
    designs = np.vstack((result.initial_population, step.mutated))
    costs = np.sum(designs**2, axis=1)
    survivors = np.argsort(costs)[:2]
    if not (
        before == 26
        and np.array_equal(costs, [21, 17, 11])
        and np.array_equal(result.initial_population_objectives, costs[:2])
        and np.array_equal(step.offspring_objectives, costs[2:])
        and np.array_equal(step.survivor_indices, survivors)
        and np.array_equal(result.final_population, designs[survivors])
        and np.array_equal(result.point, step.mutated[0])
    ):
        raise ArithmeticError("The child and parent B must survive in that order.")

    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("esch", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(f"Parent A costs {costs[0]:g}. Parent B costs {costs[1]:g}.")
            print(f"The cut after y gives (1, -4, 3). Its cost would be {before:g}.")
            print("Without mutation, both parents would survive.")
            print(f"The Cauchy draw {draw:.3f} rounds to 1. The chance of 1 is {probability:.1%}.")
            print(f"Replacing -4 with 1 gives (1, 1, 3) with cost {costs[2]:g}.")
            print("The child and parent B survive. The run stops after one generation.")
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=15)):
                    figure = plt.figure(figsize=(14, 8), layout="none")
                    _draw(figure, result, step, before, draw, probability)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "esch.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Follow a child through one ESCH generation.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)
