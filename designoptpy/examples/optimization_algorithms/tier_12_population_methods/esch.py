# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how one Cauchy mutation lets a child beat both parents.

The evolutionary strategy with Cauchy distribution (ESCH) minimizes
``f(x, y, z) = x² + y² + z²`` over integers from -5 to 5.
Each generation makes one child from two parents. The two designs with
the lowest costs survive. The figure follows the first generation.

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

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip the run folder.

Check the next survivor indices. Does the child stay in the population?

Inspect the child and the selection from ``designoptpy``::

    from examples.optimization_algorithms.tier_12_population_methods import (
        esch as lesson,
    )
    result = lesson.run(results_folder=None, keep_figures=True)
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
from designoptpy.point import (
    EschIteration,
    EschOptions,
    OptimizationProblem,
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
    animate: bool = True,
    save_gifs: bool = True,
) -> PopulationOptimizationResult:
    """Check the first child's inheritance, Cauchy replacement and survivor rank.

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
    PopulationOptimizationResult
        Complete run with the recorded search history.

    Raises
    ------
    ArithmeticError
        A recorded decision or the returned cost disagrees with the calculation.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("esch", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(
            sphere, [[1, -4, 2], [2, 2, 3]], [-5] * 3, [5] * 3, integer_variables=[0, 1, 2]
        )
        options = EschOptions(
            population_size=2, offspring_count=1, mutation_count=1, max_iterations=40, rng=14
        )
        result = esch(problem, options=options)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                folder,
                show_figures=show_figures,
                keep_figures=keep_figures,
                save_gifs=save_gifs,
                animate=animate,
            )
        else:
            explain_steps(result, make_figure=False)
        return result


def explain_steps(result: PopulationOptimizationResult, *, make_figure: bool) -> Figure | None:
    """Trace the decisions and check the recorded result."""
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
        and np.array_equal(step.population, designs[survivors])
        and np.array_equal(step.point, step.mutated[0])
    ):
        raise ArithmeticError("The child and parent B must survive in that order.")
    print(f"Parent A costs {costs[0]:g}. Parent B costs {costs[1]:g}.")
    print(f"The cut after y gives (1, -4, 3). Its cost would be {before:g}.")
    print("Without mutation, both parents would survive.")
    print(f"The Cauchy draw {draw:.3f} rounds to 1. The chance of 1 is {probability:.1%}.")
    print(f"Replacing -4 with 1 gives (1, 1, 3) with cost {costs[2]:g}.")
    print("The child and parent B survive.")
    target = np.zeros(3)
    cost = sphere(result.point[None, :])[0]
    if not (result.feasible and np.isclose(cost, result.objective_value, rtol=1e-12, atol=1e-14)):
        raise ArithmeticError("The returned design must be feasible and reproduce its cost.")
    print(f"Best observed design {result.point}, cost {cost:.6g}.")
    print(f"Known minimizer {target}, distance {np.linalg.norm(target - result.point):.4g}.")
    print("Known minimum 0. The search gives no global certificate.")
    print(
        f"{result.status.value}, {result.n_iterations} iterations, "
        f"{result.counts.objective} objective evaluations."
    )
    if make_figure:
        with plt.rc_context(figure_style(font_size=15)):
            figure = plt.figure(figsize=(14, 8), layout="none")
            _draw(figure, result, step, before, draw, probability)
            return figure
    return None


def plot_run(
    result: PopulationOptimizationResult,
    folder: Path | None,
    *,
    show_figures: bool,
    keep_figures: bool,
    save_gifs: bool,
    animate: bool,
) -> None:
    """Draw the recorded run and its decision figures."""
    from designoptpy.point import plotting as plots

    with plots.plot_session(
        folder, show=show_figures, keep=keep_figures, save_gifs=save_gifs
    ) as record:
        decision = explain_steps(result, make_figure=True)
        assert decision is not None
        record("esch", decision)
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(
                result, algorithm="ESCH", show_contour=False, animate=animate
            ),
        )
        record("population", plots.plot_population(result))
        record(
            "movement",
            plots.plot_population_progress(
                result, stage="none", show_contour=False, animate=animate
            ),
        )
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)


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
