# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Why can a design with the second lowest cost become the first parent?

The Himmelblau function has four wells on [-4, 4]². Its two squared terms
vanish together at each minimum. Hence zero is a global lower bound.

Roulette-wheel selection gives each parent a slice of the unit interval.
The slice width is proportional to fitness. Here fitness falls linearly
from one at the best cost to zero at the worst. A uniform draw picks the
slice that contains it. The second parent cannot be the first.
Crossover combines parents. Mutation replaces coordinates at random.
Survivor selection can keep an older design when the new one costs more.
Even a population that converges can stop above the known minimum.

Start with generation one in the stage view. Use its slider to compare
parent selection, crossover, mutation and survival across generations.
The progress view also includes the initial population at frame one.

Try run(seed=7). Compare the first parent pair and the final cost.

Run this file directly. Use --no-show to save the figures without windows.
Use --no-gif to keep sliders without exporting animations. Use --static
for still figures only. Use --no-save to skip the run folder.
After import, run(keep_figures=True) leaves the windows open.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting.figures import save_figure
from designoptpy.point import (
    GeneticAlgorithmOptions,
    OptimizationProblem,
    PopulationOptimizationResult,
    genetic_algorithm,
)
from designoptpy.point import plotting as plots
from designoptpy.point.methods.genetic_algorithm import GeneticIteration

MINIMA = np.array(
    [
        [3.0, 2.0],
        [-2.805118086952745, 3.131312518250573],
        [-3.779310253377747, -3.2831859912861696],
        [3.5844283403304917, -1.8481265269644034],
    ]
)


def himmelblau(points: FloatArray) -> FloatArray:
    """Return one cost per design row with two coordinates."""
    x, y = points.T
    return np.asarray((x**2 + y - 11) ** 2 + (x + y**2 - 7) ** 2, dtype=float)


def run(
    *,
    seed: int = 4,
    generations: int = 45,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> PopulationOptimizationResult:
    """Run the genetic algorithm and compare its best observation with a known minimum.

    Parameters
    ----------
    seed : int
        Nonnegative random seed for selection, crossover and mutation.
    generations : int
        Positive generation limit. Convergence can stop the run earlier.
    results_folder : str or Path or None
        Parent of the run folder. None disables recording.
    show_figures : bool
        Open the figures. Close the windows to resume unless keep_figures is true.
    keep_figures : bool
        Leave the figures open for interactive work.
    animate : bool
        False selects still figures only.
    save_gifs : bool
        Save animated runs as GIF files alongside the images.

    Returns
    -------
    PopulationOptimizationResult
        Complete run with the recorded search history.

    Raises
    ------
    ArithmeticError
        A recorded decision or the returned cost disagrees with the calculation.
    """
    problem = OptimizationProblem.from_bounds(
        himmelblau,
        [[-3, 0], [-2, 3], [-3, -2], [-1, -1], [1, 1], [2, 3], [3, -1], [0, -3]],
        [-4, -4],
        [4, 4],
        name="Himmelblau",
    )
    options = GeneticAlgorithmOptions(population_size=8, max_iterations=generations, rng=seed)

    with (
        nullcontext()
        if results_folder is None
        else RunArchive("genetic_algorithm", results_folder=Path(results_folder))
    ) as archive:
        result = genetic_algorithm(problem, options=options)
        explain_first_selection(result, seed)
        check_solution(result)

        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                folder,
                animate=animate,
                save_gifs=save_gifs,
                show_figures=show_figures,
                keep_figures=keep_figures,
            )
        return result


def explain_first_selection(result: PopulationOptimizationResult, seed: int) -> None:
    """Reconstruct the first roulette-wheel draw from the initial costs and seed."""
    first = result.history[0]
    assert isinstance(first, GeneticIteration)
    costs = himmelblau(result.initial_population)
    fitness = (costs.max() - costs) / np.ptp(costs)
    probability = fitness / fitness.sum()
    edges = np.concatenate(([0.0], np.cumsum(probability)))
    # We supplied all members. The first random draw selects the first parent.
    draw = np.random.default_rng(seed).random()
    parent = int(np.searchsorted(edges, draw, side="right") - 1)
    print(f"Draw {draw:.4f} falls between {edges[parent]:.4f} and {edges[parent + 1]:.4f}.")
    print(f"Member {parent + 1} costs {costs[parent]:g} and has weight {probability[parent]:.1%}.")
    print("Recorded pair (one-based)", first.parent_indices[0] + 1)
    if not (np.allclose(first.fitness, fitness) and first.parent_indices[0, 0] == parent):
        raise ArithmeticError("The chosen parent must own the sampled interval.")


def check_solution(result: PopulationOptimizationResult) -> None:
    """Check feasibility and cost, then measure the distance to the nearest minimum."""
    cost = himmelblau(result.point[None, :])[0]
    if not (result.feasible and np.isclose(cost, result.objective_value, rtol=1e-12, atol=1e-14)):
        raise ArithmeticError("The returned design must be feasible and reproduce its cost.")
    distances = np.linalg.norm(MINIMA - result.point, axis=1)
    nearest = MINIMA[np.argmin(distances)]
    print(f"Best observed design {result.point}, cost {cost:.6g}.")
    print(f"Nearest known minimum {nearest}, distance {np.min(distances):.4g}.")
    print("Known minimum 0. The search gives no global certificate.")
    print(
        f"{result.status.value}, {result.n_iterations} iterations, "
        f"{result.counts.objective} objective evaluations."
    )


def plot_run(
    result: PopulationOptimizationResult,
    folder: Path | None,
    *,
    animate: bool,
    save_gifs: bool,
    show_figures: bool,
    keep_figures: bool,
) -> None:
    """Show the recorded generations and save the requested figures."""

    def record(name: str, plot: plots.PlotResult | plots.AnimationController) -> None:
        """Save the displayed frame and, when requested, the complete replay."""
        if folder is not None:
            save_figure(plot.figure, folder / f"{name}.png")
            if save_gifs and isinstance(plot, plots.AnimationController):
                plot.save(folder / f"{name}.gif", dpi=100)

    existing = set(plt.get_fignums())
    try:
        with plt.ioff():
            record("summary", plots.plot_results(result))
            record("dashboard", plots.plot_point_optimization_results(result))
            record(
                "contour",
                plots.plot_point_optimization_contour_2d(himmelblau, result.problem.bounds),
            )
            for index, plot in enumerate(plots.plot_point_design_variable_summaries(result), 1):
                record(f"variable_{index}", plot)

            record("population", plots.plot_population(result))
            record(
                "progress",
                plots.plot_objective_value_progress_nd(
                    result, algorithm="Genetic algorithm", animate=animate
                ),
            )
            record(
                "movement", plots.plot_population_progress(result, stage="none", animate=animate)
            )

            # Start on the generation whose parent draw we checked.
            stages = plots.plot_population_progress(
                result if animate else replace(result, history=result.history[:1]),
                stage="genetic_algorithm",
                animate=animate,
                animation_options=plots.AnimationOptions(
                    slider=plots.SliderOptions(initial_frame=0)
                ),
            )
            record("stages", stages)
        if show_figures:
            plt.show(block=not keep_figures)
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
    parser.add_argument("--static", action="store_true", help="disable animation and sliders")
    parser.add_argument("--no-gif", action="store_true", help="skip GIF export")
    args = parser.parse_args()
    run(
        results_folder=None if args.no_save else "RESULTS",
        show_figures=not args.no_show,
        animate=not args.static,
        save_gifs=not args.no_gif,
    )
