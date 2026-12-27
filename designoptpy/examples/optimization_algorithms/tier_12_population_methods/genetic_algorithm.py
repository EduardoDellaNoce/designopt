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

The stage view replays generation one. The other views follow the full run.

Try solve(seed=7). Compare the first parent pair and the final cost.

Run this file directly. Use --no-show to save the figures without windows.
Use --no-save to skip the run folder. After import, run(keep_figures=True)
leaves the views open for inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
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


def solve(*, seed: int = 4, generations: int = 45) -> PopulationOptimizationResult:
    """Return the Himmelblau run with a nonnegative seed and a positive generation limit."""
    problem = OptimizationProblem.from_bounds(
        himmelblau,
        [[-3, 0], [-2, 3], [-3, -2], [-1, -1], [1, 1], [2, 3], [3, -1], [0, -3]],
        [-4, -4],
        [4, 4],
        name="Himmelblau",
    )
    options = GeneticAlgorithmOptions(population_size=8, max_iterations=generations, rng=seed)
    return genetic_algorithm(problem, options=options)


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> PopulationOptimizationResult:
    """Check the first decision and compare the best observation with a known minimum.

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
        else RunArchive("genetic_algorithm", results_folder=Path(results_folder))
    ) as archive:
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        result = solve()
        first = result.history[0]
        assert isinstance(first, GeneticIteration)
        costs = himmelblau(result.initial_population)
        fitness = (costs.max() - costs) / np.ptp(costs)
        probability = fitness / fitness.sum()
        edges = np.concatenate(([0.0], np.cumsum(probability)))
        # We supplied all members. The first random draw selects the first parent.
        draw = np.random.default_rng(4).random()
        parent = int(np.searchsorted(edges, draw, side="right") - 1)
        print(f"Draw {draw:.4f} falls between {edges[parent]:.4f} and {edges[parent + 1]:.4f}.")
        print(
            f"Member {parent + 1} costs {costs[parent]:g} and has weight {probability[parent]:.1%}."
        )
        print("Recorded pair (one-based)", first.parent_indices[0] + 1)
        if not (np.allclose(first.fitness, fitness) and first.parent_indices[0, 0] == parent):
            raise ArithmeticError("The chosen parent must own the sampled interval.")

        cost = himmelblau(result.point[None, :])[0]
        if not (
            result.feasible and np.isclose(cost, result.objective_value, rtol=1e-12, atol=1e-14)
        ):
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
        if folder is not None or show_figures or keep_figures:
            from designoptpy.point import plotting as plots

            existing = set(plt.get_fignums())
            try:
                with plt.ioff():
                    first_generation = solve(generations=1)
                    views = {
                        "summary": plots.plot_results(result),
                        "contour": plots.plot_point_optimization_contour_2d(
                            result.problem.objective, result.problem.bounds
                        ),
                        "dashboard": plots.plot_point_optimization_results(result),
                        "progress": plots.plot_objective_value_progress_nd(
                            result, algorithm="Genetic algorithm"
                        ),
                        "population": plots.plot_population(result),
                        "movement": plots.plot_population_progress(result, stage="none"),
                        "stages": plots.plot_population_progress(
                            first_generation, stage="genetic_algorithm"
                        ),
                    }
                    for index, view in enumerate(
                        plots.plot_point_design_variable_summaries(result), 1
                    ):
                        views[f"variable_{index}"] = view
                    if folder is not None:
                        for label, plot in views.items():
                            save_figure(plot.figure, folder / f"{label}.png")
                if show_figures:
                    plt.show(block=not keep_figures)
            except BaseException:
                keep_figures = False
                raise
            finally:
                if not keep_figures:
                    for number in set(plt.get_fignums()) - existing:
                        plt.close(number)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="open no windows")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    args = parser.parse_args()
    run(results_folder=None if args.no_save else "RESULTS", show_figures=not args.no_show)
