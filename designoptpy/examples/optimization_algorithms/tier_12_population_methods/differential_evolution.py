# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""When can a difference between two designs displace a third?

The Himmelblau function has four wells on [-4, 4]². Its two squared terms
vanish together at each minimum. Hence zero is a global lower bound.

Three members supply a donor for a separate target. Add a scaled difference
of two members to the remaining member, then clip to the bounds. Binomial
recombination copies some donor coordinates into the target. At least one
coordinate must come from the donor. The trial replaces the target only
when its cost is lower. Follow target 5 through the first generation.

The stage view replays generation one. The other views follow the full run.

Try solve(seed=7). Which trials win in the first generation?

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
    DifferentialEvolutionOptions,
    OptimizationProblem,
    PopulationOptimizationResult,
    differential_evolution,
)
from designoptpy.point.methods.differential_evolution import DifferentialEvolutionIteration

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
    options = DifferentialEvolutionOptions(population_size=8, max_iterations=generations, rng=seed)
    return differential_evolution(problem, options=options)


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
        else RunArchive("differential_evolution", results_folder=Path(results_folder))
    ) as archive:
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        result = solve()
        first = result.history[0]
        assert isinstance(first, DifferentialEvolutionIteration)
        population = result.initial_population
        i = 4  # Target 5 in the first generation of the stage view.
        a, b, c = population[first.donor_indices[i]]
        donor = np.clip(a + 0.8 * (b - c), -4, 4)
        mask = first.recombination_factors[i] < 0.5
        mask[first.forced_coordinates[i]] = True
        trial = np.where(mask, donor, population[i])
        old, new = himmelblau(np.vstack((population[i], trial)))
        print(f"Donor before clipping {a} + 0.8 * ({b} - {c}). Clipped donor {donor}.")
        print(f"Donor coordinates {mask}. Target {population[i]}, trial {trial}.")
        print(f"Target cost {old:g}, trial cost {new:.4g}. Accepted {first.accepted[i]}.")
        if not (np.allclose(trial, first.trial_vectors[i]) and first.accepted[i] == (new < old)):
            raise ArithmeticError(
                "The recorded trial and replacement must agree with the cost test."
            )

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
                            result, algorithm="Differential evolution"
                        ),
                        "population": plots.plot_population(result),
                        "movement": plots.plot_population_progress(result, stage="none"),
                        "stages": plots.plot_population_progress(
                            first_generation, stage="differential_evolution"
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
