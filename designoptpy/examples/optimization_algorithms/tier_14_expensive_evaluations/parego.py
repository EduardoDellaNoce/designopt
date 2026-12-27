# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How can one model search for several tradeoffs?

Pareto efficient global optimization (ParEGO) draws new weights at each step.
The two costs of design x are 1 + x and 10 - x²/9. They move in opposite
directions on the integers from 0 to 9. Every design belongs to the front.

Scale each observed column to [0, 1] and multiply by its weight. Take the
larger value plus a small fraction of their sum. The sum rewards improvements
in the smaller term. A Gaussian process predicts this scalar score. The
largest expected decrease selects the next design to measure. New weights
change the meaning of the score. Compare runs by measured objective pairs.

Try another seed in solve(). How do the first weights change the first
measurement? Compare with the direct area gain in multiobjective_bayesian_optimization.py.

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

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting.figures import save_figure
from designoptpy.point import (
    MultiobjectiveBayesianOptions,
    MultiobjectiveBayesianResult,
    OptimizationProblem,
    expected_improvement,
    multiobjective_bayesian_optimization,
)
from designoptpy.point import plotting as plots


def costs(designs: FloatArray) -> FloatArray:
    """Return both costs for each integer design row."""
    x = designs[:, 0]
    return np.column_stack((1 + x, 10 - x**2 / 9))


def solve() -> MultiobjectiveBayesianResult:
    """Rebuild the first scalar scores and return all acquired observations."""
    problem = OptimizationProblem.from_bounds(
        costs, [[0], [3], [9]], [0], [9], integer_variables=[0]
    )
    options = MultiobjectiveBayesianOptions(
        acquisition="parego",
        initial_evaluations=3,
        trial_batch_size=64,
        max_iterations=5,
        hypervolume_reference_point=np.array([11.0, 11.0]),
        rng=4,
    )
    result = multiobjective_bayesian_optimization(problem, options=options)
    first = result.history[0]
    assert first.weights is not None
    values = first.population_objectives[:-1]
    scaled = (values - values.min(axis=0)) / np.ptp(values, axis=0)
    weighted = scaled * first.weights
    scores = weighted.max(axis=1) + options.augmentation * weighted.sum(axis=1)
    gain = expected_improvement(first.trial_points, first.surrogates[0], float(scores.min()))
    winner = first.trial_points[np.argmax(gain)]
    print("First weights", first.weights, "Scores before the new observation", scores)
    print("Largest expected decrease", gain.max(), "at", winner)
    print("Measured costs", first.offspring_objectives[0])
    if not np.allclose(gain, first.predicted_improvement) or not np.array_equal(
        winner, first.offspring[0]
    ):
        raise ArithmeticError("The first trial must maximize expected improvement.")
    print(result.status.value, result.counts.objective, "objective rows")
    print(result.model_fits, "model fits and", result.acquisition_rows, "scored candidates")
    print("Archived designs", np.sort(result.pareto_designs[:, 0]), "of the ten tradeoffs")
    return result


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> MultiobjectiveBayesianResult:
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
    MultiobjectiveBayesianResult
        Checked archive, models and predicted improvements.

    Raises
    ------
    ArithmeticError
        A recorded decision disagrees with the worked example.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("parego", results_folder=Path(results_folder))
    ) as archive:
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        existing = set(plt.get_fignums())
        try:
            draw = folder is not None or show_figures or keep_figures
            result = solve()
            if draw:
                with plt.ioff():
                    views = {
                        "front": plots.plot_point_multiobjective_optimization_results(result).figure
                    }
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
