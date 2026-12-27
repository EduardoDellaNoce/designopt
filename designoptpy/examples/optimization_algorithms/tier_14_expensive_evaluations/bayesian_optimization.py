# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Which trial has the best chance of improvement? Which promises the largest gain?

Minimize (2x - 1.25)² on [0, 1]. Its minimum is zero at x = 0.625.
A Gaussian process predicts a mean and a standard deviation for the unknown
cost. An acquisition function scores each trial before the search measures it.

Subtract the predicted mean from the target cost to get a margin m.
For positive standard deviation s, the probability of improvement is
Phi(m/s), where Phi is the standard normal distribution function.
Expected improvement also accounts for the size of the gain. Integrating
the positive gain gives m Phi(m/s) + s phi(m/s), where phi is the density.
The target is the best observed cost minus the exploration offset.

Compare the first trials of both searches. The curves show the expected
improvement search. Its lower panel scores candidates before measurement.
The upper panel shows the updated model. Try a larger initial exploration
offset. Does the search first choose a more uncertain location?

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip recording. After import, run(keep_figures=True)
leaves the views open for inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.point import (
    BayesianOptimizationResult,
    BayesianOptions,
    GaussianProcess,
    OptimizationProblem,
    bayesian_optimization,
    expected_improvement,
    probability_of_improvement,
)
from designoptpy.point.methods.bayesian_optimization import BayesianIteration


def cost(points: FloatArray) -> FloatArray:
    """Return the cost at each row of the unit interval."""
    return np.asarray((2 * points[:, 0] - 1.25) ** 2, dtype=float)


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> tuple[BayesianOptimizationResult, BayesianOptimizationResult]:
    """Run the lesson and compare the result with the known solution.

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
    tuple[BayesianOptimizationResult,BayesianOptimizationResult]
        Expected improvement and probability of improvement searches.

    Raises
    ------
    ArithmeticError
        A recorded decision disagrees with the worked example.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("bayesian_optimization", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(cost, [[0.0], [0.5], [1.0]], [0], [1])
        options = BayesianOptions(
            initial_evaluations=3,
            trial_batch_size=12,
            max_iterations=8,
            initial_exploration=0.01,
            rng=7,
        )
        expected = bayesian_optimization(
            problem, options=options, acquisition_function=expected_improvement
        )
        probability = bayesian_optimization(
            problem, options=options, acquisition_function=probability_of_improvement
        )
        result = (expected, probability)
        explain_steps(expected, probability)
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
        return result


def explain_steps(
    expected: BayesianOptimizationResult, probability: BayesianOptimizationResult
) -> None:
    """Trace the decisions and check the recorded result."""
    for name, result in (("Expected gain", expected), ("Probability", probability)):
        first = result.history[0]
        assert isinstance(first, BayesianIteration)
        assert isinstance(first.previous_surrogate, GaussianProcess)
        assert first.previous_best_value is not None
        prediction = first.previous_surrogate.predict(
            first.candidate_points, uncertainty_kind="latent"
        )
        s = prediction.standard_deviation
        margin = first.previous_best_value - first.exploration - prediction.mean
        positive = s > 0
        z = margin[positive] / s[positive]
        chance = (margin > 0).astype(float)
        chance[positive] = ndtr(z)
        gain = margin * chance
        gain[positive] += s[positive] * np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi)
        scores = gain if result is expected else chance
        best = int(np.argmax(scores))
        print(name, "largest score", scores[best], "at", first.candidate_points[best])
        print("Predicted cost", prediction.mean[best], "Deviation", s[best])
        print(
            "Evaluated", first.evaluated_points[0], "Measured cost", first.evaluated_objectives[0]
        )
        if not np.allclose(scores, first.predicted_improvement) or not np.allclose(
            first.candidate_points[best], first.evaluated_points[0]
        ):
            raise ArithmeticError("The first trial must maximize the candidate score.")
        print(result.status.value, result.counts.objective, "objective evaluations")
        print(result.model_fits, "model fits and", result.acquisition_rows, "scored rows")
        print(
            "Best observed x", result.point[0], "Cost", result.objective_value, "Minimum 0 at 0.625"
        )


def plot_run(
    result: tuple[BayesianOptimizationResult, BayesianOptimizationResult],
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
        expected, probability = result
        record("summary", plots.plot_results(expected))
        record("dashboard", plots.plot_point_optimization_results(expected))
        record("matrix", plots.plot_design_matrix(expected, animate=animate))
        record("progress", plots.plot_objective_value_progress_nd(expected, animate=animate))
        record("surrogate", plots.plot_bayesian(expected))
        record("expected_history", plots.plot_bayesian_history(expected))
        record("probability_history", plots.plot_bayesian_history(probability))
        for i, summary in enumerate(plots.plot_point_design_variable_summaries(expected), 1):
            record(f"variable_{i}", summary)
        frames = plots.plot_bayesian_progress_1d(expected, objective_curve="omit", frame_stride=4)
        for i, frame in enumerate(frames):
            record(f"acquisition_{i}", frame)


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
