# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How does Adam undo the effect of starting both averages at zero?

Adaptive moment estimation (Adam) averages gradients and squared gradients.
Each average initially lacks weight. Dividing by one minus its decay
factor raised to the update count restores the weight. The first corrected
averages are -6 and 36. Dividing -6 by the square root of 36 gives -1
before the small denominator offset. The cosine schedule lowers the rate
over the run to damp late oscillations.

Each of four samples has loss w(x - 2)^2 / 2. Positive weights give the
same minimum x = 2 and different slopes. Each epoch shuffles the samples
into two pairs. The gradient of each pair is its mean weight times (x - 2).
Seed 15 gives mean weights 3 and 2 in the first epoch.

Try a constant schedule. How large is the final full gradient?

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip the run folder. After import, run(keep_figures=True)
leaves the views open for inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.point import (
    StochasticGradientOptions,
    StochasticGradientResult,
    StochasticProblem,
    stochastic_gradient,
)


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> StochasticGradientResult:
    """Run the lesson and optionally draw the recorded steps.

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
    StochasticGradientResult
        Full run with the recorded decisions.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("adam", results_folder=Path(results_folder))
    ) as archive:
        weights = np.array([4.0, 1.0, 2.0, 3.0])
        problem = StochasticProblem(
            objective=lambda x, i: 0.5 * weights[i] * (x[:, 0] - 2) ** 2,
            gradient=lambda x, i: weights[i, None] * (x - 2),
            n_samples=weights.size,
            initial_design=np.zeros(1),
        )
        seed = 15
        options = StochasticGradientOptions(
            update="adam",
            learning_rate=1.25,
            beta1=0.5,
            beta2=0.9,
            schedule="cosine",
            batch_size=2,
            max_iterations=100,
            record_full_objective=True,
            rng=seed,
        )
        result = stochastic_gradient(problem, options=options)
        explain_steps(seed, weights, options, problem, result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(
    seed: int,
    weights: FloatArray,
    options: StochasticGradientOptions,
    problem: StochasticProblem,
    result: StochasticGradientResult,
) -> None:
    """Trace the decisions and check the recorded result."""
    # Replay the first epoch from its seed. Both pairs use the initial rate.
    order = np.random.default_rng(seed).permutation(weights.size)
    pairs = weights[order].reshape(-1, options.batch_size)
    x = float(problem.initial_design[0])
    first_moment = 0.0
    second_moment = 0.0
    for k, pair in enumerate(pairs, 1):
        gradient = pair.mean() * (x - 2)
        first_moment = options.beta1 * first_moment + (1 - options.beta1) * gradient
        second_moment = options.beta2 * second_moment + (1 - options.beta2) * gradient**2
        corrected_mean = first_moment / (1 - options.beta1**k)
        corrected_square = second_moment / (1 - options.beta2**k)
        print(f"Corrected moments {corrected_mean:g} and {corrected_square:g}")
        x -= options.learning_rate * corrected_mean / (np.sqrt(corrected_square) + options.epsilon)
        print("Pair weights", pair, f"Gradient {gradient:g}. Predicted x {x:.8g}")
    print("Recorded first endpoint", result.history[0].point)
    print(result.status.value, result.point, "Full gradient norm", result.projected_gradient_norm)
    print("Distance to 2", abs(result.point[0] - 2))
    print("Epochs", result.n_iterations, "Objective rows", result.counts.objective)


def plot_run(
    result: StochasticGradientResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""

    from designoptpy.point import plotting as plots

    method = "Adam"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        for number, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{number}", view)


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
