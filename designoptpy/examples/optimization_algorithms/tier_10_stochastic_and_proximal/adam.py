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
Use --no-save to skip the run folder. After import, run(keep_figures=True)
leaves the views open for inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from designoptpy.core.io import RunArchive
from designoptpy.point import (
    StochasticGradientOptions,
    StochasticGradientResult,
    StochasticProblem,
    stochastic_gradient,
)


def solve() -> StochasticGradientResult:
    """Predict both updates of the first epoch and return the full fit."""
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
    return result


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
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
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        result = solve()
        if folder is not None or show_figures or keep_figures:
            _show_run(result, folder, show_figures, keep_figures)
        return result


def _show_run(
    result: StochasticGradientResult, folder: Path | None, show: bool, keep: bool
) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.point import plotting as plots

    method = "Adam"
    existing = set(plt.get_fignums())
    try:
        with plt.ioff():
            views = {
                "summary": plots.plot_results(result),
                "dashboard": plots.plot_point_optimization_results(result),
                "progress": plots.plot_objective_value_progress_nd(result, algorithm=method),
            }
            for number, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
                views[f"variable_{number}"] = view
            if folder is not None:
                for label, plot in views.items():
                    save_figure(plot.figure, folder / f"{label}.png")
        if show:
            plt.show(block=not keep)
    except BaseException:
        keep = False
        raise
    finally:
        if not keep:
            for number in set(plt.get_fignums()) - existing:
                plt.close(number)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="open no windows")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    args = parser.parse_args()
    run(results_folder=None if args.no_save else "RESULTS", show_figures=not args.no_show)
