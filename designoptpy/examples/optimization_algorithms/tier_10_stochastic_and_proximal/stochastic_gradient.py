# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare the loss during stochastic updates with the loss at the epoch endpoint.

Fit one number x to six targets. Each target y contributes (x - y)² / 2.
The full loss averages these six terms. Its derivative is x minus the mean
target, so the minimum occurs at x = 4.

Stochastic gradient descent (SGD) uses a subset of targets at each step.
Each epoch shuffles the targets into three pairs. The gradient for a pair
is x minus the pair mean. A learning rate of one moves x to that mean.
The solver measures each pair's loss before its update. Their average
combines losses at different values of x. With ``record_full_objective=True``,
the solver also evaluates all six targets at the same x after each epoch.
This extra pass costs six objective rows per epoch.

In the fifth epoch the mean batch loss rises. The last pair happens to
have mean 4, so the full loss reaches its minimum. The final full gradient
confirms stationarity. Another shuffle can move x away again.
See :mod:`designoptpy.point.methods.stochastic_gradient` for the update rules.

In decision.png, compare the curves with solve().history[-2:]. Which loss would you use to compare
the two final designs? Call solve(seed=17). Does the full gradient still vanish?

Run this file directly. Use --no-show to save the figures without windows.
Use --no-save to skip the run folder. After import, run(keep_figures=True)
leaves the views open for inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.io import RunArchive
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    StochasticGradientOptions,
    StochasticGradientResult,
    StochasticProblem,
    stochastic_gradient,
)


def solve(*, seed: int = 15) -> StochasticGradientResult:
    """Follow the first shuffled pairs and return all epoch endpoints.

    Parameters
    ----------
    seed : int
        Nonnegative seed for the order of the targets.

    Returns
    -------
    StochasticGradientResult
        Batch loss, full loss and final stationarity check.
    """
    targets = np.array([1.0, 2.0, 3.0, 5.0, 6.0, 7.0])
    problem = StochasticProblem(
        objective=lambda x, i: 0.5 * (x[:, 0] - targets[i]) ** 2,
        gradient=lambda x, i: x - targets[i, None],
        n_samples=targets.size,
        initial_design=np.zeros(1),
    )
    options = StochasticGradientOptions(
        update="sgd",
        batch_size=2,
        learning_rate=1.0,
        max_iterations=5,
        record_full_objective=True,
        rng=seed,
    )
    result = stochastic_gradient(problem, options=options)

    # Replay the first epoch independently. Each pair gets the current x.
    order = np.random.default_rng(seed).permutation(targets.size)
    x = float(problem.initial_design[0])
    for pair in targets[order].reshape(-1, options.batch_size):
        gradient = x - pair.mean()
        x -= options.learning_rate * gradient
        print("Pair", pair, "Gradient", gradient, "Predicted x", x)
    print("Recorded first endpoint", result.history[0].point)
    for epoch in result.history:
        print(
            f"Epoch {epoch.iteration}   x = {epoch.point[0]:.1f}   "
            f"mean batch loss = {epoch.mean_batch_loss:.2f}   "
            f"full loss = {epoch.objective_value:.2f}"
        )
    print(result.status.value, result.point, "Full gradient norm", result.projected_gradient_norm)
    print("Distance to the target mean", abs(result.point[0] - targets.mean()))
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
        else RunArchive("stochastic_gradient", results_folder=Path(results_folder))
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

    from designoptpy.core.plotting import figure_style
    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.point import plotting as plots

    method = "Stochastic gradient descent"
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
            with plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(10.5, 6.2))
                _draw(figure, result)
            if folder is not None:
                save_figure(figure, folder / "decision.png")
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


def _draw(figure: Figure, result: StochasticGradientResult) -> None:
    """Compare the two recorded losses on the same scale."""
    axes = figure.subplots()
    axes.set_title("In epoch 5, batch loss rises as full loss falls", fontsize=18, pad=40)
    axes.text(
        0.5,
        1.035,
        r"Each of six targets $y$ gives loss $(x-y)^2/2$. "
        r"Each update sets $x$ to a shuffled pair's mean.",
        transform=axes.transAxes,
        ha="center",
        fontsize=13,
        color="#354861",
    )
    epochs = [record.iteration for record in result.history]
    batch = [record.mean_batch_loss for record in result.history]
    full = [record.objective_value for record in result.history]
    axes.set(
        xlabel="Epoch",
        ylabel="Mean loss",
        xticks=epochs,
        xlim=(0.85, 7.15),
        ylim=(1.9, 6.2),
        yticks=np.arange(2, 7),
    )
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)
    axes.hlines(np.arange(2, 7), 0.85, 5.05, color="#e0e5eb", linewidth=0.8, zorder=0)
    axes.xaxis.set_label_coords((3 - 0.85) / 6.3, -0.065)
    purple, blue = TOL_BRIGHT["purple"], TOL_BRIGHT["blue"]
    axes.plot(
        epochs,
        batch,
        "s--",
        color=purple,
        linewidth=2.2,
        markersize=7,
        markerfacecolor="white",
        markeredgewidth=1.8,
    )
    axes.plot(epochs, full, "o-", color=blue, linewidth=2.5, markersize=9, markeredgecolor="white")
    for value, label, detail, color in (
        (batch[-1], "Mean batch loss", "Each pair's loss before its update", purple),
        (full[-1], "Full loss", "All targets at each epoch's end", blue),
    ):
        axes.text(5.15, value + 0.05, f"{label}  {value:.2f}", color=color, fontsize=14)
        axes.text(5.15, value - 0.05, detail, color="#354861", va="top", fontsize=12)
    assert result.projected_gradient_norm is not None
    axes.text(
        5.15,
        2.73,
        f"This shuffle reaches the minimum\nat $x = {result.point[0]:g}$ in epoch 5.\n"
        f"Full gradient norm = {result.projected_gradient_norm:g}",
        color=blue,
        linespacing=1.4,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="open no windows")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    args = parser.parse_args()
    run(results_folder=None if args.no_save else "RESULTS", show_figures=not args.no_show)
