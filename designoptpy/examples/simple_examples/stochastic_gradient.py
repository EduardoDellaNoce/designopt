# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare the loss during stochastic updates with the loss at the epoch endpoint.

Run ``python examples/simple_examples/stochastic_gradient.py`` from ``designoptpy``.
Fit one number x to six targets. Each target y contributes (x - y)² / 2.
The full loss averages these six terms. Its derivative is x minus the mean
target, so the minimum occurs at x = 4.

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

The script saves the console output and figure in ``RESULTS/stochastic_gradient/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the endpoints in a Python session started in ``designoptpy``::

    from examples.simple_examples.stochastic_gradient import run
    result = run(results_folder=None, keep_figures=True)
    for epoch in result.history:
        print(epoch.iteration, epoch.point, epoch.mean_batch_loss, epoch.objective_value)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    StochasticGradientOptions,
    StochasticGradientResult,
    StochasticProblem,
    stochastic_gradient,
)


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


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> StochasticGradientResult:
    """Fit one number with shuffled pairs and compare both loss measurements.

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
    StochasticGradientResult
        Epoch records and the final full-gradient check.

    Raises
    ------
    ArithmeticError
        The final epoch misses the minimum or the two losses fail to move apart.
    """
    targets = np.array([1.0, 2.0, 3.0, 5.0, 6.0, 7.0])
    problem = StochasticProblem(
        objective=lambda x, i: 0.5 * (x[:, 0] - targets[i]) ** 2,
        gradient=lambda x, i: x - targets[i, None],
        n_samples=targets.size,
        initial_design=np.zeros(1),
    )
    options = StochasticGradientOptions(
        batch_size=2, learning_rate=1.0, max_iterations=5, record_full_objective=True, rng=15
    )
    result = stochastic_gradient(problem, options=options)
    if not result.success or len(result.history) != 5 or result.point[0] != targets.mean():
        raise ArithmeticError("The fifth epoch did not reach the mean target.")
    previous, final = result.history[-2:]
    if not (
        previous.mean_batch_loss < final.mean_batch_loss
        and previous.objective_value > final.objective_value
    ):
        raise ArithmeticError("The two losses must move in opposite directions in epoch 5.")

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("stochastic_gradient", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        for epoch in result.history:
            print(
                f"Epoch {epoch.iteration}   x = {epoch.point[0]:.1f}   "
                f"mean batch loss = {epoch.mean_batch_loss:.2f}   "
                f"full loss = {epoch.objective_value:.2f}"
            )
        print(f"The final full gradient has norm {result.projected_gradient_norm}.")
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(10.5, 6.2))
                try:
                    _draw(figure, result)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "stochastic_gradient.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare batch and full losses by epoch.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
