# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why tree disagreement gives a trial a positive expected improvement.

Run ``python examples/simple_examples/random_forest_optimization.py`` from ``designoptpy``.
Minimize ``f(x) = 3.5 + (x - 1)² / 2`` over the integers from 0 to 4.
The initial observations cost 4 at x = 0 and 8 at x = 4.
Each tree fits two observations drawn with replacement. A tree that draws
both designs splits at x = 2. A tree that draws the same design twice
predicts its cost everywhere.

The trials x = 1 and x = 2 lie on the same side of every split.
They tie for the highest score. The search selects x = 1 first.
At this trial, two trees predict 4 and two predict 8.
Their mean is 6 and their population standard deviation is 2. No tree
predicts a cost below 4. The normal distribution with this mean and spread
does assign probability to lower costs. This approximation gives the search
a reason to try a design even when its predicted mean looks unpromising.

For a possible cost c, the gain is ``max(4 - c, 0)``. Averaging this gain
under the normal distribution gives the expected improvement. A prediction
of 6 with zero spread would give no gain. With spread 2 the expected gain
is about 0.167. The actual evaluation lowers the cost by 0.5.
See :mod:`designoptpy.point.methods.random_forest_optimization` for the method.

The script saves console output and a figure in
``RESULTS/random_forest_optimization/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the first trial from ``designoptpy``::

    from examples.simple_examples.random_forest_optimization import run
    result = run(results_folder=None, keep_figures=True)
    trial = result.history[0]
    print(trial.predicted_mean, trial.predicted_standard_deviation)
    print(trial.expected_improvement, trial.trial_value)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.point import (
    OptimizationProblem,
    OptimizationStatus,
    RandomForestIteration,
    RandomForestOptions,
    SequentialModelResult,
    random_forest_optimization,
)


def _draw(figure: Figure, trial: RandomForestIteration, best: float, model: NormalDist) -> None:
    """Compare the probability of a gain with its expected size at the same trial."""
    ink, gray, blue, green = "#12283d", "#42566e", "#205d94", "#146340"
    figure.suptitle(
        "Why test a design with a predicted cost of 6 when 4 is best so far?",
        fontsize=21,
        color=ink,
        y=0.965,
    )
    figure.text(
        0.5,
        0.862,
        f"At $x = {trial.trial_point[0]:g}$, two trees predict 4 and two predict 8.  "
        f"The random forest gives a mean of {model.mean:g} and a standard deviation "
        f"of {model.stdev:g}.",
        ha="center",
        fontsize=15,
        color=gray,
    )
    chance = figure.add_axes((0.09, 0.30, 0.38, 0.44))
    gain = figure.add_axes((0.59, 0.30, 0.38, 0.44))
    for axes, title, top, label in (
        (chance, "How likely is a lower cost?", 0.24, "Probability density"),
        (gain, "How large is the expected gain?", 0.10, r"Gain $\times$ density"),
    ):
        axes.set_title(title, fontsize=17, color=ink, pad=14)
        axes.set(xlim=(-4, 14), ylim=(0, top), xlabel="Modeled cost $c$", ylabel=label)
        axes.xaxis.label.set_color(ink)
        axes.yaxis.label.set_color(ink)
        axes.set_xticks(np.arange(-4, 15, 2))
        axes.tick_params(length=0, pad=8, colors=gray)
        axes.spines[:].set_visible(False)
        axes.grid(False)
        axes.axhline(0, color=gray, lw=1.5)
        axes.axvline(best, color=green, ls="--", lw=1.6)
        axes.text(best - 0.4, top * 0.93, f"Best so far = {best:g}", color=green, ha="right")

    cost = np.linspace(-4, 14, 901)
    density = np.array([model.pdf(c) for c in cost])
    chance.plot(cost, density, color=blue, lw=2.8)
    chance.fill_between(cost, density, where=cost <= best, color="#a6dfc3")
    peak = model.pdf(model.mean)
    chance.vlines(model.mean, 0, peak, color=blue, ls=":", lw=1.6)
    chance.text(model.mean, peak + 0.01, f"Mean = {model.mean:g}", color=blue, ha="center")
    chance.annotate(
        f"{model.cdf(best):.1%} chance\nof a lower cost",
        xy=(3, model.pdf(3)),
        xytext=(-0.6, 0.12),
        ha="center",
        color=green,
        arrowprops={"arrowstyle": "->", "color": green},
    )
    chance.annotate(
        f"Normal model\nStandard deviation {model.stdev:g}",
        xy=(8.5, model.pdf(8.5)),
        xytext=(11.0, 0.16),
        color=blue,
        ha="center",
        arrowprops={"arrowstyle": "-", "color": blue, "shrinkB": 6},
    )
    weighted_gain = np.maximum(best - cost, 0) * density
    gain.fill_between(cost, weighted_gain, color="#a6dfc3")
    gain.plot(cost, weighted_gain, color=green, lw=2.8)
    gain.annotate(
        f"Expected gain\n{trial.expected_improvement:.3f}",
        xy=(1.9, (best - 1.9) * model.pdf(1.9)),
        xytext=(-0.9, 0.07),
        ha="center",
        color=green,
        arrowprops={"arrowstyle": "->", "color": green},
    )
    gain.text(9, 0.034, "Costs at or above 4\ngive zero gain.", ha="center", color=gray)
    for center, note in (
        (
            0.28,
            "The shaded area gives the chance of beating 4.\nA fixed cost of 6 could never beat 4.",
        ),
        (
            0.78,
            "Multiply the density by the gain $\\max(4-c, 0)$.\n"
            "The shaded area gives the expected gain.",
        ),
    ):
        for y, line in zip((0.15, 0.115), note.splitlines(), strict=True):
            figure.text(center, y, line, ha="center", color=ink, fontsize=15)
    figure.text(
        0.5,
        0.035,
        "A standard deviation of 2 gives a positive expected gain.  "
        f"At $x = {trial.trial_point[0]:g}$ the observed gain is "
        f"${best:g} - {trial.trial_value:g} = {best - trial.trial_value:g}$.",
        color=ink,
        fontsize=15,
        ha="center",
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> SequentialModelResult:
    """Fit four trees and compare the expected and observed gains of one trial.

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
    SequentialModelResult
        The three observations and the recorded forest prediction.

    Raises
    ------
    ArithmeticError
        The recorded prediction, score or observation differs from the illustration.
    """
    problem = OptimizationProblem.from_bounds(
        lambda p: 3.5 + (p[:, 0] - 1) ** 2 / 2,
        [[0], [4]],
        [0],
        [4],
        integer_variables=[0],
    )
    options = RandomForestOptions(initial_evaluations=2, n_trees=4, max_evaluations=3, rng=1)
    result = random_forest_optimization(problem, options=options)
    if result.status is not OptimizationStatus.MAX_EVALUATIONS or len(result.history) != 1:
        raise ArithmeticError("The budget must allow exactly one trial after initialization.")
    trial = result.history[0]
    assert isinstance(trial, RandomForestIteration)
    if trial.predicted_mean != 6 or trial.predicted_standard_deviation != 2:
        raise ArithmeticError("The four trees must split evenly between costs 4 and 8.")
    model = NormalDist(trial.predicted_mean, trial.predicted_standard_deviation)
    best = float(np.min(result.observed_values[:2]))
    # Integrate (best - cost) times the normal density up to the best cost.
    expected = (best - model.mean) * model.cdf(best) + model.variance * model.pdf(best)
    if not (
        np.array_equal(result.observed_values, [4, 8, 3.5])
        and trial.trial_point[0] == 1
        and trial.trial_value == result.objective_value == 3.5
        and trial.expected_improvement is not None
        and np.isclose(trial.expected_improvement, expected)
    ):
        raise ArithmeticError("The trial must match the normal score and lower the cost to 3.5.")

    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("random_forest_optimization", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(f"The two starting designs cost 4 and 8. The best cost is {best:g}.")
            print(
                f"At x = 1 the mean is {model.mean:g}. The standard deviation is {model.stdev:g}."
            )
            print(f"The normal approximation puts {model.cdf(best):.1%} below {best:g}.")
            print(f"The expected gain is {trial.expected_improvement:.3f}.")
            print(
                f"The trial costs {trial.trial_value:g}. The gain is {best - trial.trial_value:g}."
            )
            print(f"The run stopped at the budget of {result.counts.objective} evaluations.")
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=15)):
                    figure = plt.figure(figsize=(14, 8), layout="none")
                    _draw(figure, trial, best, model)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "random_forest_optimization.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect a forest's expected improvement.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)
