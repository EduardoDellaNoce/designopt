# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why tree disagreement gives a trial a positive expected improvement.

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

The full search uses a continuous test problem, (2x - 1.25)² on [0, 1].
The minimum is zero at x = 0.625. Only the selected trials add observations.
Try four trees again in run(). Inspect the expected improvement in
each record. A random exploration step does not use this score.

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip recording. After import, run(keep_figures=True)
leaves the views open for inspection.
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


def _decision(draw: bool) -> Figure | None:
    """Check one selection and optionally illustrate it with the recorded values."""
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

    print(f"The two starting designs cost 4 and 8. The best cost is {best:g}.")
    print(f"At x = 1 the mean is {model.mean:g}. The standard deviation is {model.stdev:g}.")
    print(f"The normal approximation puts {model.cdf(best):.1%} below {best:g}.")
    print(f"The expected gain is {trial.expected_improvement:.3f}.")
    print(f"The trial costs {trial.trial_value:g}. The gain is {best - trial.trial_value:g}.")
    print(f"The run stopped at the budget of {result.counts.objective} evaluations.")
    if not draw:
        return None
    with plt.ioff(), plt.rc_context(figure_style(font_size=15)):
        figure = plt.figure(figsize=(14, 8), layout="none")
        _draw(figure, trial, best, model)
    return figure


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> SequentialModelResult:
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
    SequentialModelResult
        Best observation and trial records of the continuous search.

    Raises
    ------
    ArithmeticError
        A recorded decision disagrees with the worked example.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("random_forest_optimization", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(
            lambda p: (2 * p[:, 0] - 1.25) ** 2, [[0.0], [0.5], [1.0]], [0], [1]
        )
        options = RandomForestOptions(initial_evaluations=3, max_evaluations=18, rng=18)
        result = random_forest_optimization(problem, options=options)
        explain_steps(result)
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
        else:
            _decision(False)
        return result


def explain_steps(result: SequentialModelResult) -> None:
    """Trace the decisions and check the recorded result."""
    x = result.point[0]
    print("Full search", result.status.value, result.counts.objective, "objective evaluations")
    print(f"Best observed x = {x:.6g}, cost {result.objective_value:.6g}")
    print(f"Distance to 0.625 = {abs(x - 0.625):.4g}. Exact cost there = 0.")


def plot_run(
    result: SequentialModelResult,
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
        decision = _decision(True)
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record("progress", plots.plot_objective_value_progress_nd(result, animate=animate))
        for i, summary in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{i}", summary)
        assert decision is not None
        record("selection", decision)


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
