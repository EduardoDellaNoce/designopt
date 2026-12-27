# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why a radial basis search can pass over the lowest predicted merit.

The search minimizes ``f(x) = (2x - 1.25)²`` on the unit interval. Three observations
at 0, 0.5 and 1 leave the budget for one more evaluation. Four candidates compete
for it. The example replays the draws from the saved random state and checks the
winner against the recorded trial.

The cubic radial basis model adds a line to a weighted sum of cubed distances.
Its weights sum to zero and their first moment vanishes. The equally spaced
samples therefore give weights proportional to (1, -2, 1). The second difference
of the three merits is 2. The same difference of the weighted distance sum with
coefficients (1, -2, 1) is 1. The factor is therefore 2. Matching both endpoints
gives the line ``1/16 - x``.

The search scales predicted merit and distance to the nearest sample separately.
Across the four candidates, linear scaling assigns cost 0 to each best value
and 1 to each worst value. Lower predictions and longer distances reduce cost.
The first trial minimizes the weighted sum of these costs.
See :mod:`designoptpy.point.methods.radial_basis_optimization` for the method.

The full search uses a continuous test problem, (2x - 1.25)² on [0, 1].
The minimum is zero at x = 0.625. Only the selected trials add observations.
Try candidate_count=4 again in run(). Check the prediction weights in
the history. Which trial first improves the initial best?

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip recording. After import, run(keep_figures=True)
leaves the views open for inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.style import GOOD_COLOR, ITEM_COLORS, darker_color
from designoptpy.point import (
    OptimizationProblem,
    OptimizationStatus,
    RadialBasisIteration,
    RadialBasisOptions,
    SequentialModelResult,
    radial_basis_optimization,
)


def _prediction(x: FloatArray) -> FloatArray:
    """Evaluate the cubic interpolant through the three initial observations."""
    radial: FloatArray = 2 * (x**3 - 2 * np.abs(x - 0.5) ** 3 + (1 - x) ** 3)
    return radial + 1 / 16 - x


def _draw(
    figure: Figure,
    result: SequentialModelResult,
    trial: RadialBasisIteration,
    x: FloatArray,
    distances: FloatArray,
    merit_cost: FloatArray,
    distance_cost: FloatArray,
) -> None:
    """Connect the predictions to the two contributions to each candidate score."""
    ink, gray = "#12283d", "#42566e"
    blue, gold = ITEM_COLORS[0], "#956300"
    green = darker_color(GOOD_COLOR)
    predicted = _prediction(x)
    scores = merit_cost + distance_cost
    weight = trial.prediction_weight
    figure.suptitle("Why does radial basis search choose D?", y=0.965, fontsize=22, color=ink)
    figure.text(
        0.5,
        0.865,
        r"Minimize $f(x) = (2x - 1.25)^2$ on $[0, 1]$.   The samples used 3 of 4 evaluations.",
        ha="center",
        color=gray,
        fontsize=16,
    )
    model = figure.add_axes((0.075, 0.29, 0.365, 0.45))
    table = figure.add_axes((0.49, 0.29, 0.49, 0.45))
    model.set_title(
        "C has the lowest prediction of the four candidates", pad=15, fontsize=16, color=ink
    )
    model.set(xlim=(-0.03, 1.03), ylim=(-0.08, 1.7), xlabel="Design $x$", ylabel="Merit $f(x)$")
    model.xaxis.label.set_color(ink)
    model.yaxis.label.set_color(ink)
    model.set_xticks([0, 0.25, 0.5, 0.75, 1])
    model.set_yticks([0, 0.5, 1, 1.5])
    model.spines[:].set_visible(False)
    model.tick_params(length=0, colors=gray)
    model.grid(False)
    model.grid(axis="y", color="#e1e9f0", linewidth=1)
    grid = np.linspace(0, 1, 301)
    model.plot(grid, _prediction(grid), color=blue, lw=2.5)
    model.plot(
        result.observed_points[:3, 0],
        result.observed_values[:3],
        "o",
        color=ink,
        mec="white",
        mew=1.5,
        ms=12,
    )
    nearest = result.observed_points[1, 0]
    model.vlines(
        [nearest, x[3]],
        [result.observed_values[1], 1.27],
        1.4,
        color=gold,
        lw=1.4,
        linestyles=":",
        zorder=1,
    )
    model.annotate(
        "",
        xy=(x[3], 1.4),
        xytext=(nearest, 1.4),
        arrowprops={"arrowstyle": "<->", "color": gold, "lw": 2, "shrinkA": 0, "shrinkB": 0},
    )
    model.text((nearest + x[3]) / 2, 1.53, f"Distance {distances[3]:.4f}", ha="center", color=gold)
    table.set_title("The lowest combined score wins", pad=15, fontsize=16, color=ink)
    table.set(xlim=(-1.34, 1.15), ylim=(-0.9, 3.95))
    table.set_axis_off()
    for column, label in (
        (-1.04, "$x$"),
        (-0.63, "Prediction"),
        (-0.22, "Distance"),
        (0.44, "Score"),
    ):
        table.text(column, 3.72, label, ha="center", color=gray, fontsize=13)
    table.axhspan(-0.4, 0.4, color="#e1f1eb")
    for i, letter in enumerate("ABCD"):
        row = 3 - i
        color = green if i == 3 else ink
        model.vlines(x[i], predicted[i], 1.06, color=color, lw=1.3, linestyles="--")
        model.plot(x[i], predicted[i], "D", color=color, ms=10, mec="white", mew=1.2)
        model.text(x[i], 1.13, letter, ha="center", color=color, weight="bold")
        table.text(-1.28, row, letter, va="center", ha="center", color=color, weight="bold")
        for column, value in ((-1.04, x[i]), (-0.63, predicted[i]), (-0.22, distances[i])):
            table.text(column, row, f"{value:.4f}", va="center", ha="center", color=color)
        table.barh(row, merit_cost[i], height=0.36, color=blue)
        table.barh(
            row,
            distance_cost[i],
            left=merit_cost[i],
            height=0.36,
            color=gold,
            hatch="///",
            edgecolor="white",
            linewidth=0,
        )
        if merit_cost[i] > 0 and distance_cost[i] > 0:
            table.vlines(merit_cost[i], row - 0.18, row + 0.18, color="white", lw=1.3)
        table.text(scores[i] + 0.035, row, f"{scores[i]:.3f}", va="center", color=color)
    for column, color, label in (
        (-1.16, blue, f"{weight:.0%} prediction cost"),
        (0.04, gold, f"{1 - weight:.0%} distance cost"),
    ):
        table.barh(
            -0.75,
            0.085,
            left=column - 0.0425,
            height=0.3,
            color=color,
            hatch="///" if color == gold else None,
            edgecolor="white",
            linewidth=0,
        )
        table.text(column + 0.07, -0.75, label, va="center", color=ink)
    for center, lines in (
        (
            0.255,
            (
                "Circles show observations. The curve shows the model.",
                "Diamonds mark the four predictions.",
                f"The sample at $x = {nearest:g}$ is closest to D. A has the longest distance.",
            ),
        ),
        (
            0.735,
            (
                "Lower predictions and longer distances reduce cost.",
                "Each cost scales linearly from best (0) to worst (1) among the four.",
                f"D scores {merit_cost[3]:.3f} + {distance_cost[3]:.3f} = {scores[3]:.3f} "
                "after weighting.",
            ),
        ),
    ):
        for y, line in zip((0.174, 0.140, 0.106), lines, strict=True):
            figure.text(center, y, line, ha="center", color=ink)
    figure.text(
        0.5,
        0.032,
        "Evaluating D improves the best merit from "
        f"{min(result.observed_values[:3]):.4f} to {trial.trial_value:.4f}.",
        ha="center",
        color=ink,
        linespacing=1.4,
    )


def _decision(draw: bool) -> Figure | None:
    """Check one selection and optionally illustrate it with the recorded values."""
    problem = OptimizationProblem.from_bounds(
        lambda p: (2 * p[:, 0] - 1.25) ** 2, [[0.0], [0.5], [1.0]], [0], [1]
    )
    options = RadialBasisOptions(
        initial_evaluations=3, candidate_count=4, max_evaluations=4, rng=18
    )
    result = radial_basis_optimization(problem, options=options)
    if result.status is not OptimizationStatus.MAX_EVALUATIONS or len(result.history) != 1:
        raise ArithmeticError("The four evaluations must include exactly one trial.")
    trial = result.history[0]
    assert isinstance(trial, RadialBasisIteration) and result.initial_rng_state is not None
    samples = result.observed_points[:3, 0]
    merits = result.observed_values[:3]

    # All initial designs were supplied. The first draws are two uniform candidates
    # and two Gaussian steps from the best sample. Label them in increasing x order.
    rng = np.random.default_rng()
    rng.bit_generator.state = dict(result.initial_rng_state)
    uniform = rng.uniform(0, 1, size=2)
    local = samples[np.argmin(merits)] + rng.normal(0, options.perturbation_scale, size=2)
    x = np.sort(np.clip(np.concatenate((uniform, local)), 0, 1))
    predicted = _prediction(x)
    distances = np.min(np.abs(x[:, None] - samples), axis=1)
    weight = trial.prediction_weight
    merit_cost = weight * (predicted - predicted.min()) / np.ptp(predicted)
    distance_cost = (1 - weight) * (distances.max() - distances) / np.ptp(distances)
    scores = merit_cost + distance_cost
    if not (
        np.allclose(_prediction(samples), merits)
        and np.argmin(predicted) == 2
        and np.argmax(distances) == 0
        and np.argmin(np.abs(x[3] - samples)) == 1
        and np.argmin(scores) == 3
        and np.isclose(trial.trial_point[0], x[3])
        and trial.trial_value < merits.min()
    ):
        raise ArithmeticError("The combined score must select D and improve the best merit.")

    print(f"The score gives {weight:.0%} to prediction and {1 - weight:.0%} to distance.")
    for i, letter in enumerate("ABCD"):
        print(
            f"{letter} at x = {x[i]:.6f} has prediction {predicted[i]:.6f}, "
            f"distance {distances[i]:.6f} and score "
            f"{merit_cost[i]:.4f} + {distance_cost[i]:.4f} = {scores[i]:.4f}."
        )
    print(f"D wins. Its observed merit is {trial.trial_value:.4f}.")
    print(f"The budget ended after {result.counts.objective} evaluations.")
    if not draw:
        return None
    with plt.ioff(), plt.rc_context(figure_style(font_size=14)):
        figure = plt.figure(figsize=(13.2, 7.3), layout="none")
        _draw(figure, result, trial, x, distances, merit_cost, distance_cost)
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
        else RunArchive("radial_basis_optimization", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(
            lambda p: (2 * p[:, 0] - 1.25) ** 2, [[0.0], [0.5], [1.0]], [0], [1]
        )
        options = RadialBasisOptions(
            initial_evaluations=3, candidate_count=64, max_evaluations=18, rng=18
        )
        result = radial_basis_optimization(problem, options=options)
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
