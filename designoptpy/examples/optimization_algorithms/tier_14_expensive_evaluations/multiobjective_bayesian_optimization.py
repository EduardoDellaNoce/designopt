# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why the expected gain of a design can differ from its measured gain.

An integer design x from 0 to 9 has two costs,
``1 + x`` and ``10 - x**2 / 9``. Increasing x improves the second cost
and worsens the first. The solver observes designs 0, 3 and 9 first.
The budget allows one more observation.

Each cost pair covers the rectangle from that pair up and right to
the reference point (11, 11). The area of the union is the hypervolume.
The archive holds the observed pairs that no other pair improves in
one cost without worsening the other. Only new coverage adds area.

The solver fits an independent Gaussian process to each cost. Expected
hypervolume improvement (EHVI) averages the new area over the two
predicted cost distributions. The solver computes this average exactly
for each of the seven trials. Only the trial with the highest average
receives a measurement. Its actual costs determine the added area.
See :mod:`designoptpy.point.methods.multiobjective_bayesian_optimization`.

The full search repeats the measurement on the same ten designs.
All ten belong to the front. At the reference (11, 11), each design x
adds a unit-width strip of height 1 + x²/9. Their sum checks coverage.
Try four new evaluations instead of seven. Which strips remain incomplete?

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
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.point import (
    MultiobjectiveBayesianIteration,
    MultiobjectiveBayesianOptions,
    MultiobjectiveBayesianResult,
    OptimizationProblem,
    OptimizationStatus,
    multiobjective_bayesian_optimization,
    pareto_hypervolume,
)
from designoptpy.point import plotting as plots


def _costs(designs: FloatArray) -> FloatArray:
    """Return one increasing cost and one decreasing cost per design."""
    x = designs[:, 0]
    return np.column_stack((1 + x, 10 - x**2 / 9))


def _draw(
    figure: Figure,
    step: MultiobjectiveBayesianIteration,
    reference: FloatArray,
    initial_area: float,
) -> None:
    """Show the trial scores and the new rectangle from the measured costs."""
    ink, gray = "#12283d", "#465971"
    blue, purple = "#135d90", "#8a2b77"
    figure.suptitle(
        "How expected hypervolume improvement selects the next design",
        fontsize=20,
        color=ink,
        y=0.97,
    )
    figure.text(
        0.5,
        0.89,
        r"Minimize both costs, $1+x$ and $10-x^2/9$. "
        r"We know the costs at $x=0,3,9$ and can measure one more design.",
        ha="center",
        color=gray,
        fontsize=14,
    )

    figure.text(
        0.5,
        0.844,
        "Hypervolume is the shaded area between the measured cost pairs and the reference point.",
        ha="center",
        color=gray,
        fontsize=14,
    )
    scores = figure.add_axes((0.083, 0.265, 0.38, 0.49))
    plane = figure.add_axes((0.56, 0.265, 0.41, 0.49))
    for axes in (scores, plane):
        axes.spines[:].set_visible(False)
        axes.xaxis.label.set_color(ink)
        axes.yaxis.label.set_color(ink)
        axes.tick_params(length=0, colors=gray)
        axes.grid(False)
        axes.set_axisbelow(True)
    scores.set_title("1. Predict the gain for each trial", color=ink, fontsize=16, pad=15)
    scores.set(xlim=(0.4, 8.6), ylim=(0, 14.5), yticks=range(0, 15, 2))
    scores.set_xlabel(r"Trial design $x$")
    scores.set_ylabel("Expected gain in area")
    scores.grid(axis="y", color="#dce4ec", linewidth=0.9, alpha=1)
    trials = step.trial_points[:, 0]
    chosen = step.offspring[0, 0]
    scores.set_xticks(range(1, 9))
    label_background = {"facecolor": "white", "edgecolor": "none", "pad": 0.5}
    scores.text(
        3,
        0.5,
        "Measured",
        rotation=90,
        color=gray,
        ha="center",
        va="bottom",
        fontsize=13,
        bbox=label_background,
    )
    for x, gain in zip(trials, step.predicted_improvement, strict=True):
        color = purple if x == chosen else blue
        scores.bar(x, gain, width=0.68, color=color)
        scores.text(
            x,
            gain + 0.22,
            f"{gain:.2f}",
            ha="center",
            color=color,
            fontsize=13,
            bbox=label_background,
        )

    plane.set_title(f"2. Measure the costs at $x={chosen:g}$", color=ink, fontsize=16, pad=15)
    plane.set(
        aspect="equal",
        xlim=(0, 12),
        ylim=(0, 12),
        xticks=range(0, 13, 2),
        yticks=range(0, 13, 2),
        xlabel="First cost",
        ylabel="Second cost",
    )
    plane.grid(color="#e0e7ee", linewidth=0.8, alpha=1)

    # The initial designs are ordered by increasing first cost.
    old = step.population_objectives[:-1]
    for x, y in old:
        plane.add_patch(
            Rectangle((x, y), *(reference - [x, y]), facecolor="#cfe5f4", edgecolor="none")
        )
    plane.step(
        old[:, 0],
        old[:, 1],
        where="post",
        color=blue,
        lw=1.6,
    )
    plane.plot(*old.T, "o", color=blue, ms=10, mec="white", mew=1.3, zorder=4)
    for (x, y), design in zip(old, step.population[:-1, 0], strict=True):
        last = design == 9
        plane.text(
            x - 0.58 if last else x,
            y if last else y - 0.55,
            f"$x={design:g}$",
            color=blue,
            ha="right" if last else "center",
            va="center" if last else "top",
            fontsize=14,
            bbox=label_background,
        )
    plane.text(
        7.1, 10, f"Initial area {initial_area:g}", ha="center", va="center", color=blue, fontsize=14
    )
    plane.plot(*reference, "D", color=ink, ms=9, mec="white", mew=1.2)
    plane.text(10.75, 11.25, "Reference (11, 11)", color=ink, ha="right", bbox=label_background)

    # The two neighboring cost pairs bound the previously uncovered rectangle.
    x, y = step.offspring_objectives[0]
    width, height = old[2, 0] - x, old[1, 1] - y
    plane.add_patch(Rectangle((x, y), width, height, facecolor="#f4d9e8", edgecolor=purple, lw=1.8))
    plane.plot(x, y, "D", color=purple, ms=10, mec="white", mew=1.2, zorder=4)
    plane.text(
        x - 0.45,
        y,
        f"$x={chosen:g}$  ({x:g}, {y:g})",
        ha="right",
        va="center",
        color=purple,
        fontsize=14,
        bbox=label_background,
    )
    plane.text(
        x + width / 2,
        y + height / 2,
        rf"${width:g} \times {height:g}$",
        color=purple,
        ha="center",
        va="center",
        fontsize=16,
    )
    expected = step.predicted_improvement.max()
    figure.text(
        0.273,
        0.125,
        f"The highest expected gain is {expected:.2f} at $x={chosen:g}$.",
        ha="center",
        fontsize=14,
        color=purple,
    )
    figure.text(
        0.765,
        0.125,
        f"The shaded area grows from {initial_area:g} to {step.hypervolume:g}.",
        ha="center",
        fontsize=14,
        color=purple,
    )
    figure.text(
        0.5,
        0.045,
        f"The expected gain of {expected:.2f} averages area gains over possible cost pairs. "
        f"The measured pair adds {width * height:g}.",
        ha="center",
        fontsize=14,
        color=ink,
    )


def _decision(draw: bool) -> Figure | None:
    """Check one selection and optionally illustrate it with the recorded values."""
    problem = OptimizationProblem.from_bounds(
        _costs, [[0], [3], [9]], [0], [9], integer_variables=[0]
    )
    options = MultiobjectiveBayesianOptions(
        acquisition="ehvi",
        hypervolume_reference_point=np.array([11.0, 11.0]),
        initial_evaluations=3,
        trial_batch_size=64,
        max_iterations=1,
        rng=4,
    )
    result = multiobjective_bayesian_optimization(problem, options=options)
    reference = result.hypervolume_reference_point
    if not (
        result.status is OptimizationStatus.MAX_ITERATIONS
        and not result.success
        and result.counts.objective == 4
        and len(result.history) == 1
        and reference is not None
    ):
        raise ArithmeticError("The search must stop after one new measurement.")
    step = result.history[0]
    initial_area = pareto_hypervolume(step.population_objectives[:-1], reference)
    best = int(np.argmax(step.predicted_improvement))
    if not (
        np.array_equal(np.sort(step.trial_points[:, 0]), [1, 2, 4, 5, 6, 7, 8])
        and step.trial_points[best, 0] == step.offspring[0, 0] == 6
        and np.array_equal(step.offspring_objectives, [[7, 6]])
        and initial_area == 25
        and step.hypervolume == result.final_hypervolume == 34
    ):
        raise ArithmeticError("Design 6 must add a square of area 9 to the initial archive.")

    # Design 3 bounds the new rectangle above. Design 9 bounds it on the right.
    x, y = step.offspring_objectives[0]
    gain = (10 - x) * (9 - y)
    print("Predicted area gain", step.predicted_improvement[best], "Measured gain", gain)
    if not np.isclose(initial_area + gain, step.hypervolume):
        raise ArithmeticError("The new rectangle must account for the area change.")
    print(f"The initial archive covers {initial_area:g} square units.")
    for index in step.trial_points[:, 0].argsort():
        design = step.trial_points[index, 0]
        print(f"Design {design:g} has expected gain {step.predicted_improvement[index]:.2f}.")
    print("The solver measures design 6. Its costs are 7 and 6.")
    print(f"The archive now covers {step.hypervolume:g} square units.")
    print(f"The solver stopped with {result.status} after one new measurement.")
    if not draw:
        return None
    with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
        figure = plt.figure(figsize=(12, 8), layout="none")
        _draw(figure, step, reference, initial_area)
    return figure


def solve() -> MultiobjectiveBayesianResult:
    """Return the observed tradeoffs after searching the integer catalog."""
    problem = OptimizationProblem.from_bounds(
        _costs, [[0], [3], [9]], [0], [9], integer_variables=[0]
    )
    options = MultiobjectiveBayesianOptions(
        acquisition="ehvi",
        hypervolume_reference_point=np.array([11.0, 11.0]),
        initial_evaluations=3,
        trial_batch_size=64,
        max_iterations=7,
        rng=4,
    )
    result = multiobjective_bayesian_optimization(problem, options=options)
    exact_area = sum(1 + x**2 / 9 for x in range(10))
    print("Full search", result.status.value, result.counts.objective, "objective rows")
    print(result.model_fits, "model fits and", result.acquisition_rows, "scored candidates")
    print("Observed area", result.final_hypervolume, "Complete area", exact_area)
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
        Archive, predictions and measured costs of the full search.

    Raises
    ------
    ArithmeticError
        A recorded decision disagrees with the worked example.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("multiobjective_bayesian_optimization", results_folder=Path(results_folder))
    ) as archive:
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        existing = set(plt.get_fignums())
        try:
            draw = folder is not None or show_figures or keep_figures
            decision = _decision(draw)
            result = solve()
            if draw:
                with plt.ioff():
                    views = {
                        "front": plots.plot_point_multiobjective_optimization_results(result).figure
                    }
                    assert decision is not None
                    views["selection"] = decision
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
