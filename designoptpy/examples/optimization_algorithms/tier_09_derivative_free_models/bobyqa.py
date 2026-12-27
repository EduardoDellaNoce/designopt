# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how BOBYQA continues along a bound within one trust-region step.

Bound optimization by quadratic approximation (BOBYQA) fits a model
to objective values. Here six samples determine the full quadratic
``q(x, y) = (x - 2)^2 + (x + y - 2)^2``. It matches the cost exactly.

The view in decision.png enlarges the first step from the best sample at (1, 1).
The model gradient there is (-2, 0), so the first direction increases x.
The line minimum at x = 1.5 lies beyond the upper bound of 1.4.
The box trust-region solver (TRSBOX) fixes x at 1.4 and restarts in y.
Both moves fit inside the trust region. The solver evaluates the cost
only at the endpoint of this step. The intermediate contact in the figure
comes from the recorded model. See :mod:`designoptpy.point.methods.bobyqa`.

Inspect run().history[0].interpolation_points. Which sample reveals
that moving in x also changes the slope in y?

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
from matplotlib.figure import Figure

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting.style import GOOD_COLOR, darker_color
from designoptpy.point import (
    BobyqaIteration,
    BobyqaOptions,
    ConstrainedOptimizationResult,
    OptimizationProblem,
    bobyqa,
)


def _cost(points: FloatArray) -> FloatArray:
    """Couple the two coordinates so changing x shifts the best y."""
    x, y = points.T
    cost: FloatArray = (x - 2) ** 2 + (x + y - 2) ** 2
    return cost


def _model(first: BobyqaIteration, points: FloatArray) -> FloatArray:
    """Evaluate the recorded quadratic without calling the objective."""
    assert first.interpolation_values is not None
    assert first.model_gradient is not None and first.model_hessian is not None
    steps = points - first.model_center
    slopes = first.model_gradient + 0.5 * (steps @ first.model_hessian)
    return first.interpolation_values.min() + np.sum(steps * slopes, axis=1)


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> ConstrainedOptimizationResult:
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
    ConstrainedOptimizationResult
        Full run with the recorded decisions.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("bobyqa", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(_cost, [0, 0], [-2, -2], [1.4, 2])
        options = BobyqaOptions(n_interpolation_points=6, retain_model=True)
        result = bobyqa(problem, options=options)
        explain_steps(result, problem)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(result: ConstrainedOptimizationResult, problem: OptimizationProblem) -> None:
    """Trace the decisions and check the recorded result."""
    first = result.history[0]
    assert isinstance(first, BobyqaIteration)
    _, y = first.model_center
    # At fixed y, the x derivative is 4x + 2y - 8.
    line_minimum = 2 - y / 2
    bound = problem.bounds.upper[0]
    contact = np.array([bound, y])
    # On the face, the y derivative vanishes at y = 2 - bound.
    print("Samples", first.interpolation_points)
    print("Model center", first.model_center, "Model gradient", first.model_gradient)
    print("Line minimum at x =", line_minimum, "Contact at", contact)
    print("Predicted cost at contact", _model(first, contact[None, :])[0])
    print("Face minimum", np.array([bound, 2 - bound]), "Recorded trial", first.trial_point)

    target = np.array([1.4, 0.6])
    print(result.status.value, result.point, "Cost", result.objective_value)
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print("Iterations", result.n_iterations, "Objective evaluations", result.counts.objective)


def plot_run(
    result: ConstrainedOptimizationResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting import figure_style
    from designoptpy.point import plotting as plots

    method = "BOBYQA"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record(
            "contour",
            plots.plot_point_optimization_contour_2d(
                result.problem.objective, result.problem.bounds
            ),
        )
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        for number, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{number}", view)
        with plt.rc_context(figure_style(font_size=14)):
            figure = plt.figure(figsize=(10.5, 7.7), layout="none")
            first = result.history[0]
            assert isinstance(first, BobyqaIteration)
            contact = np.array([result.problem.bounds.upper[0], first.model_center[1]])
            _draw(figure, first, contact)
        record("decision", figure)


def _draw(figure: Figure, first: BobyqaIteration, contact: FloatArray) -> None:
    """Trace two model moves and distinguish the only new observation."""
    assert first.trial_point is not None and first.trial_objective_value is not None
    center, trial = first.model_center, first.trial_point
    initial, predicted = _model(first, np.vstack((center, contact)))
    bound = contact[0]
    ink, gray = "#12283d", "#465a70"
    blue, purple, green = "#205d94", "#922965", darker_color(GOOD_COLOR)

    figure.suptitle("BOBYQA keeps searching along the bound", fontsize=21, color=ink, y=0.97)
    figure.text(
        0.5,
        0.87,
        "Curves show the model $q=(x-2)^2+(x+y-2)^2$, which equals the cost here.",
        color=gray,
        ha="center",
        fontsize=14,
    )
    axes = figure.add_axes((0.08, 0.25, 0.9, 0.565))
    axes.set(
        xlim=(0.5, 2.08),
        ylim=(0.31, 1.31),
        aspect="equal",
        xticks=[0.6, 0.8, 1, 1.2, 1.4],
        yticks=[0.4, 0.6, 0.8, 1, 1.2],
        xlabel="$x$",
        ylabel="$y$",
    )
    axes.xaxis.set_label_coords(0.28, -0.095)
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0, colors=gray)
    axes.grid(False)

    x, y = np.meshgrid(np.linspace(0.5, bound, 200), np.linspace(0.31, 1.31, 200))
    q = _model(first, np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
    levels = [0.48, 0.75, 1, 1.5, 2]
    axes.contour(x, y, q, levels, colors="#708196", linewidths=1.4)
    # Align labels on one horizontal slice, where cost decreases from left to right.
    row = 28
    for level in levels:
        location = np.interp(level, q[row, ::-1], x[row, ::-1])
        axes.text(
            location,
            y[row, 0],
            f"{level:g}",
            ha="center",
            va="center",
            color=gray,
            fontsize=13,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
        )
    axes.axvspan(bound, 2.08, color="#f0f3f7", lw=0)
    axes.axvline(bound, color=ink, lw=2, linestyle=(0, (5, 4)))
    axes.text(1.47, 1.21, rf"Beyond the bound  $x > {bound:g}$", color=ink, fontsize=15)
    for start, end, color in ((center, contact, purple), (contact, trial, green)):
        axes.annotate(
            "",
            xy=(end[0], end[1]),
            xytext=(start[0], start[1]),
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": 3.2,
                "mutation_scale": 22,
                "shrinkA": 7,
                "shrinkB": 9,
            },
        )

    axes.plot(*center, "o", ms=13, color=blue, mec="white", mew=1.5, zorder=5)
    axes.plot(*contact, "D", ms=11, mfc="white", mec=purple, mew=2.3, zorder=5)
    axes.plot(*trial, "D", ms=13, color=green, mec="white", mew=1.5, zorder=5)
    axes.text(
        center[0] - 0.02,
        center[1] + 0.065,
        f"Start\nCost {initial:g}",
        ha="right",
        va="bottom",
        color=blue,
        linespacing=1.25,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
    )
    axes.text(
        1.47,
        contact[1],
        f"1. Steepest descent to $x={bound:g}$\n$q({bound:g},{contact[1]:g})={predicted:.2f}$",
        va="center",
        color=purple,
        linespacing=1.5,
    )
    axes.text(
        1.47,
        trial[1],
        f"2. Hold $x$. Lower $y$ to {trial[1]:g}\nObserved cost {first.trial_objective_value:.2f}",
        va="center",
        color=green,
        linespacing=1.4,
    )
    figure.text(
        0.5,
        0.028,
        "At $(1,1)$, the negative gradient $(2,0)$ points right.\n"
        "On the bound, $q(1.4,y)=0.36+(y-0.6)^2$ is smallest at $y=0.6$.\n"
        "Only the endpoint needs a new evaluation.",
        linespacing=1.35,
        ha="center",
        fontsize=14,
        color=ink,
    )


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
