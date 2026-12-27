# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why two full interior-point steps stop short of an active bound.

The cost ``1 - x`` decreases as x increases. The bound ``x <= 1`` therefore
sets the minimum at x = 1. The log barrier subtracts ``mu * log(1 - x)``
from the cost. It grows without limit as x approaches 1 from below.

The barrier objective has slope ``-1 + mu / (1 - x)``. Its minimum occurs
where the slope is zero, so the gap ``1 - x`` equals mu. The solver targets
``(1 - x) * z = mu``, where z is the bound multiplier. Here z starts at
one and stays there because it balances the constant cost slope of -1.
The Newton equation becomes ``1 - x - step = mu``. One full step therefore
reaches the exact barrier minimum. In general this takes several steps.

The initial weight 2.5 makes the first two reductions easy to see. The solver
reduces the weight before each of these steps. It moves from 0 to 0.5
and then to 0.9. Later steps approach the bound while staying inside.
See :mod:`designoptpy.point.methods.interior_point` for the method.

For each step in run().history compare step.mu with 1 - step.point[0].
Does the agreement in decision.png persist until the last step?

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
from designoptpy.core.plotting.style import GOOD_COLOR, TOL_BRIGHT, darker_color
from designoptpy.point import (
    InteriorPointIteration,
    InteriorPointOptions,
    InteriorPointResult,
    OptimizationProblem,
    interior_point,
)


def _cost(points: FloatArray) -> FloatArray:
    """Return the distance to the upper bound for each design."""
    return 1 - points[:, 0]


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> InteriorPointResult:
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
    InteriorPointResult
        Full run with barrier weights and accepted primal steps.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("interior_point", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(_cost, [0], [-np.inf], [1])
        result = interior_point(
            problem,
            options=InteriorPointOptions(initial_mu=2.5),
            gradient_function=lambda scalar, x: -np.ones(1),
            hessian_function=lambda x, inequality, equality: np.zeros((1, 1)),
        )
        explain_steps(result)
        check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(result: InteriorPointResult) -> None:
    """Trace the decisions and check the recorded result."""
    for step in result.history[:2]:
        assert isinstance(step, InteriorPointIteration)
        print("Weight", step.mu, "Predicted minimum", 1 - step.mu, "Recorded", step.point)
    print("Bound residual", result.point[0] - 1, "Cost above zero", 1 - result.point[0])


def check_solution(result: InteriorPointResult) -> None:
    """Compare the full run with the reference solution."""
    print(result.status.value, result.point, "Cost", result.objective_value)
    print("Iterations", result.n_iterations, "Objective evaluations", result.counts.objective)


def plot_run(
    result: InteriorPointResult,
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

    method = "Primal-dual interior point"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        record(
            "constraints",
            plots.plot_constraint_optimization_progress(
                result, optimization_method=method, animate=None if animate else False
            ),
        )
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        with plt.rc_context(figure_style(font_size=14)):
            figure = plt.figure(figsize=(11.5, 7.5), layout="none")
            first, second = result.history[:2]
            assert isinstance(first, InteriorPointIteration)
            assert isinstance(second, InteriorPointIteration)
            _draw(figure, first, second)
        record("decision", figure)


def _draw(figure: Figure, first: InteriorPointIteration, second: InteriorPointIteration) -> None:
    """Locate two accepted designs on the barrier curves that produced them."""
    ink, gray = "#12283d", "#40566e"
    blue, purple = darker_color(TOL_BRIGHT["blue"], 0.82), TOL_BRIGHT["purple"]
    green = darker_color(GOOD_COLOR)
    figure.suptitle(
        "A smaller barrier weight moves the minimum toward the bound",
        fontsize=21,
        color=ink,
        y=0.965,
    )
    figure.text(
        0.5,
        0.865,
        r"Minimize $f(x)=1-x$ for $x\leq 1$.   The solid curves show the barrier objective "
        r"$f(x)-\mu\,\ln(1-x)$ for $x<1$.",
        ha="center",
        color=gray,
        fontsize=15,
    )
    axes = figure.add_axes((0.105, 0.235, 0.85, 0.57))
    axes.set(
        xlim=(-0.025, 1.12),
        ylim=(-0.05, 1.31),
        xticks=[0, 0.25, 0.5, 0.75, 0.9, 1],
        yticks=[0, 0.25, 0.5, 0.75, 1, 1.25],
        xlabel="Design $x$",
        ylabel="Objective value",
    )
    axes.spines[:].set_visible(False)
    axes.xaxis.label.set_color(ink)
    axes.yaxis.label.set_color(ink)
    axes.yaxis.labelpad = 10
    axes.grid(False)
    axes.yaxis.grid(True, color="#d6e0e9", lw=0.9, alpha=1)
    axes.tick_params(length=0, colors=gray)
    axes.axvspan(1, 1.12, color="#edf1f5")
    axes.axvline(1, color=ink, lw=1.8)
    axes.text(1.055, 0.82, "Outside the bound", color=gray, rotation=90, va="center", ha="center")

    axes.plot([0, 1], [1, 0], color=gray, ls="--", lw=2)
    axes.annotate(
        "Original cost $1-x$",
        xy=(0.36, 0.64),
        xytext=(0.20, 0.38),
        ha="center",
        color=gray,
        arrowprops={"arrowstyle": "-", "color": gray, "shrinkB": 4},
    )
    # Geometric spacing resolves the sharp rise next to the bound.
    gap = np.geomspace(1, 1e-7, 1200)
    for step, color, marker, label in (
        (first, blue, "o", (0.50, 1.12)),
        (second, purple, "D", (0.735, 0.63)),
    ):
        x = float(step.point[0])
        value = step.objective_value - step.mu * np.log(1 - x)
        axes.plot(1 - gap, gap - step.mu * np.log(gap), color=color, lw=2.8)
        axes.plot([x, x], [0, value], ls=":", lw=1.6, color=color, alpha=0.8)
        axes.plot(x, value, marker=marker, ms=13, color=color, mec="white", mew=1.6, zorder=5)
        axes.annotate(
            rf"Step {step.iteration} with $\mu={step.mu:.2f}$" + "\n" + rf"Minimum at $x={x:.2f}$",
            xy=(x, value),
            xytext=label,
            ha="center",
            va="center",
            color=color,
            linespacing=1.3,
            arrowprops={"arrowstyle": "-", "color": color, "shrinkB": 8, "lw": 1.3},
        )

    axes.plot(0, 1, "o", color=ink, ms=10, mec="white", mew=1.5, zorder=5)
    axes.text(0.01, 1.095, "Start at $x=0$", color=ink)
    axes.plot(1, 0, "*", color=green, ms=19, mec="white", mew=1.5, zorder=5)
    axes.annotate(
        "Original minimum at $x=1$",
        xy=(1, 0),
        xytext=(0.73, 0.06),
        color=green,
        ha="center",
        arrowprops={"arrowstyle": "-", "color": green, "shrinkB": 8},
    )
    figure.text(
        0.5,
        0.065,
        r"At each barrier minimum, the slope $-1+\mu/(1-x)$ is zero."
        "\n" + rf"The gap $1-x$ equals the barrier weight $\mu$ here. "
        f"It falls from {1 - first.point[0]:.2f} "
        rf"to {1 - second.point[0]:.2f} in the second step.",
        color=ink,
        ha="center",
        fontsize=15,
        linespacing=1.4,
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
