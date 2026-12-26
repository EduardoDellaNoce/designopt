# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why two full interior-point steps stop short of an active bound.

Run ``python examples/simple_examples/interior_point.py`` from ``designoptpy``.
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

The script saves console output and a figure in ``RESULTS/interior_point/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect all the accepted gaps in a Python session from ``designoptpy``::

    from examples.simple_examples.interior_point import run
    result = run(results_folder=None, keep_figures=True)
    for step in result.history:
        print(step.mu, 1 - step.point[0], step.primal_step)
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
from designoptpy.core.plotting.figures import save_figure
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


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> InteriorPointResult:
    """Minimize a decreasing cost up to a bound and illustrate two log-barrier steps.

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
    InteriorPointResult
        Final design with the accepted steps and stationarity evidence.

    Raises
    ------
    ArithmeticError
        The first two steps or the final design differ from the illustration.
    """
    problem = OptimizationProblem.from_bounds(_cost, [0], [-np.inf], [1])
    result = interior_point(
        problem,
        options=InteriorPointOptions(initial_mu=2.5),
        gradient_function=lambda scalar, x: -np.ones(1),
        hessian_function=lambda x, inequality, equality: np.zeros((1, 1)),
    )
    if not (
        result.success
        and len(result.history) >= 2
        and 0 < 1 - result.point[0] <= 1e-6
        and all(step.point[0] < 1 for step in result.history)
    ):
        raise ArithmeticError("The solve must approach x = 1 from inside the bound.")
    first, second = result.history[:2]
    assert isinstance(first, InteriorPointIteration) and isinstance(second, InteriorPointIteration)
    for step, weight in ((first, 0.5), (second, 0.1)):
        gap = 1 - step.point[0]
        if not (
            np.isclose(step.mu, weight)
            and np.isclose(step.primal_step, 1)
            and np.isclose(step.objective_value, gap)
            and np.isclose(step.mu / gap, 1)
        ):
            raise ArithmeticError("Each full step must reach its barrier minimum.")

    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("interior_point", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print("Minimize 1 - x with x <= 1. The start is x = 0.")
            for step in (first, second):
                print(
                    f"Full step {step.iteration} with weight {step.mu:.2f} reaches "
                    f"x = {step.point[0]:.2f}. The gap is {1 - step.point[0]:.2f}."
                )
            print(f"The final gap to x = 1 is {1 - result.point[0]:.3g}.")
            if archive is not None or show_figures or keep_figures:
                style = figure_style(font_size=14)
                style["figure.constrained_layout.use"] = False
                with plt.ioff(), plt.rc_context(style):
                    figure = plt.figure(figsize=(11.5, 7.5))
                    _draw(figure, first, second)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "interior_point.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two interior-point steps.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)
