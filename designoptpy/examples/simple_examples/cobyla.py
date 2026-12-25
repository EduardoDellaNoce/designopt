# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how constrained optimization by linear approximations (COBYLA) chooses a trial.

Run ``python examples/simple_examples/cobyla.py`` from ``designoptpy``.
Minimize y subject to x <= 2 in a square with sides from 0 to 10.
The objective and constraint are affine, so the interpolation models are exact.
The initial design (5, 5) violates the constraint by 3. The other two initial
samples are (10, 5) and (5, 10). Neither improves the merit.

The trust region is a disk of radius 5 about the initial design.
The smallest possible violation in the disk is zero. Every point in its
shaded cap attains this value. Among those points, COBYLA selects the one
with the lowest y. Moving at least 3 units left leaves at most 4 units
of downward movement. The two legs in the figure explain one trial.
The solver evaluates only their combined displacement.

The example stops after that trial. The accepted point minimizes y in the
cap. The full square allows a lower value at (2, 0). See
:mod:`designoptpy.point.methods.cobyla` for the algorithm.

The script saves console output and a figure in ``RESULTS/cobyla/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the accepted point and the updated simplex from ``designoptpy``::

    from examples.simple_examples.cobyla import run
    result = run(results_folder=None, keep_figures=True)
    step = result.history[0]
    print(step.point, step.radius, step.simplex)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.patheffects import withStroke

from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import GOOD_COLOR, darker_color
from designoptpy.point import (
    CobylaIteration,
    CobylaOptions,
    ConstrainedOptimizationResult,
    LinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
    cobyla,
)


def _draw(figure: Figure, result: ConstrainedOptimizationResult, step: CobylaIteration) -> None:
    """Show the two coordinate changes of the single accepted trust step."""
    center = result.initial_point
    x0, y0 = center
    x, y = step.point
    radius = step.radius
    ink, gray = "#12283d", "#475e72"
    blue, purple, green = "#205d94", "#902563", darker_color(GOOD_COLOR)
    halo = [withStroke(linewidth=4, foreground="white")]

    figure.suptitle("How COBYLA chooses a step in two stages", fontsize=22, color=ink, y=0.965)
    figure.text(
        0.5,
        0.86,
        "Minimize the cost $y$ subject to $x \\leq 2$ within a trust region of radius 5.",
        ha="center",
        color=gray,
        fontsize=15,
    )
    axes = figure.add_axes((0.055, 0.11, 0.46, 0.695))
    axes.set(
        xlim=(-0.5, 10.5),
        ylim=(-0.5, 10.5),
        aspect="equal",
        xticks=[0, x, x0, 10],
        yticks=[0, y, y0, 10],
        xlabel="$x$",
        ylabel="$y$",
    )
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0, colors=gray)
    axes.grid(False)

    # The cap contains every possible outcome of the feasibility stage.
    horizontal = np.linspace(x0 - radius, x, 301)
    half_height = np.sqrt(radius**2 - (horizontal - x0) ** 2)
    axes.fill_between(
        horizontal,
        y0 - half_height,
        y0 + half_height,
        facecolor="#e1f3eb",
        edgecolor="#488165",
        hatch="///",
        lw=0,
    )
    axes.add_patch(Circle((x0, y0), radius, fill=False, lw=2, edgecolor=gray))
    axes.plot([x, x], [0, 10], "--", color=blue, lw=1.6)
    axes.plot([0, x], [y, y], ":", color=gray, lw=1.5)
    axes.text(5.2, 8.15, "Trust region", color=gray, ha="center", fontsize=14)
    axes.text(x - 0.25, 9.6, f"$x={x:.0f}$", color=blue, va="center", ha="right")

    for start, end, color, gap in (
        ((x0, y0), (x, y0), blue, 4),
        ((x, y0), (x, y), purple, 9),
    ):
        axes.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": 2.5,
                "mutation_scale": 19,
                "shrinkA": 0,
                "shrinkB": gap,
            },
        )
    axes.text((x0 + x) / 2, y0 + 0.28, f"{x0 - x:.0f} left", ha="center", color=blue)
    axes.text(x + 0.34, y0 - 0.62, f"{y0 - y:.0f} down", va="center", color=purple)
    axes.plot([x, x0], [y, y0], color=ink, lw=1.8, ls=(0, (5, 3)))
    axes.text(
        4.30,
        1.90,
        f"Step length {radius:.0f}",
        fontsize=14,
        color=ink,
        rotation=np.degrees(np.arctan2(y0 - y, x0 - x)),
        ha="center",
    )
    axes.plot(x0, y0, "o", ms=11, color=blue, mec="white", mew=1.4, zorder=5)
    axes.text(x0 + 0.43, y0 + 0.15, f"Start $({x0:.0f}, {y0:.0f})$", va="center", color=blue)
    axes.plot(x, y, "D", ms=12, color=green, mec="white", mew=1.5, zorder=5)
    axes.text(
        x + 0.55,
        y + 0.05,
        f"Accepted $({x:.0f}, {y:.0f})$",
        va="center",
        color=green,
        path_effects=halo,
    )

    figure.text(0.54, 0.70, "1. Minimize violation", color=blue, fontsize=17)
    figure.text(
        0.54,
        0.665,
        "At the start, $x$ exceeds its limit by 3.\n"
        "Moving left by at least 3 reaches the striped\n"
        "region. Every point there satisfies the limit.",
        color=ink,
        fontsize=14,
        va="top",
        linespacing=1.45,
    )
    figure.text(0.54, 0.43, "2. Minimize cost at zero violation", color=purple, fontsize=17)
    figure.text(
        0.54,
        0.395,
        "Going farther left leaves less room to descend.\n"
        "At $x=2$, the drop is 4 since $3^2+4^2=5^2$.",
        color=ink,
        fontsize=14,
        va="top",
        linespacing=1.45,
    )
    figure.text(
        0.54,
        0.255,
        "The arrows describe one trial. COBYLA evaluates\n"
        f"only the endpoint, where $y = {step.objective_value:.0f}$.",
        linespacing=1.6,
        color=ink,
        va="top",
        fontsize=14,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ConstrainedOptimizationResult:
    """Take one COBYLA step from an infeasible center.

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
    ConstrainedOptimizationResult
        The accepted design, its observed constraint and the updated simplex.

    Raises
    ------
    ArithmeticError
        The trust step or its recorded values differ from the illustration.
    """
    constraint = LinearConstraints(
        dimension=2, inequality_matrix=np.array([[1.0, 0.0]]), inequality_rhs=np.array([2.0])
    )
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 1], [5, 5], [0, 0], [10, 10], linear_constraints=constraint
    )
    options = CobylaOptions(initial_radius=5, max_iterations=1, retain_simplex=True)
    result = cobyla(problem, options=options)
    if result.status != OptimizationStatus.MAX_ITERATIONS or result.n_iterations != 1:
        raise ArithmeticError("The solve must stop at the one-step limit.")
    step = result.history[0]
    if not (
        isinstance(step, CobylaIteration)
        and step.step_type == "trust"
        and step.accepted
        and step.simplex is not None
        and np.allclose(step.simplex[np.argsort(step.simplex[:, 0])], [[2, 1], [5, 10], [10, 5]])
        and np.allclose(step.point, [2, 1])
        and np.isclose(np.linalg.norm(step.point - result.initial_point), step.radius)
        and np.isclose(step.objective_value, 1)
        and np.allclose(step.constraints.inequality, 0)
        and result.feasible
    ):
        raise ArithmeticError("The accepted trial must be the lowest point of the feasible cap.")

    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("cobyla", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(f"Start at {result.initial_point} with trust radius {step.radius:g}.")
            print(f"Accepted {step.point} with cost {step.objective_value:g}.")
            print(f"Constraint residual {step.constraints.inequality[0, 0]:g}.")
            print("The one-step limit ends the run before convergence.")
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=14)):
                    figure = plt.figure(figsize=(11.5, 6.5), layout="none")
                    _draw(figure, result, step)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "cobyla.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect one two-stage COBYLA step.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)
