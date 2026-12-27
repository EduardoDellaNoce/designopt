# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare how two methods choose a first direction at the same feasible start.

Run ``python examples/simple_examples/feasible_directions.py`` from ``designoptpy``.
Both methods minimize -x1 - x2/2 from the origin. Raising either coordinate
improves the objective, but x2 must stay at or below 0.25. The slack is the
distance 0.25 from the start to this horizontal limit.

Zoutendijk omits the inequality from its direction search because the slack
exceeds its activity tolerance. The direction points up and right. The line
search halves the step length twice to stay feasible.

Topkis-Veinott uses the slack in the direction search. To obtain an improvement
margin b, it requires both ``b <= d1 + d2/2`` and ``b <= 0.25 - d2``. For d1 = 1,
the largest common margin occurs at d2 = -0.5. This direction points down and
right. The solver can take the full step and improve the objective more.

Both runs stop after one iteration so that the comparison uses the same start.
See :mod:`designoptpy.point.methods.feasible_directions` for the two linear programs.

The script saves output and a figure in ``RESULTS/feasible_directions/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the accepted steps in a Python session started in ``designoptpy``::

    from examples.simple_examples.feasible_directions import run
    topkis, zoutendijk = run(results_folder=None, keep_figures=True)
    for result in (topkis, zoutendijk):
        first = result.history[0]
        print(first.direction, first.step_size, first.point, first.objective_value)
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
    ConstrainedOptimizationResult,
    FeasibleDirectionsIteration,
    FeasibleDirectionsOptions,
    LinearConstraints,
    OptimizationProblem,
    feasible_directions,
)

_LIMIT = 0.25


def _draw(
    figure: Figure, topkis: FeasibleDirectionsIteration, zoutendijk: FeasibleDirectionsIteration
) -> None:
    """Draw solid steps to the accepted points and a dashed arrow for unused motion."""
    axes = figure.subplots()
    ink, gray = "#12283d", "#465b70"
    blue, purple = TOL_BRIGHT["blue"], TOL_BRIGHT["purple"]
    axes.set_title("A nearby constraint changes the search direction", fontsize=18, pad=38)
    axes.text(
        0.5,
        1.035,
        r"Minimize $-x_1 - x_2/2$ from the origin subject to $x_2 \leq 0.25$",
        transform=axes.transAxes,
        ha="center",
        color=gray,
        fontsize=13,
    )
    axes.set_aspect("equal")
    axes.set(xlim=(-0.7, 2), ylim=(-0.8, 1.2), xlabel=r"$x_1$", ylabel=r"$x_2$")
    axes.set_xticks([0, 0.5, 1, 1.5])
    axes.set_yticks([-0.5, 0, 0.5, 1])
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)
    axes.axhspan(-0.8, _LIMIT, color="#edf5f0")
    axes.plot([-0.22, 0], [0, 0], color=gray, linewidth=1)
    axes.axhline(_LIMIT, color=gray, linewidth=1.5)
    axes.text(1.93, _LIMIT + 0.045, r"Feasible at or below $x_2 = 0.25$", ha="right", color=gray)
    axes.annotate(
        "",
        xy=(-0.18, _LIMIT),
        xytext=(-0.18, 0),
        arrowprops={"arrowstyle": "<->", "color": gray, "lw": 1.5},
    )
    axes.text(-0.24, _LIMIT / 2, f"Slack {_LIMIT:g}", ha="right", va="center", color=gray)

    axes.text(
        -0.6,
        0.98,
        "Zoutendijk omits the limit when choosing $d$\n"
        rf"because the slack exceeds $\varepsilon = {zoutendijk.epsilon:g}$.",
        va="top",
        color=ink,
        linespacing=1.55,
    )
    axes.text(
        -0.6,
        -0.52,
        "Topkis-Veinott uses the slack to choose $d$\nand turns toward the feasible interior.",
        va="top",
        color=ink,
        linespacing=1.5,
    )

    for step, color in ((zoutendijk, purple), (topkis, blue)):
        # The origin makes the direction tip d and the accepted design alpha*d.
        x, y = step.point
        axes.annotate(
            "",
            xy=(x, y),
            xytext=(0, 0),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 3, "shrinkB": 6},
        )
        if step.step_size < 1:
            head = step.point + 0.94 * (step.direction - step.point)
            axes.plot(*np.column_stack((step.point, head)), "--", color=color, lw=2.5)
            axes.annotate(
                "",
                xy=(step.direction[0], step.direction[1]),
                xytext=(head[0], head[1]),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": color,
                    "lw": 2.5,
                    "shrinkA": 0,
                    "shrinkB": 0,
                    "mutation_scale": 18,
                },
            )
        axes.plot(x, y, "o", ms=11, color=color, markeredgecolor="white", zorder=4)
    axes.plot(0, 0, "o", ms=10, color=ink, markeredgecolor="white", zorder=4)
    axes.text(0, -0.085, "Start", ha="center", va="top", color=ink)
    axes.text(
        zoutendijk.direction[0] + 0.05,
        zoutendijk.direction[1],
        "Zoutendijk direction\n"
        + rf"$d = ({zoutendijk.direction[0]:g}, {zoutendijk.direction[1]:g})$",
        va="center",
        color=purple,
        linespacing=1.5,
    )
    axes.text(
        zoutendijk.point[0] + 0.08,
        zoutendijk.point[1] - 0.055,
        rf"Accepted after two halvings   $\alpha = {zoutendijk.step_size:g}$"
        + "\n"
        + f"Objective decrease  {-zoutendijk.objective_value:g}",
        linespacing=1.45,
        va="top",
        color=purple,
    )
    axes.text(
        topkis.point[0] + 0.06,
        topkis.point[1],
        "Topkis-Veinott direction\n"
        + rf"$d = ({topkis.direction[0]:g}, {topkis.direction[1]:g})$"
        + "\n"
        + rf"Full step accepted   $\alpha = {topkis.step_size:g}$"
        + "\n"
        + f"Objective decrease  {-topkis.objective_value:g}",
        va="center",
        color="#305f90",
        linespacing=1.5,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> tuple[ConstrainedOptimizationResult, ConstrainedOptimizationResult]:
    """Compare one Topkis-Veinott step with one Zoutendijk step.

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
    tuple of ConstrainedOptimizationResult
        Topkis-Veinott and Zoutendijk results in that order.

    Raises
    ------
    ArithmeticError
        A step misses its expected endpoint or violates the inequality.
    """
    gradient = np.array([-1.0, -0.5])
    row = np.array([[0.0, 1.0]])
    problem = OptimizationProblem.from_bounds(
        lambda points: points @ gradient,
        [0, 0],
        [-3, -3],
        [3, 3],
        linear_constraints=LinearConstraints(2, row, np.array([_LIMIT])),
    )
    topkis, zoutendijk = (
        feasible_directions(
            problem,
            options=options,
            gradient_function=lambda _, point: gradient,
            jacobian_function=lambda _, point: (row, np.empty((0, 2))),
        )
        for options in (
            FeasibleDirectionsOptions(max_iterations=1),
            FeasibleDirectionsOptions(variant="zoutendijk", max_iterations=1),
        )
    )
    first, second = topkis.history[0], zoutendijk.history[0]
    assert isinstance(first, FeasibleDirectionsIteration)
    assert isinstance(second, FeasibleDirectionsIteration)
    if not (
        topkis.feasible
        and zoutendijk.feasible
        and np.allclose(first.point, [1, -0.5])
        and np.allclose(second.point, [_LIMIT, _LIMIT])
        and first.step_size == 1
        and second.step_size == 0.25
    ):
        raise ArithmeticError("Expected a full inward step and a shorter step to the limit.")

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("feasible_directions", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(f"Both searches start at the origin with slack {_LIMIT:g}.")
        for name, step in (("Topkis-Veinott", first), ("Zoutendijk", second)):
            print(
                f"{name} selects direction {step.direction} and step length {step.step_size:g}. "
                f"It reaches {step.point} and lowers the objective by {-step.objective_value:g}."
            )
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(9.6, 7.5))
                try:
                    _draw(figure, first, second)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "feasible_directions.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return topkis, zoutendijk


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two feasible directions.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
