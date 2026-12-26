# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how trust-region sequential quadratic programming (SQP) splits a step.

Run ``python examples/simple_examples/trust_region_sqp.py`` from ``designoptpy``.
Minimize ``f(x, y) = (x - 6)^2 + y^2`` subject to ``y = 3``. The start
(0, 0) violates the equality. The first trust radius is 5.

The normal step (0, 3) removes the violation. This step alone would raise
the cost from 36 to 45. The tangential step keeps y fixed and reduces the
cost. These steps are perpendicular. The remaining length along the line
is ``sqrt(5^2 - 3^2) = 4``. The solver tests their sum as one trial.
It accepts (4, 3) with cost 13. The next trial reaches (6, 3) with cost 9.
For nonlinear constraints the tangent preserves only linearized feasibility.
See :mod:`designoptpy.point.methods.trust_region_sqp` for the method.

The script saves console output and a figure in ``RESULTS/trust_region_sqp/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the first trial in Python from ``designoptpy``::

    from examples.simple_examples.trust_region_sqp import run
    result = run(results_folder=None, keep_figures=True)
    first = result.history[0]
    print(first.normal_step, first.tangential_step, first.radius)
    print(first.point, first.objective_value, first.reduction_ratio)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.point import (
    LinearConstraints,
    OptimizationProblem,
    TrustRegionSqpIteration,
    TrustRegionSqpOptions,
    TrustRegionSqpResult,
    trust_region_sqp,
)


def _cost(points: FloatArray) -> FloatArray:
    """Return the squared distance to (6, 0) for each row."""
    values: FloatArray = (points[:, 0] - 6) ** 2 + points[:, 1] ** 2
    return values


def _draw(figure: Figure, first: TrustRegionSqpIteration, result: TrustRegionSqpResult) -> None:
    """Show the two perpendicular components and the single accepted trial."""
    assert first.linearization is not None
    start = first.linearization.point
    turn = start + first.normal_step
    trial = first.point
    ink, gray = "#12283d", "#42566e"
    blue, purple, green = "#185896", "#813780", "#00634c"
    figure.suptitle(
        "Two perpendicular steps share one trust radius", y=0.965, fontsize=23, color=ink
    )
    figure.text(
        0.5,
        0.852,
        r"Minimize $f(x,y)=(x-6)^2+y^2$ subject to $y=3$.  The shaded disk has trust radius 5.",
        ha="center",
        color=gray,
        fontsize=16,
    )

    axes = figure.add_axes((0.07, 0.14, 0.53, 0.645))
    axes.set(
        xlim=(-2, 7.15),
        ylim=(-1.05, 5.7),
        aspect="equal",
        xlabel="$x$",
        ylabel="$y$",
        xticks=[0, 2, 4, 6],
        yticks=[0, 1, 2, 3, 4, 5],
    )
    axes.grid(False)
    axes.spines[:].set_visible(False)
    axes.xaxis.label.set_color(ink)
    axes.yaxis.label.set_color(ink)
    axes.tick_params(length=0, colors=gray)
    axes.add_patch(Circle((start[0], start[1]), first.radius, fc="#eaf2f8", ec="#6b849c", lw=1.6))
    axes.axhline(turn[1], color=ink, lw=1.7)
    axes.text(-1.85, 3.27, "$y=3$", color=ink)
    axes.plot([0.29, 0.29, 0], [3, 2.71, 2.71], color=gray, lw=1.4)
    for origin, end, color in ((start, turn, blue), (turn, trial, purple), (start, trial, green)):
        axes.annotate(
            "",
            xy=(end[0], end[1]),
            xytext=(origin[0], origin[1]),
            arrowprops={
                "arrowstyle": "-|>",
                "lw": 3.4,
                "color": color,
                "shrinkA": 6,
                "shrinkB": 15,
                "mutation_scale": 16,
            },
            zorder=4,
        )
    axes.text(-0.25, 1.5, "Normal\n3 units", color=blue, ha="right", va="center", linespacing=1.3)
    axes.text(2, 3.3, "Tangent  4 units", color=purple, ha="center")
    axes.text(
        2.2,
        1.15,
        "Trial  5 units",
        color=green,
        ha="center",
        va="center",
        rotation=np.degrees(np.arctan2(trial[1] - start[1], trial[0] - start[0])),
    )
    axes.plot(*start, "o", ms=12, mec="white", mew=1.6, color=ink, zorder=5)
    axes.plot(*turn, "o", ms=11, mec=blue, mew=2, mfc="white", zorder=5)
    axes.plot(*trial, "D", ms=12, mec="white", mew=1.6, color=green, zorder=5)
    axes.plot(*result.point, "*", ms=22, mec="white", mew=1.2, color=ink, zorder=5)
    axes.text(0, -0.6, "Start  (0, 0)", ha="center", color=ink)
    axes.annotate(
        "First trial\n(4, 3)",
        xy=(trial[0], trial[1]),
        xytext=(4.45, 4.35),
        arrowprops={"arrowstyle": "-", "color": green, "shrinkB": 11},
        ha="center",
        color=green,
        linespacing=1.3,
    )
    axes.text(6, 2.52, "Minimum\n(6, 3)", ha="center", va="top", linespacing=1.3, color=ink)

    for y, color, heading, explanation in (
        (
            0.735,
            blue,
            "1   Reach the line",
            "The normal step raises $y$ from 0 to 3.\nAlone, it would raise the cost to 45.",
        ),
        (
            0.515,
            purple,
            "2   Move along the line",
            "Moving right reduces cost at $y=3$.\n"
            r"The radius leaves $\sqrt{5^2-3^2}=4$ units.",
        ),
        (
            0.295,
            green,
            "3   Test the sum",
            "The solver tests only the sum, at $(4,3)$.\n"
            "The cost falls from 36 to 13. The next\ntrial reaches the minimum cost of 9.",
        ),
    ):
        figure.text(0.653, y, heading, color=color, fontsize=17)
        figure.text(
            0.653, y - 0.032, explanation, color=ink, va="top", linespacing=1.45, fontsize=14
        )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> TrustRegionSqpResult:
    """Solve the constrained quadratic and illustrate its first trust-region trial.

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
    TrustRegionSqpResult
        The constrained minimum with both steps and the stationarity evidence.

    Raises
    ------
    ArithmeticError
        The trial components or the final minimum differ from the illustration.
    """
    equality = np.array([[0.0, 1.0]])
    problem = OptimizationProblem.from_bounds(
        _cost,
        [0, 0],
        [-np.inf, -np.inf],
        [np.inf, np.inf],
        linear_constraints=LinearConstraints(
            2, equality_matrix=equality, equality_rhs=np.array([3.0])
        ),
    )
    result = trust_region_sqp(
        problem,
        options=TrustRegionSqpOptions(initial_radius=5),
        gradient_function=lambda scalar, x: 2 * (x - [6, 0]),
        jacobian_function=lambda problem, x: (np.empty((0, 2)), equality),
        hessian_function=lambda x, inequality, equality: 2 * np.eye(2),
    )
    if not (
        result.success
        and len(result.history) == 2
        and np.allclose(result.point, [6, 3])
        and np.isclose(result.objective_value, 9)
    ):
        raise ArithmeticError("The second trial must reach the minimum at (6, 3).")
    first = result.history[0]
    if not (
        isinstance(first, TrustRegionSqpIteration)
        and first.linearization is not None
        and np.allclose(first.linearization.point, [0, 0])
        and np.allclose(first.scale, 1)
        and np.isclose(first.step_fraction, 1)
        and np.allclose(first.normal_step, [0, 3])
        and np.allclose(first.tangential_step, [4, 0])
        and np.isclose(np.linalg.norm(first.normal_step + first.tangential_step), first.radius)
        and first.accepted
        and np.allclose(first.point, [4, 3])
        and np.isclose(first.objective_value, 13)
    ):
        raise ArithmeticError("The first trial must form a 3-4-5 triangle and reach (4, 3).")

    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("trust_region_sqp", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(f"Start {first.linearization.point} has cost {result.initial_objective_value:g}.")
            print(f"The normal step {first.normal_step} reaches the line y = 3.")
            print(f"The tangential step {first.tangential_step} keeps y fixed.")
            print(f"Their sum uses the full radius of {first.radius:g}.")
            print(f"The first trial {first.point} has cost {first.objective_value:g}.")
            print(
                f"The next trial reaches the minimum at {result.point} "
                f"with cost {result.objective_value:g}."
            )
            if archive is not None or show_figures or keep_figures:
                style = figure_style(font_size=14)
                style["figure.constrained_layout.use"] = False
                with plt.ioff(), plt.rc_context(style):
                    figure = plt.figure(figsize=(12, 7), layout="none")
                    _draw(figure, first, result)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "trust_region_sqp.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect one trust-region SQP trial.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)
