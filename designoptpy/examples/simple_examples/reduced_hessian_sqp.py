# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how two slopes determine the curvature along a feasible line.

Run ``python examples/simple_examples/reduced_hessian_sqp.py`` from ``designoptpy``.
Reduced-Hessian sequential quadratic programming (SQP) minimizes
f(x, y) = x^2 / 2 + 2(y - 5)^2 subject to y = x / 2. The solver
chooses x as the independent coordinate. Every feasible step is Z times
the change in x, where Z = (1, 1/2). The reduced Hessian Z.T @ H @ Z
is the model curvature along that line, measured per unit change in x.

At (0, 0), the objective gradient is (0, -20). The slope along Z is -10.
The initial Hessian model H is the identity, so the reduced curvature
is 1 + (1/2)^2 = 1.25. The first model predicts a minimum at x = 10 / 1.25 = 8.
The model predicts a cost of 10 there, which is 24 below the actual cost.
The solver accepts (8, 4) because its cost falls from 50 to 34.

The slope at (8, 4) is 6. The secant update matches the slope change
over the step. The constraint is linear, so its gradient does not change.
The new reduced curvature is (6 - (-10)) / 8 = 2.
The second step reaches x = 8 - 6 / 2 = 5. Substitution gives
f(x, x / 2) = (x - 5)^2 + 25, which confirms the minimum.
See :mod:`designoptpy.point.methods.reduced_hessian_sqp` for the method.

The script saves console output and a figure in ``RESULTS/reduced_hessian_sqp/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the recorded slopes in a Python session from ``designoptpy``::

    from examples.simple_examples.reduced_hessian_sqp import run
    result = run(results_folder=None, keep_figures=True)
    for step in result.history:
        model = step.linearization
        print(model.point, model.objective_gradient @ [1, 0.5], step.point)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import GOOD_COLOR, darker_color
from designoptpy.point import (
    ConstrainedOptimizationResult,
    LinearConstraints,
    OptimizationProblem,
    ReducedHessianSqpIteration,
    reduced_hessian_sqp,
)


def _cost(points: FloatArray) -> FloatArray:
    """Return one quadratic cost per design."""
    x, y = points.T
    values: FloatArray = x**2 / 2 + 2 * (y - 5) ** 2
    return values


def _draw(
    figure: Figure,
    first: ReducedHessianSqpIteration,
    second: ReducedHessianSqpIteration,
    initial_slope: float,
    initial_curvature: float,
    curvature: float,
) -> None:
    """Connect the accepted designs to the two quadratic models along the line."""
    assert first.linearization is not None
    start, trial, minimum = first.linearization.point, first.point, second.point
    ink, gray = "#12283d", "#42566e"
    blue, green, purple = "#1f5a9a", darker_color(GOOD_COLOR), "#824487"
    halo = [withStroke(linewidth=4, foreground="white")]
    figure.suptitle(
        "The reduced Hessian captures curvature along the line", fontsize=23, color=ink, y=0.965
    )
    figure.text(
        0.5,
        0.86,
        r"Minimize $f(x,y)=x^2/2+2(y-5)^2$ along $y=x/2$.  "
        r"Each unit change in $x$ moves $y$ by half a unit.",
        ha="center",
        color=gray,
        fontsize=15,
    )
    plane = figure.add_axes((0.07, 0.268, 0.39, 0.434))
    profile = figure.add_axes((0.56, 0.268, 0.405, 0.434))
    for axes, title, caption in (
        (
            plane,
            "Two steps along the feasible line",
            "Each gray curve connects designs of equal cost.",
        ),
        (profile, "Cost along the line", r"At $x=8$ the first model is low by $34-10=24$."),
    ):
        axes.set_title(title, fontsize=18, color=ink, pad=34)
        axes.text(
            0.5,
            1.035,
            caption,
            transform=axes.transAxes,
            ha="center",
            va="bottom",
            color=gray,
            fontsize=14,
        )
        axes.spines[:].set_visible(False)
        axes.xaxis.label.set_color(ink)
        axes.yaxis.label.set_color(ink)
        axes.tick_params(length=0, colors=gray, pad=8)
        axes.set(xlabel="$x$", xlim=(-0.7, 10), xticks=[0, 2, 4, 5, 6, 8, 10])
        axes.grid(False)

    plane.set(ylabel="$y$", ylim=(-1.5, 6.5), yticks=[0, 2, 4, 6], aspect="equal")
    x, y = np.meshgrid(np.linspace(-0.7, 10, 250), np.linspace(-1.5, 6.5, 200))
    values = _cost(np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
    plane.contour(x, y, values, levels=[12, 25, 34, 50], colors="#aebbca", linewidths=1.3)
    plane.plot([-0.7, 10], [-0.35, 5], lw=1.7, ls="--", color=gray)
    plane.text(9.1, 5.2, "$y=x/2$", ha="center", color=gray, path_effects=halo)
    # Separate the arrows on either side of the line. The markers give the exact designs.
    for a, b, color, shift in (
        (start, trial, blue, (0.14, -0.28)),
        (trial, minimum, green, (-0.14, 0.28)),
    ):
        plane.annotate(
            "",
            xy=(b[0] + shift[0], b[1] + shift[1]),
            xytext=(a[0] + shift[0], a[1] + shift[1]),
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": 2.7,
                "mutation_scale": 17,
                "shrinkA": 7,
                "shrinkB": 7,
            },
        )
    for point, marker, label, color, anchor in (
        (start, "o", "Start  $(0,0)$", ink, (1.0, -0.75)),
        (trial, "s", "Step 1  $(8,4)$", blue, (8.35, 1.05)),
        (minimum, "D", "Step 2  $(5,2.5)$", green, (1.55, 4.65)),
    ):
        plane.plot(*point, marker, color=color, ms=12, mec="white", mew=1.5, zorder=4)
        plane.annotate(
            label,
            xy=(point[0], point[1]),
            xytext=anchor,
            ha="center",
            va="center",
            color=color,
            arrowprops=None
            if point is start
            else {"arrowstyle": "-", "color": color, "lw": 1.1, "shrinkA": 4, "shrinkB": 9},
        )

    profile.set(ylabel="Cost", ylim=(4, 56), yticks=[10, 20, 30, 40, 50])
    profile.grid(axis="y", color="#d6e0e9", lw=0.9, alpha=1)
    t = np.linspace(-0.5, 10, 300)
    cost0 = float(_cost(start[None, :])[0])
    model = cost0 + initial_slope * t + initial_curvature * t**2 / 2
    profile.plot(t, model, "--", lw=2.3, color=purple)
    profile.plot(t, _cost(np.column_stack((t, t / 2))), lw=2.6, color=ink)
    predicted = cost0 + initial_slope * trial[0] + initial_curvature * trial[0] ** 2 / 2
    profile.plot([trial[0], trial[0]], [predicted, first.objective_value], ":", lw=1.5, color=gray)
    for t0, cost, marker, label, color, offset in (
        (start[0], cost0, "o", "Start  50", ink, (42, -2)),
        (trial[0], first.objective_value, "s", "Actual  34", blue, (-52, 10)),
        (trial[0], predicted, "o", "Predicted  10", purple, (-51, -18)),
        (minimum[0], second.objective_value, "D", "Minimum  25", green, (-4, 18)),
    ):
        profile.plot(t0, cost, marker, color=color, ms=12, mec="white", mew=1.5, zorder=4)
        profile.annotate(
            label,
            xy=(t0, cost),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            color=color,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        )
    profile.plot([0.3, 1.2], [12.5, 12.5], "--", lw=2.3, color=purple)
    profile.text(1.45, 12.5, "First model", color=purple, va="center", path_effects=halo)
    profile.plot([2.9, 3.8], [48, 48], lw=2.6, color=ink)
    profile.text(4.05, 48, "Updated model = actual cost", color=ink, va="center", path_effects=halo)
    figure.text(
        0.265,
        0.063,
        "The initial Hessian model $H=I$ is the identity.\n"
        rf"Reduced curvature is $1^2+(1/2)^2={initial_curvature:g}$." + "\n"
        r"With slope $-10$, the first step gives $x=10/1.25=8$.",
        ha="center",
        color=ink,
        linespacing=1.45,
        fontsize=14,
    )
    figure.text(
        0.76,
        0.063,
        "At $x=8$, the slope along the line is $6$.\n"
        rf"The slope change gives curvature $(6-(-10))/8={curvature:g}$." + "\n"
        r"The second step gives $x=8-6/2=5$.",
        ha="center",
        color=ink,
        linespacing=1.45,
        fontsize=14,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ConstrainedOptimizationResult:
    """Recover the reduced curvature from the first two recorded slopes.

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
        Accepted designs, linearizations and stationarity evidence.

    Raises
    ------
    ArithmeticError
        The recorded steps or the final design differ from the illustration.
    """
    problem = OptimizationProblem.from_bounds(
        _cost,
        [0, 0],
        [-np.inf, -np.inf],
        [np.inf, np.inf],
        linear_constraints=LinearConstraints(
            2, equality_matrix=np.array([[1.0, -2.0]]), equality_rhs=np.zeros(1)
        ),
    )
    result = reduced_hessian_sqp(
        problem,
        gradient_function=lambda _, x: np.array([x[0], 4 * (x[1] - 5)]),
    )
    if not result.success or len(result.history) < 2 or not np.allclose(result.point, [5, 2.5]):
        raise ArithmeticError("The solve must reach the minimum at (5, 2.5).")
    first, second = result.history[:2]
    if not (
        isinstance(first, ReducedHessianSqpIteration)
        and first.linearization is not None
        and isinstance(second, ReducedHessianSqpIteration)
        and second.linearization is not None
        and np.array_equal(first.superbasic, [0])
        and np.array_equal(first.basic, [1])
        and np.allclose(first.point, [8, 4])
        and np.allclose(second.point, result.point)
        and first.step_length == second.step_length == 1.0
    ):
        raise ArithmeticError("The first two full steps must visit (8, 4) and (5, 2.5).")
    tangent = np.array([1.0, 0.5])
    slope0 = float(first.linearization.objective_gradient @ tangent)
    slope1 = float(second.linearization.objective_gradient @ tangent)
    initial_curvature = float(tangent @ tangent)
    curvature = float((slope1 - slope0) / (first.point[0] - first.linearization.point[0]))
    if not np.allclose([slope0, slope1, curvature], [-10, 6, 2]):
        raise ArithmeticError("The slopes must give a reduced curvature of 2.")

    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("reduced_hessian_sqp", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print("The constraint y = x / 2 leaves one free coordinate, x.")
            print(f"The initial slope is {slope0:g}. The model curvature is {initial_curvature:g}.")
            print(
                f"Step 1 reaches {first.point}, cost {first.objective_value:g}, slope {slope1:g}."
            )
            print(f"The change in slope per unit x gives the new curvature {curvature:g}.")
            print(f"Step 2 reaches the minimum {second.point}, cost {second.objective_value:g}.")
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=14)):
                    figure = plt.figure(figsize=(12.8, 8.6), layout="none")
                    _draw(figure, first, second, slope0, initial_curvature, curvature)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "reduced_hessian_sqp.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Learn curvature from two feasible slopes.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)
