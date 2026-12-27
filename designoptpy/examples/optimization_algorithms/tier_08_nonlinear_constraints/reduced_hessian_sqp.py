# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how two slopes determine the curvature along a feasible line.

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

In decision.png compare the two curves at x = 8. Can you recover the next
step from the slopes in the first two linearizations of run().history?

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
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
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
        Complete run with reduced coordinates and linearizations.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("reduced_hessian_sqp", results_folder=Path(results_folder))
    ) as archive:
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


def explain_steps(result: ConstrainedOptimizationResult) -> None:
    """Trace the decisions and check the recorded result."""
    first, second = result.history[:2]
    assert isinstance(first, ReducedHessianSqpIteration) and first.linearization is not None
    assert isinstance(second, ReducedHessianSqpIteration) and second.linearization is not None
    tangent = np.array([1.0, 0.5])
    slope0 = float(first.linearization.objective_gradient @ tangent)
    slope1 = float(second.linearization.objective_gradient @ tangent)
    initial_curvature = float(tangent @ tangent)
    curvature = float((slope1 - slope0) / (first.point[0] - first.linearization.point[0]))
    print("Predicted first x", -slope0 / initial_curvature, "Recorded", first.point[0])
    print("Curvature from slopes", curvature)
    print("Predicted next x", first.point[0] - slope1 / curvature, "Recorded", second.point[0])
    x, y = result.point
    print("Equality residual", x - 2 * y, "Cost minus 25", _cost(result.point[None, :])[0] - 25)
    print("Distance to (5, 2.5)", np.linalg.norm(result.point - [5.0, 2.5]))


def check_solution(result: ConstrainedOptimizationResult) -> None:
    """Compare the full run with the reference solution."""
    print(result.status.value, result.point, "Cost", result.objective_value)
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

    method = "Reduced-Hessian sequential quadratic programming"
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
            figure = plt.figure(figsize=(12.8, 8.6), layout="none")
            first, second = result.history[:2]
            assert isinstance(first, ReducedHessianSqpIteration)
            assert isinstance(second, ReducedHessianSqpIteration)
            _draw(figure, first, second, -10.0, 1.25, 2.0)
        record("decision", figure)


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
