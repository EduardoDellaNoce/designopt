# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why LINCOA can sample outside a linear constraint and step along its boundary.

Run ``python examples/simple_examples/lincoa.py`` from ``designoptpy``.
Linearly constrained optimization by quadratic approximation (LINCOA)
fits a model to the cost at five initial designs in this example.
The cost is ``2(x - 1)^2 + 2y^2``. The linear constraint is ``x + y <= 0``.

The samples one unit to either side of the start determine the curvature
along each axis. Along x, the second difference is 8 - 2(2) + 0 = 4.
Along y, it is 4 - 2(2) + 4 = 4. Both calculations use an infeasible
sample. The cost must be defined there. The first model sets the unknown
mixed derivative to zero. This reproduces the cost exactly here.

At the start, moving toward the cheapest sample violates the constraint.
The active constraint restricts the search to directions along the boundary.
On that line, y = -x and the cost is ``4(x - 0.5)^2 + 1``. The first
trust step reaches its minimum within the trust radius. Each cost contour
is a circle around (1, 0). The smallest circle that touches the feasible
region gives the solution. See :mod:`designoptpy.point.methods.lincoa`.

The script saves console output and a figure in ``RESULTS/lincoa/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the samples and first trial in Python from ``designoptpy``::

    from examples.simple_examples.lincoa import run
    result = run(results_folder=None, keep_figures=True)
    first = result.history[0]
    print(first.interpolation_points, first.interpolation_values)
    print(first.model_center, first.trial_point, first.active_set_changes)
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

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, darker_color
from designoptpy.point import (
    ConstrainedOptimizationResult,
    LincoaIteration,
    LincoaOptions,
    LinearConstraints,
    OptimizationProblem,
    lincoa,
)


def _cost(points: FloatArray) -> FloatArray:
    """Return twice the squared distance to the unconstrained minimum."""
    x, y = points.T
    cost: FloatArray = 2 * (x - 1) ** 2 + 2 * y**2
    return cost


def _draw(figure: Figure, first: LincoaIteration, limit: LinearConstraints) -> None:
    """Show the initial sample costs and enlarge the region of the first step."""
    points, values = first.interpolation_points, first.interpolation_values
    assert points is not None and values is not None
    center, trial = first.model_center, first.trial_point
    assert trial is not None
    feasible = limit.evaluate(points).feasible()
    target = points[values.argmin()]
    initial = values[np.all(points == center, axis=1)][0]

    ink, gray = "#12283d", "#42566e"
    blue, red, green = "#205d94", darker_color(BAD_COLOR), darker_color(GOOD_COLOR)
    halo = [withStroke(linewidth=2.5, foreground="white")]
    shaded_halo = [withStroke(linewidth=2.5, foreground="#e1f1eb")]
    figure.suptitle(
        "LINCOA samples across the constraint and steps along it", y=0.97, fontsize=22, color=ink
    )
    figure.text(
        0.5,
        0.875,
        r"Minimize $f = 2(x-1)^2 + 2y^2$ subject to $x+y \leq 0$.  The shaded side is feasible.",
        ha="center",
        color=gray,
        fontsize=16,
    )
    samples = figure.add_axes((0.075, 0.22, 0.39, 0.54))
    step = figure.add_axes((0.565, 0.22, 0.39, 0.54))
    for axes, title, left, right, ticks in (
        (samples, "Fit a model to five samples", -1.35, 1.35, [-1, 0, 1]),
        (step, "The model guides the first step", -0.32, 1.38, [0, 0.5, 1]),
    ):
        axes.set_title(title, fontsize=17, pad=12, color=ink)
        axes.set(
            xlim=(left, right),
            ylim=(-right, -left),
            xticks=ticks,
            yticks=[-t for t in ticks],
            xlabel="$x$",
            ylabel="$y$",
            aspect="equal",
        )
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0, colors=gray)
        axes.yaxis.labelpad = 10
        axes.grid(False)
        axes.fill([left, left, right], [-right, -left, -right], color="#e1f1eb", lw=0)
        axes.plot([left, right], [-left, -right], color=ink, linewidth=1.9)
        axes.annotate(
            "$x+y=0$",
            xy=(0.93, 0.07),
            xytext=(0.75, 0.055),
            xycoords="axes fraction",
            textcoords="axes fraction",
            color=ink,
            ha="center",
            va="center",
            path_effects=shaded_halo,
            arrowprops={"arrowstyle": "-", "color": ink},
        )

    for x, y in points:
        if np.allclose([x, y], center):
            continue
        samples.plot([center[0], x], [center[1], y], "--", lw=1.5, color="#708196")
    for (x, y), value, inside in zip(points, values, feasible, strict=True):
        color = blue if inside else red
        samples.plot(
            x,
            y,
            "o" if inside else "X",
            color=color,
            ms=13 if inside else 15,
            mec="white",
            mew=1.4,
            zorder=5,
        )
        samples.annotate(
            f"Cost {value:.0f}",
            xy=(x, y),
            xytext=(0 if x else 16, 12 if y == 0 else 0),
            textcoords="offset points",
            ha="center" if x != 0 else "left",
            va="bottom" if y == 0 else "center",
            color=color,
            path_effects=shaded_halo if x < 0 or y < 0 else halo,
        )

    # The cost contour through the accepted trial is tangent to the boundary.
    radius = float(np.linalg.norm(target - trial))
    step.add_patch(
        Circle(
            (target[0], target[1]),
            radius,
            fill=False,
            lw=1.8,
            edgecolor=gray,
        )
    )
    step.plot(*target, "X", color=red, ms=15, mec="white", mew=1.4, zorder=5)
    step.text(
        1, 0.14, f"Infeasible, cost {values.min():.0f}", color=red, ha="center", path_effects=halo
    )
    step.plot(*center, "o", color=blue, ms=13, mec="white", mew=1.4, zorder=5)
    step.annotate(
        "",
        xy=(trial[0], trial[1]),
        xytext=(center[0], center[1]),
        arrowprops={
            "arrowstyle": "-|>",
            "color": green,
            "lw": 3.2,
            "shrinkA": 7,
            "shrinkB": 12,
            "mutation_scale": 14,
            "path_effects": [withStroke(linewidth=5.0, foreground="white")],
        },
        zorder=4,
    )
    step.plot(*trial, "D", color=green, mec="white", mew=1.5, ms=13, zorder=5)
    step.text(
        -0.2, -0.17, f"Start\nCost {initial:.0f}", color=blue, va="top", ha="left", linespacing=1.25
    )
    step.text(
        0.39,
        -0.61,
        f"Feasible minimum\nCost {first.objective_value:.0f}",
        color=green,
        va="top",
        ha="right",
        linespacing=1.25,
    )
    step.annotate(
        f"Model cost {first.objective_value:.0f}",
        xy=(target[0], target[1] - radius),
        xytext=(1, -0.43),
        ha="center",
        color=gray,
        arrowprops={"arrowstyle": "-", "color": gray, "shrinkB": 4},
    )
    figure.text(
        0.27,
        0.055,
        "Curvature along $x$ is $8-2(2)+0=4$.\nThe 0 comes from the infeasible sample at $(1,0)$.",
        ha="center",
        color=ink,
        fontsize=14,
        linespacing=1.35,
    )
    figure.text(
        0.76,
        0.055,
        "The model equals $f$. Its minimizer $(1,0)$ is infeasible.\n"
        "The step follows the line to the lowest feasible cost.",
        ha="center",
        color=ink,
        fontsize=14,
        linespacing=1.35,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ConstrainedOptimizationResult:
    """Compare initial samples with the first feasible LINCOA step.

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
        The constrained minimum and the recorded models of the solve.

    Raises
    ------
    ArithmeticError
        The initial samples, first step or result differ from the illustration.
    """
    limit = LinearConstraints(2, np.array([[1.0, 1.0]]), np.zeros(1))
    problem = OptimizationProblem.from_bounds(
        _cost, [0, 0], [-2, -2], [2, 2], linear_constraints=limit
    )
    result = lincoa(problem, options=LincoaOptions(retain_model=True))
    if not result.success or not result.history or not np.allclose(result.point, [0.5, -0.5]):
        raise ArithmeticError("The solve must reach the minimum at (0.5, -0.5).")
    first = result.history[0]
    assert isinstance(first, LincoaIteration)
    points, values = first.interpolation_points, first.interpolation_values
    assert points is not None and values is not None and first.model_hessian is not None
    if not (
        np.allclose(first.model_center, [0, 0])
        and np.allclose(np.sort(values), [0, 2, 4, 4, 8])
        and np.allclose(points[values.argmin()], [1, 0])
        and np.count_nonzero(~limit.evaluate(points).feasible()) == 2
        and np.allclose(first.model_hessian, 4 * np.eye(2))
    ):
        raise ArithmeticError("Two infeasible samples must help determine the model curvature.")
    if not (
        first.step_kind == "trust-region"
        and first.active_set_changes == 1
        and first.trial_point is not None
        and np.allclose(first.trial_point, result.point)
        and np.allclose(first.point, result.point)
        and np.isclose(first.objective_value, 1)
    ):
        raise ArithmeticError("The first trust step must reach the minimum on the boundary.")

    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("lincoa", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(f"The cheapest sample {points[values.argmin()]} has cost {values.min():.0f}.")
            print("It violates the linear constraint x + y <= 0.")
            print(f"First step from {first.model_center} to {first.trial_point}.")
            print(f"Feasible minimum at {result.point}, cost {result.objective_value:.2f}.")
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=14)):
                    figure = plt.figure(figsize=(11.5, 7.5), layout="none")
                    _draw(figure, first, limit)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "lincoa.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect one LINCOA step on a linear boundary.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)
