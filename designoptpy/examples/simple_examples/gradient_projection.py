# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why only half of a projected direction becomes a step.

Run ``python examples/simple_examples/gradient_projection.py`` from ``designoptpy``.
The objective is half the squared distance to (4, 3). The design starts at
(0, 1) on the face y = 1. Following the negative gradient would increase y.
Here the Hessian is the identity, so a unit step along the negative gradient
would reach the unconstrained minimum. Projection removes the vertical component. This gives a
horizontal direction d = (4, 0). The second constraint blocks motion at x = 2.
The solver accepts the step d / 2 and checks stationarity at the corner.
See :mod:`designoptpy.point.methods.gradient_projection` for the method.

The script saves the console output and figure in ``RESULTS/gradient_projection/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Compare the direction with the actual step in a Python session in ``designoptpy``::

    from examples.simple_examples.gradient_projection import run
    result = run(results_folder=None, keep_figures=True)
    first = result.history[0]
    print(first.direction, first.step_length, first.step)
    print(result.kkt.inequality_multipliers)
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
from designoptpy.core.plotting.style import GOOD_COLOR, TOL_BRIGHT
from designoptpy.point import (
    GradientProjectionIteration,
    GradientProjectionResult,
    LinearConstraints,
    OptimizationProblem,
    gradient_projection,
)


def _objective(points: FloatArray) -> FloatArray:
    """Return half the squared distance to the target for each row."""
    return ((points[:, 0] - 4) ** 2 + (points[:, 1] - 3) ** 2) / 2


def _draw(figure: Figure, first: GradientProjectionIteration) -> None:
    """Draw the projection and the accepted step at the same scale."""
    assert first.linearization is not None and first.direction is not None
    start = first.linearization.point
    target = start - first.linearization.objective_gradient
    projected = start + first.direction
    corner = first.point

    axes = figure.subplots()
    axes.set_title("A second constraint cuts the projected step in half", fontsize=18, pad=40)
    axes.text(
        0.5,
        1.035,
        r"Gray contours show $f(x,y) = ((x-4)^2 + (y-3)^2)/2$",
        transform=axes.transAxes,
        ha="center",
        color="#354861",
        fontsize=13,
    )
    axes.set_aspect("equal")
    axes.set(xlabel=r"$x$", ylabel=r"$y$", xlim=(-1, 4.8), ylim=(-0.6, 3.8))
    axes.set_yticks([0, 1, 2, 3])
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)
    ink = "#12283d"
    blue = TOL_BRIGHT["blue"]
    purple = TOL_BRIGHT["purple"]
    halo = [withStroke(linewidth=4, foreground="white")]

    axes.fill_between([-1, corner[0]], -0.6, start[1], color="#ecf7ef", zorder=0)
    x, y = np.meshgrid(np.linspace(-1, 4.8, 291), np.linspace(-0.6, 3.8, 221))
    values = _objective(np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
    axes.contour(x, y, values, levels=[0.5, 2, 4, 7, 10, 14], colors="#c3cdd5", linewidths=1)
    axes.plot([-1, corner[0], corner[0]], [start[1], start[1], -0.6], color=ink, lw=2)
    axes.text(
        0.45,
        0.1,
        "Feasible designs\n" + r"$x \leq 2,\ y \leq 1$",
        ha="center",
        va="center",
        linespacing=1.5,
        color=ink,
        bbox={"fc": "#ecf7ef", "ec": "none", "pad": 1},
    )
    axes.text(2.1, 0.05, r"Blocking face $x=2$", color=ink, path_effects=halo)

    # The dotted perpendicular marks the component removed by the projection.
    axes.plot([target[0], projected[0]], [target[1], projected[1]], ":", color=ink, lw=1.6)
    axes.text(
        4.09,
        2.36,
        "Removed\ncomponent\n$(0, 2)$",
        va="center",
        linespacing=1.4,
        color=ink,
        bbox={"fc": "white", "ec": "none", "pad": 1},
    )
    axes.plot([3.79, 3.79, 4], [1, 1.21, 1.21], color=ink, lw=1)
    for origin, end, color, style in (
        (start, target, purple, "-"),
        (corner, projected, blue, "--"),
        (start, corner, GOOD_COLOR, "-"),
    ):
        axes.annotate(
            "",
            xy=(end[0], end[1]),
            xytext=(origin[0], origin[1]),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 3, "ls": style, "shrinkB": 6},
            zorder=3,
        )
    axes.text(
        1.8,
        2.05,
        r"Negative gradient $-\nabla f=(4,2)$",
        rotation=26.565,
        ha="center",
        va="center",
        color=purple,
        path_effects=halo,
    )
    axes.text(
        1,
        0.75,
        "Accepted step $0.5d$",
        ha="center",
        color="#126333",
        path_effects=[withStroke(linewidth=4, foreground="#ecf7ef")],
    )
    axes.text(
        3.12,
        1.15,
        "Unused half",
        ha="center",
        color="#305f90",
        bbox={"fc": "white", "ec": "none", "pad": 1.0},
    )
    for point, label, marker, color, offset in (
        (start, "Start on face $y=1$", "o", ink, (-37, 17)),
        (corner, "Constrained minimum", "D", GOOD_COLOR, (0, 15)),
        (projected, r"Full projection $d=(4,0)$", "o", blue, (0, -29)),
        (target, "Unconstrained minimum", "X", purple, (-10, 14)),
    ):
        axes.plot(
            *point,
            marker=marker,
            markersize=10,
            markerfacecolor="white" if point is projected else color,
            markeredgecolor=color if point is projected else "white",
            markeredgewidth=1.8,
            zorder=4,
        )
        axes.annotate(
            label,
            xy=(point[0], point[1]),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            color="#126333" if point is corner else "#305f90" if point is projected else color,
            bbox={"fc": "white", "ec": "none", "pad": 0.5} if point is start else None,
            path_effects=halo,
        )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> GradientProjectionResult:
    """Solve the constrained quadratic and illustrate its first step.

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
    GradientProjectionResult
        Solver result with the projection, accepted step and stationarity evidence.

    Raises
    ------
    ArithmeticError
        The solve misses the corner or the recorded step differs from the expected projection.
    """
    problem = OptimizationProblem.from_bounds(
        _objective,
        [0, 1],
        [-np.inf, -np.inf],
        [np.inf, np.inf],
        linear_constraints=LinearConstraints(2, np.eye(2), np.array([2, 1])),
    )
    result = gradient_projection(problem, gradient_function=lambda scalar, x: x - [4, 3])
    if not result.success or not result.history or not np.allclose(result.point, [2, 1]):
        raise ArithmeticError("The solver did not reach the constrained minimum.")
    first = result.history[0]
    if not (
        isinstance(first, GradientProjectionIteration)
        and first.linearization is not None
        and first.direction is not None
        and np.allclose(first.linearization.objective_gradient, [-4, -2])
        and np.allclose(first.direction, [4, 0])
        and np.isclose(first.step_length, 0.5)
        and np.allclose(first.step, first.step_length * first.direction)
        and np.allclose(first.point, result.point)
    ):
        raise ArithmeticError("The first step must reach the corner halfway along the projection.")

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("gradient_projection", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(f"Start {first.linearization.point} lies on y = 1.")
        print(f"The negative gradient {-first.linearization.objective_gradient} points outside.")
        print(f"Projection onto the active face gives direction {first.direction}.")
        print(f"The constraint x <= 2 allows {first.step_length:.0%} of that direction.")
        print(
            f"The accepted step {first.step} reaches {result.point} "
            f"with f = {result.objective_value:g}."
        )
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(9.5, 7.6))
                try:
                    _draw(figure, first)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "gradient_projection.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect one projected gradient step.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
