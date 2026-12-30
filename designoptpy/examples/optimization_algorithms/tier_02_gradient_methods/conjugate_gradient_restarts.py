# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why Powell's restart changes the second conjugate-gradient step.

Run from ``designoptpy``::

    python examples/optimization_algorithms/tier_02_gradient_methods/conjugate_gradient_restarts.py

Both runs minimize ``f(x) = x1**2 / 4 + x2**2`` from (2, 0.5). They use analytic gradients,
the Fletcher-Reeves formula and the same strong Wolfe line search. The search accepts a
unit multiplier on every step shown. An exact first line search would make the next
gradient perpendicular to the first one. A strong Wolfe step allows a nonzero slope.

The left panel fixes the new gradient g1. The shaded band contains all previous gradients
g0 that satisfy ``abs(g0 @ g1) < 0.2 * (g1 @ g1)``. Powell's rule restarts at or outside the
edges. The right panel shows the actual steps on objective contours. A restart sets the
weight of the previous direction to zero, so the new direction is the negative gradient.
Both runs stop after two steps to isolate this decision. A restart need not improve the
objective more than the ordinary step.

The script prints the test and both steps. It saves the console output and figure in
``RESULTS/conjugate_gradient_restarts/<timestamp>``. Use ``--no-save`` to skip recording.
Use ``--no-show`` to suppress the window.

Inspect the solver records in a Python session started in ``designoptpy``::

    from examples.optimization_algorithms.tier_02_gradient_methods import (
        conjugate_gradient_restarts as lesson,
    )

    results = lesson.run(results_folder=None, keep_figures=True)
    for rule, result in results.items():
        step = result.history[1]
        print(rule, step.conjugacy_coefficient, step.effective_coefficient, step.restarted)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    ConjugateGradientOptions,
    GradientOptimizationResult,
    OptimizationProblem,
    conjugate_gradient,
    strong_wolfe_search,
)
from designoptpy.point.methods.conjugate_gradient import ConjugateGradientIteration

_INK = "#21364d"
_BLUE = TOL_BRIGHT["blue"]
_PURPLE = TOL_BRIGHT["purple"]


def _arrow(axes: Axes, start: FloatArray, end: FloatArray, color: str) -> None:
    """Draw a vector between two points in data coordinates."""
    axes.annotate(
        "",
        xy=(end[0], end[1]),
        xytext=(start[0], start[1]),
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "lw": 2.5,
            "shrinkA": 0,
            "shrinkB": 0,
            "joinstyle": "miter",
        },
    )


def _draw(
    figure: Figure,
    first: ConjugateGradientIteration,
    ordinary: ConjugateGradientIteration,
    restarted: ConjugateGradientIteration,
    ratio: float,
) -> None:
    """Show the restart test in gradient coordinates and its effect in design coordinates."""
    test, path = figure.subplots(1, 2)
    halo = [withStroke(linewidth=3, foreground="white")]
    figure.suptitle("How a Powell restart changes the second conjugate-gradient step", fontsize=18)
    figure.supxlabel(
        r"Contours show $f(x) = x_1^2 / 4 + x_2^2$."
        " The Fletcher-Reeves step without a restart gives a lower value at this iteration.",
        fontsize=12,
        color=_INK,
    )
    for axes, title, caption in (
        (
            test,
            "The ratio exceeds Powell's restart threshold",
            rf"$|g_0^{{\mathrm{{T}}}} g_1| / \|g_1\|^2 = {ratio:.2f} \geq 0.20$",
        ),
        (
            path,
            "A restart drops the previous direction",
            r"$d_1 = -g_1 + \beta d_0$     Step length $\alpha = 1$",
        ),
    ):
        axes.set_title(title, pad=32)
        axes.text(0.5, 1.04, caption, transform=axes.transAxes, ha="center", color=_INK)
        axes.set_aspect("equal")
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0)
        axes.set(ylim=(-1.25, 1.25), yticks=np.arange(-1, 1.1, 0.5))
        axes.grid(color="#e0e5eb", linewidth=0.8, alpha=1.0)
        axes.axhline(0, color="#a6b1c0", linewidth=1)
        axes.axvline(0, color="#a6b1c0", linewidth=1)

    g0, g1 = first.gradient, ordinary.gradient
    test.set(
        xlim=(-1.6, 1.6), xlabel="First gradient component", ylabel="Second gradient component"
    )
    # Solve the two equalities g0.T g1 = +/- 0.2 ||g1||^2 for the second component of g0.
    horizontal = np.array(test.get_xlim())
    middle = -horizontal * g1[0] / g1[1]
    width = 0.2 * (g1 @ g1) / abs(g1[1])
    test.fill_between(horizontal, middle - width, middle + width, color="#dfebf6", zorder=0)
    for edge in (middle - width, middle + width):
        test.plot(horizontal, edge, color=_BLUE, linestyle="--", linewidth=1.3)
    test.text(
        -0.88,
        -0.44,
        r"No restart ($\mathrm{ratio} < 0.20$)",
        color="#28537c",
        ha="center",
        va="center",
        rotation=np.degrees(np.arctan(-g1[0] / g1[1])),
    )
    _arrow(test, np.zeros(2), g0, _INK)
    _arrow(test, np.zeros(2), g1, _PURPLE)
    test.annotate(
        r"Previous $g_0$",
        xy=(g0[0], g0[1]),
        xytext=(-12, 3),
        textcoords="offset points",
        ha="right",
        color=_INK,
    )
    test.annotate(
        r"Current $g_1$",
        xy=(g1[0], g1[1]),
        xytext=(8, 5),
        textcoords="offset points",
        color=_PURPLE,
    )

    path.set(xlim=(-0.8, 2.4), xlabel=r"Design variable $x_1$", ylabel=r"Design variable $x_2$")
    left, right = path.get_xlim()
    bottom, top = path.get_ylim()
    x, y = np.meshgrid(np.linspace(left, right, 300), np.linspace(bottom, top, 250))
    path.contour(
        x,
        y,
        x**2 / 4 + y**2,
        levels=[0.06, 0.15, 0.3, 0.5, 0.8, 1.25, 1.8],
        colors="#b8c5d4",
        linewidths=1.1,
    )
    path.plot(0, 0, marker="x", color=_INK, markersize=7, markeredgewidth=1.7)
    path.annotate(
        "Minimum",
        (0, 0),
        xytext=(-4, 9),
        textcoords="offset points",
        ha="right",
        color=_INK,
        path_effects=halo,
    )
    path.plot(*first.starting_point, "o", color=_INK, markersize=6)
    _arrow(path, first.starting_point, first.point, _INK)
    _arrow(path, first.point, ordinary.point, _BLUE)
    _arrow(path, first.point, restarted.point, _PURPLE)
    for point, label, offset, color in (
        (first.starting_point, "Start", 10, _INK),
        (first.point, r"After step $d_0$", -12, _INK),
        (ordinary.point, f"No restart\n$\\beta = {ordinary.effective_coefficient:g}$", -12, _BLUE),
        (
            restarted.point,
            f"Powell restart\n$\\beta = {restarted.effective_coefficient:g},\\ d_1 = -g_1$",
            10,
            _PURPLE,
        ),
    ):
        path.annotate(
            label,
            xy=(point[0], point[1]),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va="bottom" if offset > 0 else "top",
            color=color,
            bbox={"fc": "white", "ec": "none", "pad": 0.35},
        )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> dict[str, GradientOptimizationResult]:
    """Compare two steps with and without Powell's restart.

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
    dict[str, GradientOptimizationResult]
        Solver results for restart policies ``"none"`` and ``"powell"``.

    Raises
    ------
    ArithmeticError
        The steps or the restart decision do not match the analytic example.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2 / 4 + points[:, 1] ** 2,
        initial_design=[2.0, 0.5],
        lower=[-5.0, -5.0],
        upper=[5.0, 5.0],
    )
    results: dict[str, GradientOptimizationResult] = {}
    rules: tuple[Literal["none", "powell"], ...] = ("none", "powell")
    for rule in rules:
        results[rule] = conjugate_gradient(
            problem,
            options=ConjugateGradientOptions(max_iterations=2, restart=rule),
            gradient_function=lambda scalar, x: x * np.array([0.5, 2.0]),
            line_search=strong_wolfe_search,
        )

    if any(len(result.history) != 2 for result in results.values()):
        raise ArithmeticError("Both runs must complete two steps.")
    first, ordinary = results["none"].history
    shared, restarted = results["powell"].history
    if not (
        isinstance(first, ConjugateGradientIteration)
        and isinstance(shared, ConjugateGradientIteration)
        and isinstance(ordinary, ConjugateGradientIteration)
        and isinstance(restarted, ConjugateGradientIteration)
    ):
        raise ArithmeticError("The comparison needs conjugate-gradient records.")
    g0, g1 = first.gradient, ordinary.gradient
    ratio = float(abs(g0 @ g1) / (g1 @ g1))
    if not (
        np.array_equal(first.point, shared.point)
        and all(step.step_size == 1.0 for step in (first, shared, ordinary, restarted))
        and np.isclose(ratio, 0.4)
        and not ordinary.restarted
        and restarted.restarted
        and not restarted.descent_fallback
        and np.isclose(ordinary.effective_coefficient, 5 / 8)
        and restarted.effective_coefficient == 0.0
        and np.allclose(ordinary.point, [-1 / 8, -1 / 8])
        and np.allclose(restarted.point, [0.5, 0.5])
    ):
        raise ArithmeticError("The solver steps do not match the Powell restart example.")

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("conjugate_gradient_restarts", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(f"Both searches step from {first.starting_point} to {first.point}.")
        print(f"The gradients are g0 = {g0} and g1 = {g1}.")
        print(f"Powell restarts because |g0 @ g1| / (g1 @ g1) = {ratio:.2f} >= 0.20.")
        for rule, step in (("none", ordinary), ("powell", restarted)):
            print(
                f"{rule:7}  beta = {step.effective_coefficient:g}   d1 = {step.search_direction}"
                f"   point = {step.point}   f = {step.objective_value:g}   {results[rule].status}"
            )
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(11.6, 5.85))
                try:
                    _draw(figure, first, ordinary, restarted, ratio)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "conjugate_gradient_restarts.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare conjugate-gradient directions.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
