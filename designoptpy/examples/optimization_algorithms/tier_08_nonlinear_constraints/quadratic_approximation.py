# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare the first steps of two models in the method of moving asymptotes (MMA).

Run from ``designoptpy``::

    python examples/optimization_algorithms/tier_08_nonlinear_constraints/quadratic_approximation.py

Minimize ``f(x) = x**2 / 2 - x`` on [0, 4] with ``x <= 1.2``. Both runs start at zero.
They use asymptotes at -1 and 1 and the same curvature parameter rho = 1.6.
The model constraints and move bounds leave both objective minima in the interior.
The first steps therefore show where each objective model reaches zero slope.

The reciprocal model is ``0.401 / (1 - x) + 1.401 / (1 + x) - 1.802``.
Its first term rises rapidly toward the upper asymptote. The separable quadratic
model adds a squared step for each coordinate. Here the asymptote distance is one,
so the model is ``-x + 0.8 x**2``. Its slope rises at a constant rate.
Both models match the value and slope at the start. Equal rho does not imply
equal second derivatives. See :mod:`designoptpy.point.methods.method_of_moving_asymptotes`
for the model formulas. These runs stop after one step.

The script saves the console output and figure in ``RESULTS/quadratic_approximation/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the accepted designs in a Python session started in ``designoptpy``::

    from examples.optimization_algorithms.tier_08_nonlinear_constraints import (
        quadratic_approximation as lesson,
    )

    reciprocal, quadratic = lesson.run(results_folder=None, keep_figures=True)
    for step in (reciprocal, quadratic):
        print(step.point, step.objective_change, step.subproblem.multipliers)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    MmaIteration,
    MmaOptions,
    NonlinearConstraints,
    OptimizationProblem,
    method_of_moving_asymptotes,
)


def _objective(x: FloatArray) -> FloatArray:
    """Return the original objective for each coordinate."""
    return 0.5 * x**2 - x


def _model(step: MmaIteration, x: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Reconstruct the objective model and its slope from the retained first step."""
    assert step.constant is not None
    lower, upper = step.lower_asymptote[0], step.upper_asymptote[0]
    if step.positive_coefficients is not None:
        assert step.negative_coefficients is not None
        p = step.positive_coefficients[0, 0]
        q = step.negative_coefficients[0, 0]
        values = step.constant[0] + p / (upper - x) + q / (x - lower)
        slopes = p / (upper - x) ** 2 - q / (x - lower) ** 2
    else:
        assert step.linearization is not None and step.rho is not None
        delta = x - step.linearization.point[0]
        gradient = step.linearization.objective_gradient[0]
        sigma = (upper - lower) / 2
        curvature = step.rho[-1, 0] / sigma**2
        values = step.constant[0] + gradient * delta + 0.5 * curvature * delta**2
        slopes = gradient + curvature * delta
    return values, slopes


def _first_step(problem: OptimizationProblem, kind: Literal["mma", "quadratic"]) -> MmaIteration:
    """Check that the accepted design minimizes the objective model inside the move bounds."""
    result = method_of_moving_asymptotes(
        problem,
        options=MmaOptions(
            approximation=kind,
            globalization="conservative",
            initial_asymptote_fraction=0.25,
            raa0=1.6,
            max_iterations=1,
        ),
        gradient_function=lambda _, point: point - 1,
        jacobian_function=lambda *_: (np.ones((1, 1)), np.empty((0, 1))),
    )
    if not result.history or not isinstance(result.history[0], MmaIteration):
        raise ArithmeticError(result.message)
    step = result.history[0]
    values, slopes = _model(step, np.array([0.0, step.point[0]]))
    # Check the displayed formulas against the solver model over the plotted interval.
    x = np.linspace(0, 0.7, 11)
    displayed = 0.401 / (1 - x) + 1.401 / (1 + x) - 1.802 if kind == "mma" else -x + 0.8 * x**2
    if not (
        np.allclose(_model(step, x)[0], displayed, atol=1e-12, rtol=1e-12)
        and step.inner_iterations == 0
        and step.feasible
        and step.lower_bound[0] < step.point[0] < step.upper_bound[0]
        and step.subproblem is not None
        and step.subproblem.multipliers is not None
        and step.subproblem.multipliers[0] < 1e-6
        and np.isclose(values[0], 0)
        and np.allclose(slopes, [-1, 0], atol=1e-6)
        and values[1] >= step.objective_value
    ):
        raise ArithmeticError(f"The {kind} step must reach its model minimum on the first try.")
    return step


def _draw(figure: Figure, reciprocal: MmaIteration, quadratic: MmaIteration) -> None:
    """Mark each model minimum and the measured objective at the same design."""
    axes = figure.subplots()
    axes.set_title("The reciprocal model turns upward sooner", fontsize=18, pad=40)
    axes.text(
        0.5,
        1.035,
        r"Method of moving asymptotes. Both models start at zero with slope $-1$.",
        transform=axes.transAxes,
        ha="center",
        fontsize=13,
        color="#354861",
    )
    axes.set(xlim=(-0.015, 0.72), ylim=(-0.52, 0.42), xlabel="Design variable $x$")
    axes.set_ylabel("Objective or model value")
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0, pad=6)
    axes.grid(axis="x", visible=False)
    axes.grid(axis="y", color="#e0e5eb", linewidth=0.8, alpha=1)
    axes.set_axisbelow(True)
    axes.axhline(0, color="#a6b1c0", linewidth=1)
    ink = "#12283d"
    halo = [withStroke(linewidth=4, foreground="white")]
    x = np.linspace(0, 0.7, 501)
    actual = _objective(x)
    axes.plot(x, actual, color=ink, linewidth=2, linestyle="--")
    axes.plot(0, 0, "o", color=ink, markersize=8, zorder=5)
    axes.annotate("Start", (0, 0), xytext=(6, 8), textcoords="offset points", color=ink)
    index = np.searchsorted(x, 0.45)
    axes.annotate(
        r"Objective  $f(x) = x^2/2 - x$",
        xy=(x[index], actual[index]),
        xytext=(0.17, -0.44),
        arrowprops={"arrowstyle": "-", "color": ink, "lw": 1.2},
        color=ink,
        path_effects=halo,
    )
    for step, name, formula, color, marker, position in (
        (
            reciprocal,
            "Reciprocal model",
            r"$\dfrac{0.401}{1-x}+\dfrac{1.401}{1+x}-1.802$",
            TOL_BRIGHT["blue"],
            "o",
            (0.37, 0.29),
        ),
        (quadratic, "Quadratic model", r"$-x+0.8x^2$", TOL_BRIGHT["purple"], "D", (0.55, -0.14)),
    ):
        values, _ = _model(step, x)
        minimum, _ = _model(step, step.point)
        trial = step.point[0]
        text_color = "#305f90" if step is reciprocal else color
        axes.plot(x, values, color=color, linewidth=2.8)
        axes.vlines(trial, step.objective_value, minimum[0], color=color, linestyle=":", lw=2)
        index = np.searchsorted(x, 0.65 if step is reciprocal else 0.54)
        axes.annotate(
            f"{name}    {formula}",
            xy=(x[index], values[index]),
            xytext=position,
            arrowprops={
                "arrowstyle": "-",
                "color": color,
                "lw": 1.2,
                "relpos": (1.0, 0.5) if step is reciprocal else (0.25, 0.0),
            },
            color=text_color,
            va="center",
            ha="center",
            fontsize=13,
            bbox={"fc": "white", "ec": "none", "pad": 1.0},
        )
        axes.plot(
            trial, minimum[0], marker, color=color, markersize=10, markeredgecolor="white", zorder=4
        )
        axes.plot(
            trial,
            step.objective_value,
            marker,
            markeredgecolor=color,
            markerfacecolor="white",
            markersize=8,
            markeredgewidth=2,
            zorder=4,
        )
        axes.annotate(
            f"$x = {trial:.3f}$",
            (trial, minimum[0]),
            xytext=(0, 14),
            textcoords="offset points",
            color=text_color,
            ha="center",
            va="bottom",
            path_effects=halo,
        )
    figure.supxlabel(
        "Each pair shows the model minimum (filled) and the objective at the same $x$ (open).",
        fontsize=12,
        color="#354861",
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> tuple[MmaIteration, MmaIteration]:
    """Compare two objective approximations from the same starting design.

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
    tuple of MmaIteration
        The first accepted steps for the reciprocal and quadratic models, in that order.

    Raises
    ------
    ArithmeticError
        A model fails to reach its interior minimum on the first trial.
    """
    problem = OptimizationProblem.from_bounds(
        lambda rows: _objective(rows[:, 0]),
        [0],
        [0],
        [4],
        constraints=NonlinearConstraints(inequality=lambda rows: rows - 1.2),
    )
    reciprocal = _first_step(problem, "mma")
    quadratic = _first_step(problem, "quadratic")
    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("quadratic_approximation", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print("Minimize x^2 / 2 - x on [0, 4] with x <= 1.2. Both runs start at zero.")
        for name, step in (("Reciprocal model", reciprocal), ("Quadratic model", quadratic)):
            values, slopes = _model(step, step.point)
            print(
                f"{name}  x = {step.point[0]:.6f}  model slope = {slopes[0]:.3g}  "
                f"model = {values[0]:.6f}  objective = {step.objective_value:.6f}"
            )
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(9.5, 6.7))
                try:
                    _draw(figure, reciprocal, quadratic)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "quadratic_approximation.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return reciprocal, quadratic


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare reciprocal and quadratic MMA steps.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
