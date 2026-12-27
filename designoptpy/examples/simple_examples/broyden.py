# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why Broyden's two updates can take different steps from the same observation.

Run ``python examples/simple_examples/broyden.py`` from ``designoptpy``.
The system has residuals F₁ = u + u² - 1 and F₂ = v - u² - 1.
Both methods start at the origin with an identity Jacobian. Both reach (1, 1).
This step s = (1, 1) changes the residual by y = (2, 0).

The direct update changes the Jacobian B as little as possible while enforcing
B s = y. The inverse update makes the smallest change to H that gives H y = s.
One pair of vectors leaves room for different predictions in other directions.
See :mod:`designoptpy.point.methods.broyden` for the two update formulas.

Both second steps follow v = 2 - u. On this line F₂ = -F₁, so one curve shows
where both residuals vanish. Each straight line shows a model's prediction for F₁
from the shared point to its next trial. Both solvers accept their full steps.
The labels "good" and "bad" are the conventional names of the two formulas.

The script saves the console output and figure in ``RESULTS/broyden/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the two models in a Python session started in ``designoptpy``::

    from examples.simple_examples.broyden import run
    direct, inverse = run(results_folder=None, keep_figures=True)
    print(direct.history[1].model, inverse.history[1].model)
    print(direct.history[1].point, inverse.history[1].point)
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
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    BroydenIteration,
    BroydenOptions,
    EquationProblem,
    EquationResult,
    broyden,
)


def _residual(points: FloatArray) -> FloatArray:
    """Return both residuals for each design row."""
    u, v = points.T
    return np.column_stack((u + u**2 - 1, v - u**2 - 1))


def _jacobian(point: FloatArray) -> FloatArray:
    """Return one row per equation at a single design."""
    u = point[0]
    return np.array([[1 + 2 * u, 0.0], [-2 * u, 1.0]])


def _draw(
    figure: Figure, first: BroydenIteration, direct: BroydenIteration, inverse: BroydenIteration
) -> None:
    """Plot each linear prediction from the shared residual to its predicted zero."""
    axes = figure.subplots()
    axes.set_title("Broyden's two updates predict different zeros", fontsize=18, pad=40)
    axes.text(
        0.5,
        1.035,
        r"Step $s=(1,1)$ and residual change $y=(2,0)$ do not fix the model slope along "
        r"$(-1,1)$.",
        fontsize=13,
        color="#354861",
        transform=axes.transAxes,
        ha="center",
    )
    axes.set_xlabel(r"Coordinate $u$ along $v = 2 - u$, where $F_2 = -F_1$")
    axes.set_ylabel(r"First residual $F_1$ or model prediction")
    axes.set(xlim=(-0.1, 1.1), ylim=(-1.28, 1.28))
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)
    axes.axhline(0, color="#a6b1c0", linewidth=1.2)

    ink = "#12283d"
    u = np.linspace(-0.06, first.point[0], 201)
    values = _residual(np.column_stack((u, 2 - u)))
    axes.plot(u, values[:, 0], color=ink, linewidth=2.6)
    axes.text(0.25, -1.12, r"Actual $F_1 = u + u^2 - 1$", ha="center", color=ink)
    root = (np.sqrt(5) - 1) / 2
    axes.plot(root, 0, "o", ms=10, color=ink, markeredgecolor="white", zorder=4)
    axes.annotate(
        f"Root at $u \\approx {root:.3f}$",
        xy=(root, 0),
        xytext=(0.8, -0.38),
        ha="center",
        color=ink,
        arrowprops={"arrowstyle": "-", "color": ink, "shrinkB": 6},
    )

    # A full step ends at the zero of the corresponding linear model.
    for trial, label, style, marker, color, position in (
        (
            direct,
            r"Smallest change to Jacobian $B$" "\n" r"with $B s = y$",
            "-",
            "s",
            TOL_BRIGHT["blue"],
            (0.18, 0.82),
        ),
        (
            inverse,
            r"Smallest change to inverse Jacobian $H$" "\n" r"with $H y = s$",
            "--",
            "D",
            TOL_BRIGHT["purple"],
            (0.17, -0.30),
        ),
    ):
        prediction = trial.point[0]
        axes.plot([first.point[0], prediction], [first.residuals[0], 0], style, lw=2.6, color=color)
        axes.plot(prediction, 0, marker, ms=10, color=color, markeredgecolor="white", zorder=4)
        axes.annotate(
            f"{label}\nPredicted zero at $u = {prediction:g}$",
            xy=(prediction, 0),
            xytext=position,
            ha="center",
            va="center",
            linespacing=1.5,
            color=color,
            arrowprops={"arrowstyle": "-", "color": color, "shrinkB": 7},
        )
    axes.plot(first.point[0], first.residuals[0], "o", ms=10, color=ink, markeredgecolor="white")
    axes.text(1.02, 1.12, "After the first step to $(u,v)=(1,1)$", color=ink, ha="right")


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> tuple[EquationResult, EquationResult]:
    """Solve the same system with each update and compare the second steps.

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
    tuple[EquationResult, EquationResult]
        Complete results for the direct and inverse updates, in that order.

    Raises
    ------
    ArithmeticError
        A solver misses the expected root or the trials do not support the comparison.
    """
    problem = EquationProblem(_residual, np.zeros(2), jacobian=_jacobian)
    direct = broyden(problem, options=BroydenOptions(update="good"))
    inverse = broyden(problem, options=BroydenOptions(update="bad"))
    root = (np.sqrt(5) - 1) / 2
    for result in (direct, inverse):
        if not result.success or not np.allclose(result.point, [root, 2 - root]):
            raise ArithmeticError("The solver missed the positive root.")

    first, second = direct.history[:2]
    other, alternative = inverse.history[:2]
    assert isinstance(first, BroydenIteration) and isinstance(second, BroydenIteration)
    assert isinstance(other, BroydenIteration) and isinstance(alternative, BroydenIteration)
    step = first.point - first.starting_point
    change = first.residuals - _residual(first.starting_point[None, :])[0]
    if not (
        first.updated
        and other.updated
        and np.allclose(first.point, other.point)
        and np.allclose(second.model @ step, change)
        and np.allclose(alternative.model @ change, step)
    ):
        raise ArithmeticError("The two models must fit the same first step and residual change.")
    if not (
        second.step_size == alternative.step_size == 1
        and np.isclose(second.point.sum(), 2)
        and np.isclose(alternative.point.sum(), 2)
        and not np.allclose(second.point, alternative.point)
    ):
        raise ArithmeticError("The second steps must reach different points on u + v = 2.")

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("broyden", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(f"The shared first step {step} changes the residual by {change}.")
        print(f"The Jacobian update predicts {second.point} as the next root estimate.")
        print(f"The inverse update predicts {alternative.point} as the next root estimate.")
        print(f"Both solves reach the root {direct.point}.")
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(9.5, 6.4))
                try:
                    _draw(figure, first, second, alternative)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "broyden.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return direct, inverse


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare Broyden's two secant updates.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
