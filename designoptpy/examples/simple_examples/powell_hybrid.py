# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare a root and a stationary non-root with Powell's hybrid method.

Run ``python examples/simple_examples/powell_hybrid.py`` from ``designoptpy``.
Both solves start at x = 0.5, where both derivatives are one. A scaled radius
of 0.5 lets the first trial reach x = 1 for x² - 1 and x = 0 for x² + 1.

Only the first equation reaches zero. The second has a minimum residual of one.
Its first Broyden update uses the slope between the start and the minimum.
This secant slope differs from the derivative at the minimum. After two rejected
trials, a fresh derivative confirms stationarity. In one variable the derivative
of F²/2 is F'F. Here F' vanishes while F stays positive. The status
``RESIDUAL_STATIONARY`` therefore has ``success=False``.

The script saves the console output and figure in ``RESULTS/powell_hybrid/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the secant slopes and final gradient in a session started in ``designoptpy``::

    from examples.simple_examples.powell_hybrid import run
    root, stationary = run(results_folder=None, keep_figures=True)
    for trial in stationary.history:
        print(trial.jacobian, trial.jacobian_refreshed, trial.step_accepted)
    print(stationary.gradient_norm, stationary.residual_norm, stationary.success)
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
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    EquationProblem,
    EquationResult,
    OptimizationStatus,
    PowellHybridIteration,
    PowellHybridOptions,
    powell_hybrid,
)


def _jacobian(point: FloatArray) -> FloatArray:
    """Both scalar equations have derivative 2x."""
    return np.array([2 * point])


def _draw(figure: Figure, root: EquationResult, stationary: EquationResult, slope: float) -> None:
    """Compare the returned points and the secant and tangent at the non-root."""
    left, right = figure.subplots(1, 2, sharex=True, sharey=True)
    ink = "#183049"
    blue = TOL_BRIGHT["blue"]
    purple = TOL_BRIGHT["purple"]
    halo = [withStroke(linewidth=4, foreground="white")]
    figure.suptitle("Powell hybrid distinguishes a root from a stationary non-root", fontsize=18)
    x = np.linspace(-0.9, 1.3, 441)
    for axes, result, color, label in (
        (left, root, blue, r"Root of $F(x) = x^2 - 1$"),
        (right, stationary, purple, r"Stationary point of $F(x) = x^2 + 1$"),
    ):
        problem = result.equation_problem
        axes.set_title(label, color=color, pad=12)
        axes.spines[:].set_visible(False)
        axes.grid(False)
        axes.tick_params(length=0)
        axes.set_xticks([-0.5, 0, 0.5, 1])
        axes.set_xlim(x[0], x[-1])
        axes.axhline(0, color="#8091a5", linewidth=1.4)
        axes.plot(x, problem.evaluate_residuals(x[:, None])[:, 0], color=color, linewidth=3)
        start = problem.initial_design[0]
        height = problem.evaluate_residuals(problem.initial_design)[0, 0]
        axes.plot(start, height, "o", ms=9, mec=color, mew=2, mfc="white", zorder=4)
        axes.annotate(
            "Start",
            xy=(start, height),
            xytext=(12, -14),
            textcoords="offset points",
            color=ink,
            path_effects=halo,
        )
        assert result.final_residuals is not None
        axes.plot(
            result.point[0],
            result.final_residuals[0],
            "o",
            ms=13,
            color=color,
            markeredgecolor="white",
            zorder=4,
        )
        axes.set_xlabel(r"Variable $x$")
        axes.text(
            0.5,
            0.78 if result.success else 0.19,
            f"{result.status.name}\nsuccess = {result.success}",
            transform=axes.transAxes,
            ha="center",
            va="center",
            linespacing=1.4,
            color=color,
            fontfamily="DejaVu Sans Mono",
        )
    left.set_ylabel(r"Residual $F(x)$")
    left.set_ylim(-1.25, 2.1)
    left.set_yticks([-1, -0.5, 0, 0.5, 1, 1.5, 2])
    left.text(0.9, 0.12, r"$F(1) = 0$", ha="right", color=blue, fontsize=14)

    segment = np.array([-0.85, 0.5])
    right.plot(segment, 1 + slope * segment, "--", color="#647588", linewidth=2)
    right.text(
        -0.84,
        0.29,
        f"Broyden model\nSecant slope {slope:g}",
        color="#526174",
        linespacing=1.4,
        path_effects=halo,
    )
    right.hlines(1, -0.7, 0.7, color=ink, linewidth=1.8)
    right.text(
        0.08,
        0.92,
        "Recomputed derivative\n" r"$F'(0) = 0$ confirms stationarity",
        va="top",
        color=ink,
        linespacing=1.4,
    )
    right.annotate(
        "",
        xy=(0, 1),
        xytext=(0, 0),
        arrowprops={"arrowstyle": "<->", "color": purple, "lw": 1.6, "shrinkB": 6},
    )
    right.text(0.08, 0.29, r"$F(0) = 1 > \mathrm{tolerance}$", color=purple, fontsize=14)


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> tuple[EquationResult, EquationResult]:
    """Solve both scalar equations and compare the stopping evidence.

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
    tuple of EquationResult
        Root of x² - 1 and stationary non-root of x² + 1, in that order.

    Raises
    ------
    ArithmeticError
        A solve misses the expected point or lacks the evidence shown in the figure.
    """
    start = np.array([0.5])
    options = PowellHybridOptions(initial_radius=0.5)
    root = powell_hybrid(
        EquationProblem(lambda points: points**2 - 1, start, jacobian=_jacobian),
        options=options,
    )
    stationary = powell_hybrid(
        EquationProblem(lambda points: points**2 + 1, start, jacobian=_jacobian),
        options=options,
    )
    if not (
        root.status is OptimizationStatus.CONVERGED
        and root.success
        and root.point[0] == 1
        and root.residual_norm == 0
        and stationary.status is OptimizationStatus.RESIDUAL_STATIONARY
        and not stationary.success
        and stationary.point[0] == 0
        and stationary.residual_norm == 1
        and stationary.gradient_norm == 0
    ):
        raise ArithmeticError("Expected a root at one and a checked stationary non-root at zero.")
    second = stationary.history[1]
    if (
        not isinstance(second, PowellHybridIteration)
        or second.jacobian_refreshed
        or second.jacobian is None
    ):
        raise ArithmeticError("The second trial needs the Broyden slope at the minimum.")
    slope = float(second.jacobian[0, 0])

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("powell_hybrid", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        for result in (root, stationary):
            print(
                f"{result.status.name} at x = {result.point[0]:g}, "
                f"|F| = {result.residual_norm}, success = {result.success}."
            )
        print(f"The first Broyden update gives slope {slope:g} at x = 0.")
        print(f"The fresh Jacobian gives |F' F| = {stationary.gradient_norm:g} there.")
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(10.5, 6.3))
                try:
                    _draw(figure, root, stationary, slope)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "powell_hybrid.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return root, stationary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare a root and a stationary non-root.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
