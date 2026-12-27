# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare a root and a stationary non-root with Powell's hybrid method.

Both solves start at x = 0.5, where both derivatives are one. A scaled radius
of 0.5 lets the first trial reach x = 1 for x² - 1 and x = 0 for x² + 1.

Only the first equation reaches zero. The second has a minimum residual of one.
Its first Broyden update uses the slope between the start and the minimum.
This secant slope differs from the derivative at the minimum. After two rejected
trials, a fresh derivative confirms stationarity. In one variable the derivative
of F²/2 is F'F. Here F' vanishes while F stays positive. The status
``RESIDUAL_STATIONARY`` therefore has ``success=False``.

Compare decision.png with the stationary run in progress.png.
After root, stationary = run(), inspect jacobian_refreshed on each
trial in stationary.history. Which trials leave x unchanged?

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
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    EquationProblem,
    EquationResult,
    PowellHybridIteration,
    PowellHybridOptions,
    powell_hybrid,
)


def _jacobian(point: FloatArray) -> FloatArray:
    """Both scalar equations have derivative 2x."""
    return np.array([2 * point])


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> tuple[EquationResult, EquationResult]:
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
    tuple[EquationResult, EquationResult]
        Root of x² - 1 and stationary non-root of x² + 1, in that order.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("powell_hybrid", results_folder=Path(results_folder))
    ) as archive:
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
        result = (root, stationary)
        explain_steps(stationary, start, root)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(stationary: EquationResult, start: FloatArray, root: EquationResult) -> None:
    """Trace the decisions and check the recorded result."""
    # Along the second equation the secant slope differs from the derivative at x = 0.
    x = stationary.history[0].point[0]
    slope = ((x**2 + 1) - (start[0] ** 2 + 1)) / (x - start[0])
    second = stationary.history[1]
    assert isinstance(second, PowellHybridIteration)
    print("Secant slope", slope, "Recorded Jacobian", second.jacobian, "Fresh slope", 2 * x)
    for result, constant in ((root, -1), (stationary, 1)):
        x = result.point[0]
        residual = x**2 + constant
        print(result.status.value, "Success", result.success, "x", x)
        print("Residual", residual, "Cost derivative", 2 * x * residual)
        print("Trials", result.n_iterations, "Residual evaluations", result.counts.objective)


def plot_run(
    results: tuple[EquationResult, EquationResult],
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

    method = "Powell hybrid, stationary residual"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        root, result = results
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(10.5, 6.3))
            second = result.history[1]
            assert isinstance(second, PowellHybridIteration) and second.jacobian is not None
            _draw(figure, root, result, float(second.jacobian[0, 0]))
        record("decision", figure)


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
