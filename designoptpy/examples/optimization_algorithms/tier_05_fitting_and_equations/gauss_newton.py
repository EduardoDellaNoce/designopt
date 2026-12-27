# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Why can the best linear fit give a poor first trial?

Two measurements of x² disagree. One gives 3 and the other gives 5.
A third measurement gives y = 1. Half the sum of squared residuals is
(x² - 4)² + 1 + (y - 1)² / 2. At (2, 1) the two errors cancel in
the gradient. The minimum cost is one. No design solves all three equations.

Gauss-Newton fits a linear approximation r + J p to zero. The Jacobian J
holds the residual derivatives. Starting at x = 0.25 underestimates how
quickly x² grows. Look for the full trial and the shorter accepted step
in line_search.png. Armijo backtracking requires sufficient cost decrease.
Use trial_order.png to trace the successive reductions in step length.

Try run(start_x=1.5). Does the first full step now pass the test?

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

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.point import (
    GaussNewtonIteration,
    LeastSquaresProblem,
    LeastSquaresResult,
    gauss_newton,
)


def residuals(points: FloatArray) -> FloatArray:
    """Return two errors in x² and one error in y for each design row."""
    x, y = points.T
    return np.column_stack((x**2 - 3, x**2 - 5, y - 1))


def jacobian(point: FloatArray) -> FloatArray:
    """Return the derivative of each residual in a separate row."""
    return np.array([[2 * point[0], 0.0], [2 * point[0], 0.0], [0.0, 1.0]])


def run(
    *,
    start_x: float = 0.25,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> LeastSquaresResult:
    """Run the lesson and optionally draw the recorded steps.

    Parameters
    ----------
    start_x : float
        Initial x in [0.25, 1.5].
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
    LeastSquaresResult
        Full fit with recorded line searches.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("gauss_newton", results_folder=Path(results_folder))
    ) as archive:
        start = np.array([start_x, 0.0])
        problem = LeastSquaresProblem(residuals, start, jacobian=jacobian)
        result = gauss_newton(problem)
        explain_steps(start_x, start, result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(start_x: float, start: FloatArray, result: LeastSquaresResult) -> None:
    """Trace the decisions and check the recorded result."""
    step = np.array([(4 - start_x**2) / (2 * start_x), 1.0])
    initial, trial = residuals(np.vstack((start, start + step)))
    print("Linear fit predicts a step of", step)
    print("Initial cost", initial @ initial / 2, "Full trial cost", trial @ trial / 2)
    first = result.history[0]
    assert isinstance(first, GaussNewtonIteration)
    print("Recorded direction", first.search_direction, "Accepted fraction", first.step_size)
    error = residuals(result.point[None, :])[0]
    target = np.array([2.0, 1.0])
    print(result.status.value, result.point, "Residuals", error)
    print("Cost", error @ error / 2, "Minimum 1. Gradient", jacobian(result.point).T @ error)
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print(f"{result.n_iterations} iterations, {result.counts.objective} residual evaluations")


def plot_run(
    result: LeastSquaresResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""

    from designoptpy.point import plotting as plots

    method = "Gauss-Newton"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        record("gradient_norm", plots.plot_gradients(result, optimization_method=method))
        directions = plots.plot_point_gradient_progress(
            result, optimization_method=method, animate=animate
        )
        record("line_search", plots.plot_point_line_search_progress(result, 0, animate=animate))
        record("trial_order", plots.plot_line_search(result, 0, optimization_method=method))
        # Keep the y-axis offset clear of the legend at the scale of the final step.
        local = directions.figure.axes[0]
        local.ticklabel_format(axis="y", style="plain", useOffset=False)
        record("directions", directions)
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)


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
