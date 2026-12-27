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

Try solve(start_x=1.5). Does the first full step now pass the test?

Run this file directly. Use --no-show to save the figures without windows.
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


def solve(start_x: float = 0.25) -> LeastSquaresResult:
    """Fit the three observations from (start_x, 0) and inspect the first trial.

    Parameters
    ----------
    start_x : float
        Initial x in [0.25, 1.5].

    Returns
    -------
    LeastSquaresResult
        Full fit with accepted steps and trial evaluations.
    """
    start = np.array([start_x, 0.0])
    problem = LeastSquaresProblem(residuals, start, jacobian=jacobian)
    # The linear prediction for x² must reach the mean of 3 and 5.
    step = np.array([(4 - start_x**2) / (2 * start_x), 1.0])
    initial, trial = residuals(np.vstack((start, start + step)))
    print("Linear fit predicts a step of", step)
    print("Initial cost", initial @ initial / 2, "Full trial cost", trial @ trial / 2)
    result = gauss_newton(problem)
    first = result.history[0]
    assert isinstance(first, GaussNewtonIteration)
    print("Recorded direction", first.search_direction, "Accepted fraction", first.step_size)
    error = residuals(result.point[None, :])[0]
    target = np.array([2.0, 1.0])
    print(result.status.value, result.point, "Residuals", error)
    print("Cost", error @ error / 2, "Minimum 1. Gradient", jacobian(result.point).T @ error)
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print(f"{result.n_iterations} iterations, {result.counts.objective} residual evaluations")
    return result


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> LeastSquaresResult:
    """Run the lesson and optionally draw the recorded steps.

    Parameters
    ----------
    results_folder : str or Path or None
        Parent of the run folder. None disables recording.
    show_figures : bool
        Open the figures. Close the windows to resume unless keep_figures is true.
    keep_figures : bool
        Leave the figures open for interactive work.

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
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        result = solve()
        if folder is not None or show_figures or keep_figures:
            _show_run(result, folder, show_figures, keep_figures)
        return result


def _show_run(result: LeastSquaresResult, folder: Path | None, show: bool, keep: bool) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.point import plotting as plots

    method = "Gauss-Newton"
    existing = set(plt.get_fignums())
    try:
        with plt.ioff():
            views = {
                "summary": plots.plot_results(result),
                "dashboard": plots.plot_point_optimization_results(result),
                "progress": plots.plot_objective_value_progress_nd(result, algorithm=method),
                "gradient_norm": plots.plot_gradients(result, optimization_method=method),
                "directions": plots.plot_point_gradient_progress(
                    result, optimization_method=method
                ),
                "line_search": plots.plot_point_line_search_progress(result, 0),
                "trial_order": plots.plot_line_search(result, 0, optimization_method=method),
            }
            # Keep the y-axis offset clear of the legend at the scale of the final step.
            local = views["directions"].figure.axes[0]
            local.ticklabel_format(axis="y", style="plain", useOffset=False)
            for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
                views[f"variable_{index}"] = view
            if folder is not None:
                for label, plot in views.items():
                    save_figure(plot.figure, folder / f"{label}.png")
        if show:
            plt.show(block=not keep)
    except BaseException:
        keep = False
        raise
    finally:
        if not keep:
            for number in set(plt.get_fignums()) - existing:
                plt.close(number)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="open no windows")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    args = parser.parse_args()
    run(results_folder=None if args.no_save else "RESULTS", show_figures=not args.no_show)
