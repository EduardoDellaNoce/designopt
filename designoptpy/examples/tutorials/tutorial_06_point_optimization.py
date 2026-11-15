# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 06: minimize one design objective and retain the search history.

Steepest descent follows the negative gradient and uses a line search to select accepted steps.
The known minimum ``[1, -2]`` with objective zero is the analytic reference.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.point.methods.steepest_descent import steepest_descent
from designoptpy.point.options import LocalOptions
from designoptpy.point.problem import Bounds, OptimizationProblem
from designoptpy.point.results import OptimizationResult

#: Analytic minimum of the lesson objective.
TARGET = (1.0, -2.0)


def objective(points: FloatArray) -> FloatArray:
    """Return the squared distance from the known minimum for each design row.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Design matrix with one sample per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Nonnegative objective values with a unique zero at ``[1, -2]``.
    """
    return np.sum((points - np.array(TARGET)) ** 2, axis=1)


def run(
    *,
    options: LocalOptions | None = None,
    figure_folder: str | Path | None = None,
    results_folder: str | Path | None = None,
) -> OptimizationResult:
    """Minimize squared distance from ``[1, -2]`` and return the retained search trace.

    The search starts steepest descent at ``[4, 3]`` within ``[-5, 5] ** 2``. Defaults permit
    40 iterations.
    The negative gradient gives the search direction, and the line search chooses each
    accepted step.

    Parameters
    ----------
    results_folder : str or pathlib.Path, optional
        Parent of a new timestamped run folder with a console log. No files are
        written by this option when omitted. Source files are never copied.
    options : LocalOptions, optional
        Steepest-descent limits, convergence checks, and retained diagnostics.
        Omitted uses ``LocalOptions(max_iterations=40)``.
    figure_folder : str or pathlib.Path, optional
        Existing folder that receives two Portable Network Graphics (PNG) files from the
        library views. ``dashboard.png`` shows the design and objective histories with the
        objective contour and surface. ``line_search.png`` shows the trial steps of the
        first line search along its search direction. Omitted draws no figure unless results_folder
        is set. Each figure is closed after saving, also after an error.

    Returns
    -------
    OptimizationResult
        Final design and objective, termination status, evaluation counts, and
        accepted iterations and line-search trials. Finite-difference probes count
        toward evaluations but are not individually retained by this direct application
        programming interface (API).

    Notes
    -----
    The gradient contains objective derivatives with respect to the coordinates.
    Finite-difference probes estimate those derivatives by evaluating nearby designs.
    The trace is the sequence of retained search records.
    For this objective the gradient ``2 * (x - [1, -2])`` points directly away from the
    minimum. The first exact line search can therefore reach it in one step. An objective with
    unequal curvature along its axes makes steepest descent zigzag instead.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_06_point_optimization", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
            if figure_folder is None:
                figure_folder = archive.path
        problem = OptimizationProblem(
            objective=objective,
            bounds=Bounds(np.array([-5.0, -5.0]), np.array([5.0, 5.0])),
            initial_design=np.array([[4.0, 3.0]]),
            name="Paraboloid",
        )
        result = steepest_descent(
            problem, options=LocalOptions(max_iterations=40) if options is None else options
        )
        if figure_folder is not None:
            # Matplotlib and the plotting views load only when a figure is requested, so a run
            # without figures does not pay their import time.
            import matplotlib.pyplot as plt

            from designoptpy.point.plotting import (
                PlotResult,
                plot_point_line_search_progress,
                plot_point_optimization_results,
            )

            folder = Path(figure_folder)
            dashboard = plot_point_optimization_results(result)
            try:
                dashboard.figure.savefig(folder / "dashboard.png", dpi=150)
            finally:
                plt.close(dashboard.figure)
            line_search = plot_point_line_search_progress(result, 0)
            if not isinstance(line_search, PlotResult):
                raise TypeError("a static line-search view must return a PlotResult")
            try:
                line_search.figure.savefig(folder / "line_search.png", dpi=150)
            finally:
                plt.close(line_search.figure)
        return result


if __name__ == "__main__":
    result = run()
    # Independent checks: the gradient 2 * (x - target) vanishes at the minimum.
    gradient = 2.0 * (result.point - np.array(TARGET))
    print(result.status.value, result.point, result.objective_value)
    print(f"Analytic minimum {list(TARGET)} with objective 0")
    print(f"Distance to the minimum {np.linalg.norm(result.point - np.array(TARGET)):.2e}")
    print(f"Gradient norm at the returned point {np.linalg.norm(gradient):.2e}")
    print(f"Objective evaluations {result.counts.objective}")
