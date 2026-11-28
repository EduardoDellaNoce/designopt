# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Minimize a paraboloid with steepest descent and inspect its search history.

Steepest descent follows the negative gradient and uses a line search to select accepted steps.
The known minimum ``[1, -2]`` with objective zero is the analytic reference.

Read tutorial 01 first. Tutorial 06 continues with point optimization: it compares the
minimization of a distance with the minimization of a performance score.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.point.methods.steepest_descent import steepest_descent
from designoptpy.point.options import LocalOptions
from designoptpy.point.problem import Bounds, OptimizationProblem
from designoptpy.point.results import OptimizationResult

if TYPE_CHECKING:
    from matplotlib.figure import Figure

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
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> OptimizationResult:
    """Minimize squared distance from ``[1, -2]`` and return the retained search trace.

    The search starts steepest descent at ``[4, 3]`` within ``[-5, 5] ** 2``. Defaults permit
    40 iterations.
    The negative gradient gives the search direction, and the line search chooses each
    accepted step.
    The function prints the status and the returned point beside the analytic minimum. It
    then draws two figures from the library views. The dashboard shows the design and
    objective histories with the objective contour and surface. The line-search view shows
    the trial steps of the first line search along its search direction.

    Parameters
    ----------
    options : LocalOptions, optional
        Steepest-descent limits, convergence checks, and retained diagnostics.
        Omitted uses ``LocalOptions(max_iterations=40)``.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/steepest_descent/<timestamp>``. A relative path
        starts at the current folder. The run folder holds ``Console Output.txt``, a copy of
        the console output, and the figures as ``dashboard.png`` and ``line_search.png``,
        Portable Network Graphics (PNG) files. None writes no file. Source files are never
        copied.
    show_figures : bool, default=True
        Show both figures in windows after the run folder closes. Without ``keep_figures``,
        the call waits until the user closes the windows, and then closes the figures.
    keep_figures : bool, default=False
        Leave both figures open in pyplot after the call returns, for further interaction,
        for example to rotate the surface. With ``show_figures``, the windows open and the
        call returns without waiting. Without ``show_figures``, nothing is displayed until the
        caller calls ``matplotlib.pyplot.show()``.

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
    With ``results_folder=None`` and both figure options false, no figure is drawn.
    Figures that fail to draw or save are closed before the error propagates.
    """
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("steepest_descent", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        problem = OptimizationProblem(
            objective=objective,
            bounds=Bounds(np.array([-5.0, -5.0]), np.array([5.0, 5.0])),
            initial_design=np.array([[4.0, 3.0]]),
            name="Paraboloid",
        )
        result = steepest_descent(
            problem, options=LocalOptions(max_iterations=40) if options is None else options
        )
        # Independent checks: the gradient 2 * (x - target) vanishes at the minimum.
        gradient = 2.0 * (result.point - np.array(TARGET))
        print(result.status.value, result.point, result.objective_value)
        print(f"Analytic minimum {list(TARGET)} with objective 0")
        print(f"Distance to the minimum {np.linalg.norm(result.point - np.array(TARGET)):.2e}")
        print(f"Gradient norm at the returned point {np.linalg.norm(gradient):.2e}")
        print(f"Objective evaluations {result.counts.objective}")
        # The figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a figure is drawn, so a run
            # without figures does not pay their import time.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.point.plotting import (
                PlotResult,
                plot_point_line_search_progress,
                plot_point_optimization_results,
            )

            # Interactive mode (plt.ion(), for example in IPython with a window backend) displays
            # a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            with plt.ioff():
                # The library views draw on pyplot figures, so plt.show() can display them.
                try:
                    dashboard = plot_point_optimization_results(result)
                    figures.append(dashboard.figure)
                    line_search = plot_point_line_search_progress(result, 0)
                    if not isinstance(line_search, PlotResult):
                        raise TypeError("a static line-search view must return a PlotResult")
                    figures.append(line_search.figure)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(dashboard.figure, archive.path / "dashboard.png")
                        save_figure(line_search.figure, archive.path / "line_search.png")
                except BaseException:
                    # Figures that fail to draw or save do not stay open.
                    for figure in figures:
                        plt.close(figure)
                    raise
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Minimize a paraboloid with steepest descent, record the run below RESULTS in the "
            "current folder, and show its figures."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure files"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure windows")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
