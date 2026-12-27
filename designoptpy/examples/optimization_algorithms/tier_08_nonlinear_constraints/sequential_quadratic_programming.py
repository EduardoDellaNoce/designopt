# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Why does the first quadratic step stop short?

Minimize half the squared distance to (2, 0) on the unit disk.
The nearest point is (1, 0), with cost 0.5. The residual
c = x² + y² - 1 is positive outside the disk.

The initial quadratic model matches the objective. Linearizing the
circle at (0.5, 0.5) gives x + y <= 1.5. The closest point to (2, 0)
in this half-plane is (1.75, -0.25). It lies outside the disk.
The line search weighs the cost against the violation. It takes only
part of the proposed step. The next model uses the new tangent.
See :mod:`designoptpy.point.methods.sequential_quadratic_programming`.

In run().history[0].line_search.iterations, find the trial with step_size
equal to one. How does its merit compare with the accepted trial?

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
    NonlinearConstraints,
    OptimizationProblem,
    SqpIteration,
    SqpResult,
    sequential_quadratic_programming,
)


def _cost(points: FloatArray) -> FloatArray:
    """Return half the squared distance to (2, 0) per row."""
    return ((points[:, 0] - 2.0) ** 2 + points[:, 1] ** 2) / 2


def _circle(points: FloatArray) -> FloatArray:
    """Return one signed residual per row. Positive values are outside the disk."""
    return points[:, 0] ** 2 + points[:, 1] ** 2 - 1


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> SqpResult:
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
    SqpResult
        Quadratic steps, merit line searches and constraint multipliers.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("sequential_quadratic_programming", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(
            _cost,
            [0.5, 0.5],
            [-2.0, -2.0],
            [3.0, 2.0],
            constraints=NonlinearConstraints(inequality=_circle),
        )
        result = sequential_quadratic_programming(problem)
        explain_steps(result)
        check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(result: SqpResult) -> None:
    """Trace the decisions and check the recorded result."""
    first = result.history[0]
    assert isinstance(first, SqpIteration)
    normal = np.array([1.0, 1.0])
    target = np.array([2.0, 0.0])
    projection = target - (normal @ target - 1.5) / (normal @ normal) * normal
    print("Model minimum", projection, "Recorded", first.starting_point + first.search_direction)
    print("Circle residual at model minimum", _circle(projection[None, :])[0])
    print("Accepted fraction", first.step_size, "Residual", _circle(first.point[None, :])[0])
    point = result.point[None, :]
    print("Circle residual", _circle(point)[0], "Cost minus 0.5", _cost(point)[0] - 0.5)
    print("Distance to (1, 0)", np.linalg.norm(result.point - [1.0, 0.0]))


def check_solution(result: SqpResult) -> None:
    """Compare the full run with the reference solution."""
    print(result.status.value, result.point, "Cost", result.objective_value)
    print("Iterations", result.n_iterations, "Objective evaluations", result.counts.objective)


def plot_run(
    result: SqpResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""

    from designoptpy.point import plotting as plots

    method = "Sequential quadratic programming"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record(
            "contour",
            plots.plot_point_optimization_contour_2d(
                result.problem.objective, result.problem.bounds
            ),
        )
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        record(
            "constraints",
            plots.plot_constraint_optimization_progress(
                result, optimization_method=method, animate=None if animate else False
            ),
        )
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
