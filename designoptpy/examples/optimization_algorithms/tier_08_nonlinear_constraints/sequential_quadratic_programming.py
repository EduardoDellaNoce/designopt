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

In solve().history[0].line_search.iterations, find the trial with step_size
equal to one. How does its merit compare with the accepted trial?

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


def solve() -> SqpResult:
    """Project the target onto the first tangent and check the accepted step."""
    problem = OptimizationProblem.from_bounds(
        _cost,
        [0.5, 0.5],
        [-2.0, -2.0],
        [3.0, 2.0],
        constraints=NonlinearConstraints(inequality=_circle),
    )
    result = sequential_quadratic_programming(problem)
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
    return result


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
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
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        result = solve()
        print(result.status.value, result.point, "Cost", result.objective_value)
        print("Iterations", result.n_iterations, "Objective evaluations", result.counts.objective)
        if folder is not None or show_figures or keep_figures:
            _show_run(result, folder, show_figures, keep_figures)
        return result


def _show_run(result: SqpResult, folder: Path | None, show: bool, keep: bool) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.point import plotting as plots

    method = "Sequential quadratic programming"
    existing = set(plt.get_fignums())
    try:
        with plt.ioff():
            views = {
                "summary": plots.plot_results(result),
                "contour": plots.plot_point_optimization_contour_2d(
                    result.problem.objective, result.problem.bounds
                ),
                "dashboard": plots.plot_point_optimization_results(result),
                "progress": plots.plot_objective_value_progress_nd(result, algorithm=method),
                "constraints": plots.plot_constraint_optimization_progress(
                    result, optimization_method=method
                ),
            }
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
