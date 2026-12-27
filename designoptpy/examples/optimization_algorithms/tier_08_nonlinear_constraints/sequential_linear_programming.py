# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How much can a linear model promise on a curved disk?

Minimize half the squared distance to (2, 0) on the unit disk.
The nearest point is (1, 0), with cost 0.5. The residual
c = x² + y² - 1 is positive outside the disk.

At (0.5, 0.5) the cost gradient is (-1.5, 0.5). The linear model
therefore favors increasing x and decreasing y. The move box limits
each change to 0.5. The corner step (0.5, -0.5) satisfies the
linear constraint dx + dy <= 0.5 and predicts a cost decrease of 1.
The true cost falls by 0.75. Its curvature accounts for the difference.
See :mod:`designoptpy.point.methods.sequential_linear_programming`.

Try solve(move_limit=0.25). How much of the predicted decrease
survives? Compare the number of linear subproblems.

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
    SlpIteration,
    SlpOptions,
    SlpResult,
    sequential_linear_programming,
)


def _cost(points: FloatArray) -> FloatArray:
    """Return half the squared distance to (2, 0) per row."""
    return ((points[:, 0] - 2.0) ** 2 + points[:, 1] ** 2) / 2


def _circle(points: FloatArray) -> FloatArray:
    """Return one signed residual per row. Positive values are outside the disk."""
    return points[:, 0] ** 2 + points[:, 1] ** 2 - 1


def solve(*, move_limit: float = 0.5) -> SlpResult:
    """Compare the predicted and actual decreases in the first move box.

    Parameters
    ----------
    move_limit : float
        Relative move limit. Use 0.25 or 0.5 to keep the first trial feasible.

    Returns
    -------
    SlpResult
        Accepted steps with the predicted and actual merit reductions.
    """
    problem = OptimizationProblem.from_bounds(
        _cost,
        [0.5, 0.5],
        [-2.0, -2.0],
        [3.0, 2.0],
        constraints=NonlinearConstraints(inequality=_circle),
    )
    result = sequential_linear_programming(problem, options=SlpOptions(move_limit=move_limit))
    first = result.history[0]
    assert isinstance(first, SlpIteration)
    step = np.array([move_limit, -move_limit])
    gradient = np.array([-1.5, 0.5])
    prediction = -gradient @ step
    print("Predicted corner step", step, "Recorded", first.step)
    print("Linear decrease", prediction, "Recorded", first.predicted_merit_reduction)
    print(
        "Cost decrease with curvature",
        prediction - step @ step / 2,
        "Recorded merit decrease",
        first.actual_merit_reduction,
    )
    point = result.point[None, :]
    print("Circle residual", _circle(point)[0], "Cost minus 0.5", _cost(point)[0] - 0.5)
    print("Distance to (1, 0)", np.linalg.norm(result.point - [1.0, 0.0]))
    return result


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> SlpResult:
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
    SlpResult
        Full run with the linear subproblems and merit reductions.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("sequential_linear_programming", results_folder=Path(results_folder))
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


def _show_run(result: SlpResult, folder: Path | None, show: bool, keep: bool) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.point import plotting as plots

    method = "Sequential linear programming"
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
