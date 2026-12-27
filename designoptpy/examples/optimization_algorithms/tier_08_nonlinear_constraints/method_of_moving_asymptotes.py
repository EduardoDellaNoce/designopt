# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Why do the asymptotes move closer after a reversal?

Minimize half the squared distance to (2, 0) on the unit disk.
The nearest point is (1, 0), with cost 0.5. The residual
c = x² + y² - 1 is positive outside the disk.

The method of moving asymptotes approximates cost and constraints
with reciprocal terms. Each term has a pole where it grows without bound.
At (0.5, 0) the x slope of c is 1. With poles a distance d away,
the leading term for a step t is d t / (d - t). It has the same slope
at zero. A small symmetric term adds curvature without changing that slope.

The first trial satisfies the model but violates the actual constraint.
The next step reverses direction. The third model pulls its poles closer
to increase curvature and discourage further oscillation.
See :mod:`designoptpy.point.methods.method_of_moving_asymptotes`.

Try solve(initial_fraction=0.5). Does the first trial move less?
Compare the first three upper_asymptote values in solve().history.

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
    ConstrainedOptimizationResult,
    MmaIteration,
    MmaOptions,
    NonlinearConstraints,
    OptimizationProblem,
    method_of_moving_asymptotes,
)


def _cost(points: FloatArray) -> FloatArray:
    """Return half the squared distance to (2, 0) per row."""
    return ((points[:, 0] - 2.0) ** 2 + points[:, 1] ** 2) / 2


def _circle(points: FloatArray) -> FloatArray:
    """Return one signed residual per row. Positive values are outside the disk."""
    return points[:, 0] ** 2 + points[:, 1] ** 2 - 1


def solve(*, initial_fraction: float = 1.0) -> ConstrainedOptimizationResult:
    """Compare the first reciprocal model with the actual circle.

    Parameters
    ----------
    initial_fraction : float
        Positive initial pole distance in units of the box width.

    Returns
    -------
    ConstrainedOptimizationResult
        Recorded approximations and accepted designs.
    """
    problem = OptimizationProblem.from_bounds(
        _cost,
        [0.5, 0.0],
        [-2.0, -2.0],
        [3.0, 2.0],
        constraints=NonlinearConstraints(inequality=_circle),
    )
    options = MmaOptions(initial_asymptote_fraction=initial_fraction)
    result = method_of_moving_asymptotes(problem, options=options)
    first = result.history[0]
    assert isinstance(first, MmaIteration)
    # Symmetry keeps y at zero. Rebuild the regularized model along x.
    distance = 5 * initial_fraction
    t = first.point[0] - 0.5
    common = 0.001 + options.raa0 / 5
    symmetric = 2 * common * distance * t**2 / (distance**2 - t**2)
    model = -0.75 + distance * t / (distance - t) + symmetric
    print("First model residual", model, "Actual", _circle(first.point[None, :])[0])
    for step in result.history[:3]:
        assert isinstance(step, MmaIteration)
        print(
            "Pole spacing",
            step.upper_asymptote[0] - step.lower_asymptote[0],
            "Trial x",
            step.point[0],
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
) -> ConstrainedOptimizationResult:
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
    ConstrainedOptimizationResult
        Full run with reciprocal models and asymptote locations.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("method_of_moving_asymptotes", results_folder=Path(results_folder))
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


def _show_run(
    result: ConstrainedOptimizationResult, folder: Path | None, show: bool, keep: bool
) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.point import plotting as plots

    method = "Method of moving asymptotes"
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
