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

Try run(initial_fraction=0.5). Does the first trial move less?
Compare the first three upper_asymptote values in run().history.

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


def run(
    *,
    initial_fraction: float = 1.0,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> ConstrainedOptimizationResult:
    """Run the lesson and optionally draw the recorded steps.

    Parameters
    ----------
    initial_fraction : float
        Positive initial pole distance in units of the box width.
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
    ConstrainedOptimizationResult
        Full run with reciprocal models and asymptote locations.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("method_of_moving_asymptotes", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(
            _cost,
            [0.5, 0.0],
            [-2.0, -2.0],
            [3.0, 2.0],
            constraints=NonlinearConstraints(inequality=_circle),
        )
        options = MmaOptions(initial_asymptote_fraction=initial_fraction)
        result = method_of_moving_asymptotes(problem, options=options)
        explain_steps(result, initial_fraction, options)
        check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(
    result: ConstrainedOptimizationResult, initial_fraction: float, options: MmaOptions
) -> None:
    """Trace the decisions and check the recorded result."""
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


def check_solution(result: ConstrainedOptimizationResult) -> None:
    """Compare the full run with the reference solution."""
    print(result.status.value, result.point, "Cost", result.objective_value)
    print("Iterations", result.n_iterations, "Objective evaluations", result.counts.objective)


def plot_run(
    result: ConstrainedOptimizationResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""

    from designoptpy.point import plotting as plots

    method = "Method of moving asymptotes"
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
