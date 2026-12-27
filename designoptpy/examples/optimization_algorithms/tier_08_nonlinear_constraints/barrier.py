# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Why does a log barrier leave a gap?

Minimize half the squared distance to (2, 0) on the unit disk.
The nearest point is (1, 0), with cost 0.5. The residual
c = x² + y² - 1 is positive outside the disk.

The barrier adds -mu log(-c) to the cost for c < 0. Each inner search
finds its lowest value at y = 0 for fixed x. On that axis the slope
is x - 2 + 2 mu x / (1 - x²). At mu = 1 the zero lies between 0 and 1.
The barrier weakens as mu falls. Each new minimum moves closer to the
circle. The finite-difference step must fit inside the remaining gap.
See :mod:`designoptpy.point.methods.penalty_barrier`.

Compare run().history[0].point with run(initial_factor=0.5).history[0].point.
Which starts closer to the circle? Look for the shrinking gap in progress.png.

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip the run folder. After import, run(keep_figures=True)
leaves the views open for inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.point import (
    ConstrainedOptimizationResult,
    NonlinearConstraints,
    OptimizationProblem,
    PenaltyIteration,
    PenaltyOptions,
    QuasiNewtonOptions,
    penalty_barrier,
    quasi_newton,
)


def _cost(points: FloatArray) -> FloatArray:
    """Return half the squared distance to (2, 0) per row."""
    return ((points[:, 0] - 2.0) ** 2 + points[:, 1] ** 2) / 2


def _circle(points: FloatArray) -> FloatArray:
    """Return one signed residual per row. Positive values are outside the disk."""
    return points[:, 0] ** 2 + points[:, 1] ** 2 - 1


def run(
    *,
    initial_factor: float = 1.0,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> ConstrainedOptimizationResult:
    """Run the lesson and optionally draw the recorded steps.

    Parameters
    ----------
    initial_factor : float
        Positive initial value of mu.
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
        Complete outer run, including each inner quasi-Newton search.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("barrier", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(
            _cost,
            [0.5, 0.5],
            [-2.0, -2.0],
            [3.0, 2.0],
            constraints=NonlinearConstraints(inequality=_circle),
        )
        inner = partial(
            quasi_newton,
            options=QuasiNewtonOptions(
                objective_tolerance=1e-12, gradient_step=1e-8, use_relative_step_size=False
            ),
        )
        # Quasi-Newton rejects trials outside the open barrier domain.
        inner.supports_infinite_objective = True  # type: ignore[attr-defined]
        result = penalty_barrier(
            problem,
            base_optimizer=inner,
            options=PenaltyOptions(initial_penalty_factor=initial_factor),
            barrier=True,
        )
        explain_steps(initial_factor, result)
        check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(initial_factor: float, result: ConstrainedOptimizationResult) -> None:
    """Trace the decisions and check the recorded result."""
    # Bisection brackets the unique zero of the increasing slope on this interval.
    low, high = 0.0, 1.0
    for _ in range(40):
        x = (low + high) / 2
        slope = x - 2 + 2 * initial_factor * x / (1 - x * x)
        if slope < 0:
            low = x
        else:
            high = x
    print("Predicted first minimum", [(low + high) / 2, 0.0], "Recorded", result.history[0].point)
    for step in result.history[:3]:
        assert isinstance(step, PenaltyIteration)
        print("Factor", step.penalty_factor, "Circle residual", _circle(step.point[None, :])[0])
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

    method = "Log barrier"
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
