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

Compare solve().history[0].point with solve(initial_factor=0.5).history[0].point.
Which starts closer to the circle? Look for the shrinking gap in progress.png.

Run this file directly. Use --no-show to save the figures without windows.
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


def solve(*, initial_factor: float = 1.0) -> ConstrainedOptimizationResult:
    """Start with a finite positive factor and compare the first inner minimum.

    Parameters
    ----------
    initial_factor : float
        Positive initial value of mu.

    Returns
    -------
    ConstrainedOptimizationResult
        Outer steps with the original objective and residuals.
    """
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
        Complete outer run, including each inner quasi-Newton search.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("barrier", results_folder=Path(results_folder))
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

    method = "Log barrier"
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
