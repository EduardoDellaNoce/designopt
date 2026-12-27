# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""What changes after a quadratic step reaches a bound?

Minimize half the squared distance to (4, 3) on -1 <= x <= 2 and
-1 <= y <= 1. The nearest point is (2, 1), with cost 4.
The active set contains the bounds that hold with equality.
From the origin the unconstrained step is (4, 3). The y bound stops
the step after one third. The x bound would allow half.

Fixing y at 1 leaves a horizontal search toward x = 4. The next step
reaches x = 2. At the corner, positive upper-bound multipliers (2, 2)
balance the gradient. Convexity makes this a global minimum.
See :mod:`designoptpy.point.methods.active_set` for the working set.

Try run(start=(0., 1.)). Which step disappears? Compare the recorded
designs with the path in progress.png from the original start.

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
    Bounds,
    QuadraticProgram,
    QuadraticProgrammingResult,
    solve_quadratic_program,
)


def run(
    *,
    start: tuple[float, float] = (0.0, 0.0),
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> QuadraticProgrammingResult:
    """Run the lesson and optionally draw the recorded steps.

    Parameters
    ----------
    start : tuple of float
        Initial (x, y) with -1 < x <= 2 and -1 < y <= 1.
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
    QuadraticProgrammingResult
        Full run from the origin with the final bound multipliers.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("active_set", results_folder=Path(results_folder))
    ) as archive:
        target = np.array([4.0, 3.0])
        upper = np.array([2.0, 1.0])
        program = QuadraticProgram(
            quadratic=np.eye(2) / 2,
            linear=-target,
            constant=12.5,
            bounds=Bounds(np.array([-1.0, -1.0]), upper),
        )
        result = solve_quadratic_program(program, start)
        explain_steps(start, upper, target, result)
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
    start: tuple[float, float],
    upper: FloatArray,
    target: FloatArray,
    result: QuadraticProgrammingResult,
) -> None:
    """Trace the decisions and check the recorded result."""
    # A coordinate already on its upper bound stays fixed for this target.
    origin = np.array(start)
    free = origin < upper
    direction = np.where(free, target - origin, 0.0)
    if np.any(free):
        fraction = np.min((upper - origin)[free] / direction[free])
        print(
            "Predicted first stop",
            origin + fraction * direction,
            "Recorded",
            result.history[0].point,
        )
    for step in result.history:
        print("Design", step.point, "Upper bounds active", np.isclose(step.point, upper))
    x = result.point
    print("Largest violation", max(0.0, np.max(x - upper), np.max(-1.0 - x)))
    print("Cost above 4", np.sum((x - target) ** 2) / 2 - 4)
    print("Stationarity residual with multipliers (2, 2)", x - target + [2.0, 2.0])
    print("Recorded multipliers", result.inequality_multipliers)


def check_solution(result: QuadraticProgrammingResult) -> None:
    """Compare the full run with the reference solution."""
    print(result.status.value, result.point, "Cost", result.objective_value)
    print("Iterations", result.n_iterations)


def plot_run(
    result: QuadraticProgrammingResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""

    from designoptpy.point import plotting as plots

    method = "Active set"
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
