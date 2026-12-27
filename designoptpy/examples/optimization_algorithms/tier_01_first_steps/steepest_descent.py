# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Why does steepest descent zigzag on an elliptical bowl?

Start at (-3, 1). The gradient (-8, -8) points uphill. The direction (8, 8)
gives the fastest local decrease per unit distance. The minimum (1, 2) lies
along (4, 1) instead. The cost (x - 1)² + 4(y - 2)² along (8, 8) becomes
20 - 128 t + 320 t². Its minimum is at t = 0.2. The first step crosses y = 2.
At an exact interior line minimum the new gradient is perpendicular to the
old direction. Each turn sends the next step back across the valley.

Try changing the start to (-3, 2). Why does one step now suffice?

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
    GradientOptimizationResult,
    LocalOptions,
    OptimizationProblem,
    steepest_descent,
)
from designoptpy.point.results import GradientIteration


def bowl_cost(points: FloatArray) -> FloatArray:
    """Return one squared distance per row, with four times the weight on y."""
    x, y = points[:, 0], points[:, 1]
    return np.asarray((x - 1) ** 2 + 4 * (y - 2) ** 2, dtype=float)


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> GradientOptimizationResult:
    """Run the lesson and check the returned design against the known minimum.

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
    GradientOptimizationResult
        Full bowl run, including the accepted steps and trial evaluations.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("steepest_descent", results_folder=Path(results_folder))
    ) as archive:
        bowl = OptimizationProblem(
            objective=bowl_cost,
            bounds=Bounds(np.full(2, -5.0), np.full(2, 5.0)),
            initial_design=np.array([[-3.0, 1.0]]),
            name="Elliptical bowl",
        )
        # Let the gradient test decide convergence when cost changes become small.
        result = steepest_descent(bowl, options=LocalOptions(objective_tolerance=1e-12))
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


def explain_steps(result: GradientOptimizationResult) -> None:
    """Trace the decisions and check the recorded result."""
    first = result.history[0]
    assert isinstance(first, GradientIteration)
    # For the initial direction, solve slope + curvature * t = 0.
    x, y = first.starting_point
    dx, dy = first.search_direction
    slope = 2 * (x - 1) * dx + 8 * (y - 2) * dy
    curvature = 2 * dx**2 + 8 * dy**2
    print("Downhill direction", first.search_direction)
    if curvature > 0:
        print(f"Predicted step from the line derivative = {-slope / curvature:.6g}")
    print(f"Recorded step t = {first.step_size:.6g}. First design", first.point)
    print(
        "First accepted y values",
        [round(float(s.point[1]), 4) for s in result.history[:4]],
    )


def check_solution(result: GradientOptimizationResult) -> None:
    """Compare the full run with the reference solution."""
    target = np.array([1.0, 2.0])
    cost = bowl_cost(result.point[None, :])[0]
    print(result.status.value, result.point, f"Cost {cost:.5g} (minimum 0)")
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print(f"{result.n_iterations} iterations, {result.counts.objective} objective evaluations")


def plot_run(
    result: GradientOptimizationResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""

    from designoptpy.point import plotting as plots

    method = "Steepest descent"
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
            plots.plot_objective_value_progress_nd(
                result,
                algorithm=method,
                use_design_space_as_axis_limits=False,
                contour_use_design_space_limits=False,
                animate=animate,
            ),
        )
        record("gradient_norm", plots.plot_gradients(result, optimization_method=method))
        record(
            "directions",
            plots.plot_point_gradient_progress(result, optimization_method=method, animate=animate),
        )
        record("line_search", plots.plot_point_line_search_progress(result, 0, animate=animate))
        record("trial_order", plots.plot_line_search(result, 0, optimization_method=method))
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
