# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How does one saved step change the next direction?

Limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) stores recent
displacements s and gradient changes y. Each pair describes curvature
along one displacement. The two-loop recursion applies an approximate
inverse Hessian to a gradient without storing a dense matrix.

On the bowl, Armijo backtracking accepts the displacement (2, 2).
The gradient changes by (4, 16). For this one pair, remove a multiple
of y from the new gradient, scale the remainder, and add a multiple
of s. Negate the result to obtain the second direction.

Follow the curved Rosenbrock valley with room for two pairs.
Try memory_size=1. How many more line searches does the valley need?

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
    LimitedMemoryBFGSIteration,
    LimitedMemoryBFGSOptions,
    OptimizationProblem,
    limited_memory_bfgs,
)


def bowl_cost(points: FloatArray) -> FloatArray:
    """Return one squared distance per row, with four times the weight on y."""
    x, y = points[:, 0], points[:, 1]
    return np.asarray((x - 1) ** 2 + 4 * (y - 2) ** 2, dtype=float)


def rosenbrock(points: FloatArray) -> FloatArray:
    """Return the Rosenbrock cost of each row. Both squares vanish at (1, 1)."""
    x, y = points[:, 0], points[:, 1]
    return np.asarray((1 - x) ** 2 + 100 * (y - x**2) ** 2, dtype=float)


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
        Full valley run, including the accepted steps and trial evaluations.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("limited_memory_bfgs", results_folder=Path(results_folder))
    ) as archive:
        options = LimitedMemoryBFGSOptions(memory_size=2)
        valley = OptimizationProblem(
            objective=rosenbrock,
            bounds=Bounds(np.zeros(2), np.full(2, 1.5)),
            initial_design=np.array([[0.1, 0.5]]),
            name="Rosenbrock valley",
        )
        result = limited_memory_bfgs(valley, options=options)
        explain_steps(options, result)
        check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(options: LimitedMemoryBFGSOptions, result: GradientOptimizationResult) -> None:
    """Trace the decisions and check the recorded result."""
    bowl = OptimizationProblem(
        objective=bowl_cost,
        bounds=Bounds(np.full(2, -5.0), np.full(2, 5.0)),
        initial_design=np.array([[-3.0, 1.0]]),
        name="Elliptical bowl",
    )
    example = limited_memory_bfgs(bowl, options=options)
    first, second = example.history[:2]
    assert isinstance(first, LimitedMemoryBFGSIteration)
    assert isinstance(second, LimitedMemoryBFGSIteration)
    s = first.point - first.starting_point
    y = second.gradient - first.gradient
    curvature = s @ y
    # Each loop has one term because only one step has been taken.
    alpha = (s @ second.gradient) / curvature
    remainder = second.gradient - alpha * y
    scale = curvature / (y @ y)
    scaled = scale * remainder
    beta = (y @ scaled) / curvature
    direction = -(scaled + (alpha - beta) * s)
    print("Bowl displacement", s, "Gradient change", y)
    print(f"Curvature {curvature:.6g}. Initial inverse scale {scale:.6g}.")
    print("One-pair direction", direction, "Recorded", second.search_direction)
    sizes = [
        step.next_memory_size
        for step in result.history[:5]
        if isinstance(step, LimitedMemoryBFGSIteration)
    ]
    print("Stored pairs after each of the first valley steps", sizes)


def check_solution(result: GradientOptimizationResult) -> None:
    """Compare the full run with the reference solution."""
    target = np.array([1.0, 1.0])
    cost = rosenbrock(result.point[None, :])[0]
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

    method = "Limited-memory BFGS"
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
        record("line_search", plots.plot_point_line_search_progress(result, 1, animate=animate))
        record("trial_order", plots.plot_line_search(result, 1, optimization_method=method))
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
