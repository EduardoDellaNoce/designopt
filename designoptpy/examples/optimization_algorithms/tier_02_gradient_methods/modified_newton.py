# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Why does Newton need a safeguard in a curved valley?

The Hessian describes how the gradient changes with position. On the bowl,
divide the downhill components (8, 8) by the curvatures (2, 8). The Newton
direction (4, 1) takes us from (-3, 1) to (1, 2) in one unit step.

The Rosenbrock function bends the valley along y = x². Its minimum is (1, 1).
At (0.1, 0.5) the Hessian has a negative eigenvalue. Adding a positive shift
to the diagonal makes the local quadratic model curve upward in every direction.
A line search then decides how far to follow the resulting direction.

Try starting on the valley floor at (0.5, 0.25). Does the first step need a shift?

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
    Bounds,
    GradientOptimizationResult,
    ModifiedNewtonOptions,
    OptimizationProblem,
    modified_newton,
)
from designoptpy.point.methods.modified_newton import NewtonIteration


def bowl_cost(points: FloatArray) -> FloatArray:
    """Return one squared distance per row, with four times the weight on y."""
    x, y = points[:, 0], points[:, 1]
    return np.asarray((x - 1) ** 2 + 4 * (y - 2) ** 2, dtype=float)


def rosenbrock(points: FloatArray) -> FloatArray:
    """Return the Rosenbrock cost of each row. Both squares vanish at (1, 1)."""
    x, y = points[:, 0], points[:, 1]
    return np.asarray((1 - x) ** 2 + 100 * (y - x**2) ** 2, dtype=float)


def solve() -> GradientOptimizationResult:
    """Inspect the first direction on the bowl and return the full valley run."""
    bowl = OptimizationProblem(
        objective=bowl_cost,
        bounds=Bounds(np.full(2, -5.0), np.full(2, 5.0)),
        initial_design=np.array([[-3.0, 1.0]]),
        name="Elliptical bowl",
    )
    valley = OptimizationProblem(
        objective=rosenbrock,
        bounds=Bounds(np.zeros(2), np.full(2, 1.5)),
        initial_design=np.array([[0.1, 0.5]]),
        name="Rosenbrock valley",
    )
    example = modified_newton(bowl)
    step = example.history[0]
    assert isinstance(step, NewtonIteration)
    print("Bowl direction from the two curvatures", -step.gradient / np.array([2.0, 8.0]))
    print("Recorded Newton direction", step.search_direction, "First design", step.point)

    # Let the gradient test decide convergence when cost changes become small.
    result = modified_newton(valley, options=ModifiedNewtonOptions(objective_tolerance=1e-12))
    first = result.history[0]
    assert isinstance(first, NewtonIteration)
    smallest = np.linalg.eigvalsh(first.hessian)[0]
    print(
        f"Valley curvature {smallest:.5g} + shift {first.hessian_shift:.5g}"
        f" = {smallest + first.hessian_shift:.5g}"
    )
    print("Shifted direction", first.search_direction)
    return result


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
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

    Returns
    -------
    GradientOptimizationResult
        Full valley run, including the accepted steps and trial evaluations.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("modified_newton", results_folder=Path(results_folder))
    ) as archive:
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        result = solve()
        target = np.array([1.0, 1.0])
        cost = rosenbrock(result.point[None, :])[0]
        print(result.status.value, result.point, f"Cost {cost:.5g} (minimum 0)")
        print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
        print(f"{result.n_iterations} iterations, {result.counts.objective} objective evaluations")
        if folder is not None or show_figures or keep_figures:
            _show_run(result, folder, show_figures, keep_figures)
        return result


def _show_run(
    result: GradientOptimizationResult, folder: Path | None, show: bool, keep: bool
) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.point import plotting as plots

    method = "Modified Newton"
    existing = set(plt.get_fignums())
    try:
        with plt.ioff():
            views = {
                "summary": plots.plot_results(result),
                "contour": plots.plot_point_optimization_contour_2d(
                    result.problem.objective, result.problem.bounds
                ),
                "dashboard": plots.plot_point_optimization_results(result),
                "progress": plots.plot_objective_value_progress_nd(
                    result,
                    algorithm=method,
                    use_design_space_as_axis_limits=False,
                    contour_use_design_space_limits=False,
                ),
                "gradient_norm": plots.plot_gradients(result, optimization_method=method),
                "directions": plots.plot_point_gradient_progress(
                    result, optimization_method=method
                ),
                "line_search": plots.plot_point_line_search_progress(result, 0),
                "trial_order": plots.plot_line_search(result, 0, optimization_method=method),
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
