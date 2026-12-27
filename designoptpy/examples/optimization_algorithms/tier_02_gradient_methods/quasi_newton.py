# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How much curvature can one step reveal?

The Broyden-Fletcher-Goldfarb-Shanno (BFGS) update learns an inverse
Hessian from changes in the gradient. Start with the identity matrix.
The first direction on the bowl is the steepest direction. After moving
by s, the gradient changes by y. The updated matrix H satisfies H y = s.
This secant equation fixes its action on y alone. Compare H with the true
inverse Hessian diag(1/2, 1/8).

Now follow the Rosenbrock valley y = x² toward (1, 1). A strong Wolfe
line search checks decrease and curvature to support each update.
Try the Davidon-Fletcher-Powell update ("dfp") on the valley. Compare the paths.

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
    OptimizationProblem,
    QuasiNewtonOptions,
    quasi_newton,
    strong_wolfe_search,
)
from designoptpy.point.methods.quasi_newton import QuasiNewtonIteration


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
        else RunArchive("quasi_newton", results_folder=Path(results_folder))
    ) as archive:
        valley = OptimizationProblem(
            objective=rosenbrock,
            bounds=Bounds(np.zeros(2), np.full(2, 1.5)),
            initial_design=np.array([[0.1, 0.5]]),
            name="Rosenbrock valley",
        )
        result = quasi_newton(
            valley,
            options=QuasiNewtonOptions(objective_tolerance=1e-12),
            line_search=strong_wolfe_search,
        )
        explain_steps()
        check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps() -> None:
    """Trace the decisions and check the recorded result."""
    bowl = OptimizationProblem(
        objective=bowl_cost,
        bounds=Bounds(np.full(2, -5.0), np.full(2, 5.0)),
        initial_design=np.array([[-3.0, 1.0]]),
        name="Elliptical bowl",
    )
    example = quasi_newton(bowl)
    first, second = example.history[:2]
    assert isinstance(first, QuasiNewtonIteration)
    assert isinstance(second, QuasiNewtonIteration)
    displacement = first.point - first.starting_point
    change = second.gradient - first.gradient
    print("Learned inverse Hessian on the bowl", second.inverse_hessian, sep="\n")
    print("Predicted displacement", second.inverse_hessian @ change, "Recorded", displacement)
    print("Exact inverse Hessian", np.diag([0.5, 0.125]), sep="\n")
    print("Second direction", second.search_direction)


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

    method = "Quasi-Newton (BFGS)"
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
        first = result.history[0]
        assert isinstance(first, QuasiNewtonIteration) and first.line_search is not None
        record("wolfe", plots.plot_wolfe_conditions(first.line_search))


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
