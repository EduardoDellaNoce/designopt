# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How does remembering one direction avoid the zigzag?

Minimize (x - 1)² + 4(y - 2)² from (-3, 1). Compare with steepest descent. Both methods first reach
(-1.4, 2.6). Fletcher-Reeves divides the new squared gradient norm by the
previous one. The ratio β = 0.36 puts part of the old direction back into
the new one. The two directions are conjugate. Their inner product weighted
by the Hessian is zero. The second exact line search therefore preserves
the first minimization. This two-step result depends on the quadratic
and exact arithmetic. It is not a general iteration bound for nonlinear costs.

Try starting at (-3, 0). Does the second direction still point at (1, 2)?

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
    ConjugateGradientOptions,
    GradientOptimizationResult,
    OptimizationProblem,
    conjugate_gradient,
)
from designoptpy.point.methods.conjugate_gradient import ConjugateGradientIteration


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
        else RunArchive("conjugate_gradient", results_folder=Path(results_folder))
    ) as archive:
        bowl = OptimizationProblem(
            objective=bowl_cost,
            bounds=Bounds(np.full(2, -5.0), np.full(2, 5.0)),
            initial_design=np.array([[-3.0, 1.0]]),
            name="Elliptical bowl",
        )
        # Let the gradient test decide convergence when cost changes become small.
        result = conjugate_gradient(
            bowl, options=ConjugateGradientOptions(objective_tolerance=1e-12)
        )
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
    first, second = result.history[:2]
    assert isinstance(first, ConjugateGradientIteration)
    assert isinstance(second, ConjugateGradientIteration)
    beta = (second.gradient @ second.gradient) / (first.gradient @ first.gradient)
    direction = -second.gradient + beta * first.search_direction
    print("First design", first.point)
    print("Recorded second direction", second.search_direction)
    print(f"Fletcher-Reeves ratio {beta:.6g}. Recorded weight {second.effective_coefficient:.6g}.")
    print("Steepest direction", -second.gradient, "Conjugate direction", direction)
    print(
        "Hessian-weighted inner product", first.search_direction @ np.diag([2.0, 8.0]) @ direction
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

    method = "Conjugate gradient"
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
