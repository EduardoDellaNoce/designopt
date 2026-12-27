# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How far can we trust a quadratic prediction?

A trust region limits the step length while the solver minimizes a local
quadratic model. Steihaug conjugate gradient follows a sequence of
directions until it solves the model sufficiently well, reaches the
radius or detects nonpositive curvature. In the last case the solver
can move to the boundary along the direction of negative curvature.

On the elliptical bowl the model is exact. The first downhill direction
(8, 8) reaches the unit circle before its line minimum. The measured
cost decrease matches the prediction. The radius doubles.
In the Rosenbrock valley the first model predicts a decrease, but the
trial increases the cost. The solver rejects it and tries a smaller radius.

Try initial_radius=0.25. Which trial does the valley accept first?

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
    OptimizationProblem,
    TrustRegionIteration,
    TrustRegionOptions,
    TrustRegionResult,
    trust_region,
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
) -> TrustRegionResult:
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
    TrustRegionResult
        Full valley run, including accepted and rejected trials.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("trust_region", results_folder=Path(results_folder))
    ) as archive:
        options = TrustRegionOptions(initial_radius=1.0, gradient_tolerance=1e-8)
        valley = OptimizationProblem(
            objective=rosenbrock,
            bounds=Bounds(np.zeros(2), np.full(2, 1.5)),
            initial_design=np.array([[0.1, 0.5]]),
            name="Rosenbrock valley",
        )
        result = trust_region(valley, options=options)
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


def explain_steps(options: TrustRegionOptions, result: TrustRegionResult) -> None:
    """Trace the decisions and check the recorded result."""
    bowl = OptimizationProblem(
        objective=bowl_cost,
        bounds=Bounds(np.full(2, -5.0), np.full(2, 5.0)),
        initial_design=np.array([[-3.0, 1.0]]),
        name="Elliptical bowl",
    )
    example = trust_region(bowl, options=options)
    first = example.history[0]
    assert isinstance(first, TrustRegionIteration)
    gradient = np.array([-8.0, -8.0])
    hessian = np.diag([2.0, 8.0])
    step = -options.initial_radius * gradient / np.linalg.norm(gradient)
    predicted = -(gradient @ step + step @ hessian @ step / 2)
    print("Bowl boundary step", step, "Recorded", first.search_direction)
    print(f"Predicted decrease {predicted:.6g}. Actual decrease {first.actual_reduction:.6g}.")
    print(f"Next radius {first.next_trust_radius:g}.")
    for trial in result.history[:2]:
        assert isinstance(trial, TrustRegionIteration)
        step = trial.trial_point - trial.starting_point
        predicted = -(trial.gradient @ step + step @ trial.hessian @ step / 2)
        start, end = rosenbrock(np.vstack((trial.starting_point, trial.trial_point)))
        ratio = (start - end) / predicted
        print("Valley trial", trial.trial_point, f"at radius {trial.trust_radius:g}")
        print(f"Decrease ratio {ratio:.5g}. Acceptance threshold {options.acceptance_threshold:g}.")
        print("Accepted", trial.step_accepted, "Retained design", trial.point)


def check_solution(result: TrustRegionResult) -> None:
    """Compare the full run with the reference solution."""
    target = np.array([1.0, 1.0])
    cost = rosenbrock(result.point[None, :])[0]
    print(result.status.value, result.point, f"Cost {cost:.5g} (minimum 0)")
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print(f"{result.n_iterations} iterations, {result.counts.objective} objective evaluations")


def plot_run(
    result: TrustRegionResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""

    from designoptpy.point import plotting as plots

    method = "Steihaug trust region"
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
