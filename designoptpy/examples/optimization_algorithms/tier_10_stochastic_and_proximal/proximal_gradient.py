# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Why does a proximal step set one coordinate exactly to zero?

Minimize half the squared distance to (3, -0.5) plus |x| + |y|.
The absolute values have corners at zero. The iterative shrinkage-thresholding
algorithm (ISTA) takes a gradient step on the smooth term. Its proximal
step handles the absolute values exactly. For a forward coordinate z
and a step size t, this step minimizes (u - z)^2 / (2t) + |u|.
The solution moves z toward zero by t and stops if it reaches zero.
This rule is called soft thresholding.

At t = 1, the proximal subproblem equals the original problem, up to
a constant. Its solution is (2, 0). The run uses t = 1/2 so the first
coordinate approaches 2 over several steps.

Try run(curvature=1). How many iterations does the solver need?
Compare the final smooth gradient with the gradient mapping norm.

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
    CompositeProblem,
    ProximalGradientOptions,
    ProximalGradientResult,
    prox_l1,
    proximal_gradient,
)


def run(
    *,
    curvature: float = 2.0,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> ProximalGradientResult:
    """Run the lesson and optionally draw the recorded steps.

    Parameters
    ----------
    curvature : float
        Positive finite initial curvature with finite reciprocal.
        Backtracking can increase it.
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
    ProximalGradientResult
        Full run with the recorded decisions.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("proximal_gradient", results_folder=Path(results_folder))
    ) as archive:
        target = np.array([3.0, -0.5])
        problem = CompositeProblem(
            smooth=lambda x: 0.5 * np.sum((x - target) ** 2, axis=1),
            smooth_gradient=lambda x: x - target,
            prox=prox_l1,
            nonsmooth_value=lambda x: np.sum(np.abs(x), axis=1),
            initial_design=np.zeros(2),
        )
        options = ProximalGradientOptions(acceleration="none", initial_lipschitz=curvature)
        result = proximal_gradient(problem, options=options)
        explain_steps(result, problem, target)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(
    result: ProximalGradientResult, problem: CompositeProblem, target: FloatArray
) -> None:
    """Trace the decisions and check the recorded result."""
    if not result.history:
        print(result.status.value, result.message)
        return
    first = result.history[0]
    step = 1 / first.lipschitz
    start = problem.initial_design
    forward = start - step * (start - target)
    predicted = np.sign(forward) * np.maximum(abs(forward) - step, 0.0)
    print("Smooth step reaches", forward, "Threshold", step)
    print("After shrinkage", predicted, "Recorded", first.point)
    print("Final smooth gradient", result.point - target, "Mapping norm", result.mapping_norm)

    minimum = np.array([2.0, 0.0])
    print(result.status.value, result.point, "Cost", result.objective_value)
    print(f"Distance to {minimum} = {np.linalg.norm(result.point - minimum):.3g}")
    print("Iterations", result.n_iterations, "Objective evaluations", result.counts.objective)


def plot_run(
    result: ProximalGradientResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""

    from designoptpy.point import plotting as plots

    method = "Proximal gradient"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record(
            "dashboard",
            plots.plot_point_optimization_results(
                result,
                use_design_space_as_axis_limits=False,
                contour_use_design_space_limits=False,
            ),
        )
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
        for number, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{number}", view)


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
