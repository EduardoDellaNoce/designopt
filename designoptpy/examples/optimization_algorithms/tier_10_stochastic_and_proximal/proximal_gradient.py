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

Try solve(curvature=1). How many iterations does the solver need?
Compare the final smooth gradient with the gradient mapping norm.

Run this file directly. Use --no-show to save the figures without windows.
Use --no-save to skip the run folder. After import, run(keep_figures=True)
leaves the views open for inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from designoptpy.core.io import RunArchive
from designoptpy.point import (
    CompositeProblem,
    ProximalGradientOptions,
    ProximalGradientResult,
    prox_l1,
    proximal_gradient,
)


def solve(*, curvature: float = 2.0) -> ProximalGradientResult:
    """Predict the first thresholded point and solve the composite problem.

    Parameters
    ----------
    curvature : float
        Positive finite initial curvature with finite reciprocal.
        Backtracking can increase it.

    Returns
    -------
    ProximalGradientResult
        Accepted designs and stationarity evidence for the composite objective.
    """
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
    if not result.history:
        print(result.status.value, result.message)
        return result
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
    return result


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ProximalGradientResult:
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
    ProximalGradientResult
        Full run with the recorded decisions.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("proximal_gradient", results_folder=Path(results_folder))
    ) as archive:
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        result = solve()
        if folder is not None or show_figures or keep_figures:
            _show_run(result, folder, show_figures, keep_figures)
        return result


def _show_run(result: ProximalGradientResult, folder: Path | None, show: bool, keep: bool) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.point import plotting as plots

    method = "Proximal gradient"
    existing = set(plt.get_fignums())
    try:
        with plt.ioff():
            views = {
                "summary": plots.plot_results(result),
                "dashboard": plots.plot_point_optimization_results(
                    result,
                    use_design_space_as_axis_limits=False,
                    contour_use_design_space_limits=False,
                ),
                "progress": plots.plot_objective_value_progress_nd(
                    result,
                    algorithm=method,
                    use_design_space_as_axis_limits=False,
                    contour_use_design_space_limits=False,
                ),
            }
            for number, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
                views[f"variable_{number}"] = view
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
