# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How does damping rescue an overambitious linear prediction?

As in the Gauss-Newton lesson, fit x² to 3 and 5 and y to 1.
The mean target for x² is 4. Starting from (0.25, 0) leads to (2, 1).
The opposing residuals give a minimum cost of one.

Levenberg-Marquardt adds a penalty proportional to the squared step length.
Its coefficient is the damping. Compare the predicted decrease in the
original linearized fit with the decrease in the true cost. Poor agreement
increases the damping. A rejected trial leaves the current design in place.
In gradient_norm.png a zero step size marks such a rejection.

Try solve(damping=2.0). Compare the first trial and the total work.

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
    LeastSquaresProblem,
    LevenbergMarquardtIteration,
    LevenbergMarquardtOptions,
    LevenbergMarquardtResult,
    levenberg_marquardt,
)


def residuals(points: FloatArray) -> FloatArray:
    """Return two errors in x² and one error in y for each design row."""
    x, y = points.T
    return np.column_stack((x**2 - 3, x**2 - 5, y - 1))


def jacobian(point: FloatArray) -> FloatArray:
    """Return the derivative of each residual in a separate row."""
    return np.array([[2 * point[0], 0.0], [2 * point[0], 0.0], [0.0, 1.0]])


def solve(damping: float = 0.1) -> LevenbergMarquardtResult:
    """Fit the measurements and compare the first predicted and actual decreases.

    Parameters
    ----------
    damping : float
        Initial damping in [1e-15, 1e15].

    Returns
    -------
    LevenbergMarquardtResult
        Fit with the damping at each trial.
    """
    start = np.array([0.25, 0.0])
    problem = LeastSquaresProblem(residuals, start, jacobian=jacobian)
    result = levenberg_marquardt(
        problem, options=LevenbergMarquardtOptions(initial_damping=damping)
    )
    first = result.history[0]
    assert isinstance(first, LevenbergMarquardtIteration)
    step = first.trial_point - start
    initial, trial = residuals(np.vstack((start, first.trial_point)))
    model = initial + jacobian(start) @ step
    predicted = (initial @ initial - model @ model) / 2
    actual = (initial @ initial - trial @ trial) / 2
    print("First trial", first.trial_point, "Predicted decrease", predicted, "Actual", actual)
    print("Agreement ratio", actual / predicted, "Recorded", first.agreement_ratio)
    print("Accepted", first.step_accepted, "Damping", first.damping, "Next", first.next_damping)
    error = residuals(result.point[None, :])[0]
    target = np.array([2.0, 1.0])
    print(result.status.value, result.point, "Residuals", error)
    print("Cost", error @ error / 2, "Minimum 1. Gradient", jacobian(result.point).T @ error)
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print(f"{result.n_iterations} iterations, {result.counts.objective} residual evaluations")
    return result


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> LevenbergMarquardtResult:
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
    LevenbergMarquardtResult
        Full fit with damping and acceptance decisions.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("levenberg_marquardt", results_folder=Path(results_folder))
    ) as archive:
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        result = solve()
        if folder is not None or show_figures or keep_figures:
            _show_run(result, folder, show_figures, keep_figures)
        return result


def _show_run(
    result: LevenbergMarquardtResult, folder: Path | None, show: bool, keep: bool
) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.point import plotting as plots

    method = "Levenberg-Marquardt"
    existing = set(plt.get_fignums())
    try:
        with plt.ioff():
            views = {
                "summary": plots.plot_results(result),
                "dashboard": plots.plot_point_optimization_results(result),
                "progress": plots.plot_objective_value_progress_nd(result, algorithm=method),
                "gradient_norm": plots.plot_gradients(result, optimization_method=method),
                "directions": plots.plot_point_gradient_progress(
                    result, optimization_method=method
                ),
            }
            # Keep the y-axis offset clear of the legend at the scale of the final step.
            local = views["directions"].figure.axes[0]
            local.ticklabel_format(axis="y", style="plain", useOffset=False)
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
