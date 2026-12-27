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

Try run(damping=2.0). Compare the first trial and the total work.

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


def run(
    *,
    damping: float = 0.1,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> LevenbergMarquardtResult:
    """Run the lesson and optionally draw the recorded steps.

    Parameters
    ----------
    damping : float
        Initial damping in [1e-15, 1e15].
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
    LevenbergMarquardtResult
        Full fit with damping and acceptance decisions.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("levenberg_marquardt", results_folder=Path(results_folder))
    ) as archive:
        start = np.array([0.25, 0.0])
        problem = LeastSquaresProblem(residuals, start, jacobian=jacobian)
        result = levenberg_marquardt(
            problem, options=LevenbergMarquardtOptions(initial_damping=damping)
        )
        explain_steps(result, start)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(result: LevenbergMarquardtResult, start: FloatArray) -> None:
    """Trace the decisions and check the recorded result."""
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


def plot_run(
    result: LevenbergMarquardtResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""

    from designoptpy.point import plotting as plots

    method = "Levenberg-Marquardt"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        record("gradient_norm", plots.plot_gradients(result, optimization_method=method))
        directions = plots.plot_point_gradient_progress(
            result, optimization_method=method, animate=animate
        )
        # Keep the y-axis offset clear of the legend at the scale of the final step.
        local = directions.figure.axes[0]
        local.ticklabel_format(axis="y", style="plain", useOffset=False)
        record("directions", directions)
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
