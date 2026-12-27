# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Which coefficient can improve a fit from zero?

Two measurements suggest x + y = 5 and x = 4. Both coefficients must
be nonnegative. Nonnegative least squares minimizes half the squared
length of the residual vector r = A @ [x, y] - b.

At zero both coefficients sit at their lower bounds. The largest
positive component of the negative gradient gives the steepest decrease
among unit coordinate moves. Release that coefficient and refit it.
Look at the second step in progress.png. Why does x decrease when y
enters the fit? A change in either coefficient affects the first measurement.

Try run(total=3.0). An exact fit would require y = -1.
Check the sign of the negative gradient at the returned y = 0.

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
    LinearLeastSquaresIteration,
    LinearLeastSquaresResult,
    nonnegative_least_squares,
)


def run(
    *,
    total: float = 5.0,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> LinearLeastSquaresResult:
    """Run the lesson and optionally draw the recorded steps.

    Parameters
    ----------
    total : float
        Positive finite target for x + y.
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
    LinearLeastSquaresResult
        Fit and the sequence of free variables.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("nonnegative_least_squares", results_folder=Path(results_folder))
    ) as archive:
        matrix = np.array([[1.0, 1.0], [1.0, 0.0]])
        targets = np.array([total, 4.0])
        result = nonnegative_least_squares(matrix, targets)
        explain_steps(matrix, targets, result, total)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(
    matrix: FloatArray, targets: FloatArray, result: LinearLeastSquaresResult, total: float
) -> None:
    """Trace the decisions and check the recorded result."""
    descent = matrix.T @ targets
    column = matrix[:, 0]
    first_x = (column @ targets) / (column @ column)
    print("Negative gradient at zero", descent)
    print(f"Release x first. Its best value with y fixed at zero is {first_x:g}.")
    first = result.history[0]
    assert isinstance(first, LinearLeastSquaresIteration)
    print("Recorded first point", first.point, "Released index", first.entering_variable)

    residual = matrix @ result.point - targets
    target = np.array([4.0, total - 4.0]) if total >= 4 else np.array([first_x, 0.0])
    print(result.status.value, result.point, "Residuals", residual)
    print("Final negative gradient", -matrix.T @ residual)
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print("Free-set solves", result.counts.subproblems)


def plot_run(
    result: LinearLeastSquaresResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""

    from designoptpy.point import plotting as plots

    method = "Nonnegative least squares"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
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
