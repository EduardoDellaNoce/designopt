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

Try solve(total=3.0). An exact fit would require y = -1.
Check the sign of the negative gradient at the returned y = 0.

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
    LinearLeastSquaresIteration,
    LinearLeastSquaresResult,
    nonnegative_least_squares,
)


def solve(total: float = 5.0) -> LinearLeastSquaresResult:
    """Fit the sum and the first coefficient under nonnegativity.

    Parameters
    ----------
    total : float
        Positive finite target for x + y.

    Returns
    -------
    LinearLeastSquaresResult
        Full fit with one record per free-set solve.
    """
    matrix = np.array([[1.0, 1.0], [1.0, 0.0]])
    targets = np.array([total, 4.0])
    descent = matrix.T @ targets
    column = matrix[:, 0]
    first_x = (column @ targets) / (column @ column)
    print("Negative gradient at zero", descent)
    print(f"Release x first. Its best value with y fixed at zero is {first_x:g}.")
    result = nonnegative_least_squares(matrix, targets)
    first = result.history[0]
    assert isinstance(first, LinearLeastSquaresIteration)
    print("Recorded first point", first.point, "Released index", first.entering_variable)

    residual = matrix @ result.point - targets
    target = np.array([4.0, total - 4.0]) if total >= 4 else np.array([first_x, 0.0])
    print(result.status.value, result.point, "Residuals", residual)
    print("Final negative gradient", -matrix.T @ residual)
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print("Free-set solves", result.counts.subproblems)
    return result


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> LinearLeastSquaresResult:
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
    LinearLeastSquaresResult
        Fit and the sequence of free variables.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("nonnegative_least_squares", results_folder=Path(results_folder))
    ) as archive:
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        result = solve()
        if folder is not None or show_figures or keep_figures:
            _show_run(result, folder, show_figures, keep_figures)
        return result


def _show_run(
    result: LinearLeastSquaresResult, folder: Path | None, show: bool, keep: bool
) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.point import plotting as plots

    method = "Nonnegative least squares"
    existing = set(plt.get_fignums())
    try:
        with plt.ioff():
            views = {
                "summary": plots.plot_results(result),
                "dashboard": plots.plot_point_optimization_results(result),
                "progress": plots.plot_objective_value_progress_nd(result, algorithm=method),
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
