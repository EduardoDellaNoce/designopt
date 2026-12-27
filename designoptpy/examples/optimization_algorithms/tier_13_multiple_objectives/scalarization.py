# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Which compromise does a weighted sum select?

Minimize squared distances to zero and one on the unit interval. Each x
offers a different tradeoff. A scalarization combines the two costs into
one score. Give the first cost three times the weight of the second.
The weighted sum is 3x² + (1 - x)². Completing the square gives
4(x - 1/4)² + 3/4. The minimum occurs at x = 1/4.

Compare three candidates. The linear score adds the weighted terms.
The quadratic score squares them before adding. The worst-case score
takes their maximum. Which rule favors a balance between the terms?

The full run uses Nelder-Mead to minimize the weighted sum. Compare the
two raw costs in objectives.png. Try weights (1, 3) in run(). Predict
the new minimum from the coefficient of x before running the search.

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip recording. After import, run(keep_figures=True)
leaves the views open for inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.point import (
    EvaluationOptions,
    NelderMeadOptions,
    NelderMeadResult,
    OptimizationProblem,
    ScalarizationOptions,
    nelder_mead,
    scalarize_linear,
    scalarize_quadratic,
    scalarize_worst_case,
)


def distances(points: FloatArray) -> FloatArray:
    """Return the squared distances to zero and one for each row."""
    return np.column_stack((points**2, (1 - points) ** 2))


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> NelderMeadResult:
    """Run the lesson and compare the result with the known solution.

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
    NelderMeadResult
        Weighted-sum solution with its simplex history.

    Raises
    ------
    ArithmeticError
        A recorded decision disagrees with the worked example.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("scalarization", results_folder=Path(results_folder))
    ) as archive:
        weights = np.array([3.0, 1.0])
        options = ScalarizationOptions(weights=weights)
        problem = OptimizationProblem.from_bounds(distances, [0.85], [0], [1])
        evaluation = EvaluationOptions(scalarizer=partial(scalarize_linear, options=options))
        result = nelder_mead(problem, options=NelderMeadOptions(evaluation=evaluation))
        explain_steps(weights, options, result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                folder,
                show_figures=show_figures,
                keep_figures=keep_figures,
                save_gifs=save_gifs,
                animate=animate,
            )
        return result


def explain_steps(
    weights: FloatArray, options: ScalarizationOptions, result: NelderMeadResult
) -> None:
    """Trace the decisions and check the recorded result."""
    x = np.array([0.25, 0.325, 0.375])
    values = distances(x[:, None])
    terms = values * weights
    for name, predicted, recorded in (
        ("Linear", terms.sum(axis=1), scalarize_linear(values, options)),
        ("Quadratic", (terms**2).sum(axis=1), scalarize_quadratic(values, options)),
        ("Worst case", terms.max(axis=1), scalarize_worst_case(values, options)),
    ):
        print(name, "scores", recorded, "Best candidate", x[np.argmin(predicted)])
        if not np.allclose(predicted, recorded):
            raise ArithmeticError("The candidate scores must match the weighted terms.")
    exact = weights[1] / weights.sum()
    print(result.status.value, result.counts.objective, "objective rows")
    print("Best x", result.point[0], "Exact x", exact)
    print("Weighted sum", result.objective_value, "Minimum", np.prod(weights) / weights.sum())


def plot_run(
    result: NelderMeadResult,
    folder: Path | None,
    *,
    show_figures: bool,
    keep_figures: bool,
    save_gifs: bool,
    animate: bool,
) -> None:
    """Draw the recorded run and its decision figures."""
    from designoptpy.point import plotting as plots

    with plots.plot_session(
        folder, show=show_figures, keep=keep_figures, save_gifs=save_gifs
    ) as record:
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record("progress", plots.plot_objective_value_progress_nd(result, animate=animate))
        for i, summary in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{i}", summary)
        record("objectives", plots.plot_point_scalarized_objective_results(result))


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
