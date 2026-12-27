# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Why does Nelder-Mead move beyond the reflected vertex?

A simplex in two dimensions is a triangle. Start at (-3, 1) on the bowl
(x - 1)² + 4(y - 2)². The other vertices lie half a unit toward each
coordinate's farther bound. The worst vertex is (-3, 0.5). Reflect it
through the midpoint of the opposite edge. The new cost of 13.25 beats
the best vertex cost of 16.25. Doubling the distance from the midpoint
lowers the cost further. This expansion replaces the worst vertex.
Later, poor reflections can lead to contraction or a smaller triangle.

Try expansion=5.0. Which trial wins now? Check result.history[0].simplex
after calling run(). The path in progress.png follows the best vertex.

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
    NelderMeadIteration,
    NelderMeadOptions,
    NelderMeadResult,
    OptimizationProblem,
    nelder_mead,
)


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
) -> NelderMeadResult:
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
    NelderMeadResult
        Full bowl run, including the accepted steps and trial evaluations.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("nelder_mead", results_folder=Path(results_folder))
    ) as archive:
        bowl = OptimizationProblem(
            objective=bowl_cost,
            bounds=Bounds(np.full(2, -5.0), np.full(2, 5.0)),
            initial_design=np.array([[-3.0, 1.0]]),
            name="Elliptical bowl",
        )
        options = NelderMeadOptions(expansion=2.0)
        result = nelder_mead(bowl, options=options)
        explain_steps(result, options)
        check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(result: NelderMeadResult, options: NelderMeadOptions) -> None:
    """Trace the decisions and check the recorded result."""
    first = result.history[0]
    assert isinstance(first, NelderMeadIteration)
    vertices = first.starting_simplex
    costs = bowl_cost(vertices)
    best, middle, worst = np.argsort(costs)
    center = (vertices[best] + vertices[middle]) / 2
    reflected = center + options.reflection * (center - vertices[worst])
    expanded = center + options.expansion * (reflected - center)
    reflection_cost, expansion_cost = bowl_cost(np.vstack((reflected, expanded)))
    print("Worst vertex", vertices[worst], "Opposite midpoint", center)
    print(f"Best initial cost {costs[best]:g}")
    print("Reflection", reflected, f"costs {reflection_cost:g}")
    print("Expansion", expanded, f"costs {expansion_cost:g}")
    print("Recorded operation", first.operation, "New best vertex", first.point)


def check_solution(result: NelderMeadResult) -> None:
    """Compare the full run with the reference solution."""
    target = np.array([1.0, 2.0])
    cost = bowl_cost(result.point[None, :])[0]
    print(result.status.value, result.point, f"Cost {cost:.5g} (minimum 0)")
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print(f"{result.n_iterations} iterations, {result.counts.objective} objective evaluations")


def plot_run(
    result: NelderMeadResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""

    from designoptpy.point import plotting as plots

    method = "Nelder-Mead"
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
