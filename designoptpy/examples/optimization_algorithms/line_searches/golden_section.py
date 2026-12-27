# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How can two interior values tell us which end to discard?

From (-3, 1), steepest descent follows (8, 8). The upper bound y = 5
limits the step t to 0.5. Along this line, (x - 1)² + 4(y - 2)² becomes
20 - 128 t + 320 t². Its derivative vanishes at t = 0.2.

First expand the step until a lower sample lies between two higher ones.
Here the costs at t = 0.125, 0.25 and 0.5 are 9, 8 and 36. They bracket a
minimum. The line has only one valley. If the left interior sample costs
less, the minimum cannot lie beyond the right sample. The reverse holds
when the right sample costs less. Golden spacing puts the cheaper sample
at an interior position for the next comparison. Only one new value is
needed. The final parabola through three samples fits this line exactly.

Try sectioning_relative_tolerance=0.01. How many more trials does it take?
Does the final fit improve on this quadratic?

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
    GoldenSectionOptions,
    GradientOptimizationResult,
    LocalOptions,
    OptimizationProblem,
    golden_section_search,
    steepest_descent,
)
from designoptpy.point.results import GradientIteration


def bowl_cost(points: FloatArray) -> FloatArray:
    """Return one squared distance per row, with four times the weight on y."""
    x, y = points[:, 0], points[:, 1]
    return np.asarray((x - 1) ** 2 + 4 * (y - 2) ** 2, dtype=float)


def bowl_gradient(point: FloatArray) -> FloatArray:
    """Return the two partial derivatives at one design."""
    x, y = point
    return np.array([2 * (x - 1), 8 * (y - 2)])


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
        else RunArchive("golden_section", results_folder=Path(results_folder))
    ) as archive:
        start = np.array([-3.0, 1.0])
        bounds = Bounds(np.full(2, -5.0), np.full(2, 5.0))
        options = GoldenSectionOptions(initial_step=0.0625)
        bowl = OptimizationProblem(
            objective=bowl_cost,
            bounds=bounds,
            initial_design=start[None, :],
            name="Elliptical bowl",
        )
        result = steepest_descent(
            bowl,
            gradient_function=lambda _, point: bowl_gradient(point),
            options=LocalOptions(objective_tolerance=1e-12, line_search=options),
        )
        explain_steps(start, bounds, options, result)
        check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(
    start: FloatArray,
    bounds: Bounds,
    options: GoldenSectionOptions,
    result: GradientOptimizationResult,
) -> None:
    """Trace the decisions and check the recorded result."""
    direction = -bowl_gradient(start)
    maximum = float(bounds.maximum_step(start, direction)[0])
    search = golden_section_search(
        lambda point: float(bowl_cost(point[None, :])[0]),
        start,
        direction,
        maximum,
        options=options,
        bounds=bounds,
    )
    print("First line from", start, "along", direction, f"up to t = {maximum:g}")
    print("Phase                     t          cost      working interval")
    previous = search.iterations[0].working_interval
    for trial in search.iterations:
        assert trial.objective is not None
        left, right = trial.working_interval
        if trial.search_type == "bracketing":
            decision = "start" if trial.step_size == 0 else "expand"
            if trial is search.iterations[1]:
                decision = "initial trial"
        elif trial.search_type == "sectioning":
            if left > previous[0]:
                decision = "trim left"
            elif right < previous[1]:
                decision = "trim right"
            else:
                decision = "sample interior"
        else:
            decision = "test fitted minimum"
        print(
            f"{trial.search_type:23} {trial.step_size:9.6f}  {trial.objective:9.6f}"
            f"   [{left:.6f}, {right:.6f}] {decision}"
        )
        previous = trial.working_interval
    print(f"Line minimum at t = {128 / 640:g}. Selected t = {search.step_size:.8g}")
    print(f"Step accepted {search.converged}, {search.n_evaluations} objective evaluations")
    first = result.history[0]
    assert isinstance(first, GradientIteration)
    print(f"First solver step t = {first.step_size:.8g}. First design", first.point)
    print(f"Difference from the standalone step {first.step_size - search.step_size:.3g}")


def check_solution(result: GradientOptimizationResult) -> None:
    """Compare the full run with the reference solution."""
    target = np.array([1.0, 2.0])
    cost = bowl_cost(result.point[None, :])[0]
    print(result.status.value, result.point, f"Cost {cost:.5g} (minimum 0)")
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print(
        f"{result.n_iterations} iterations, {result.counts.objective} objective evaluations,"
        f" {result.counts.gradient} gradient evaluations"
    )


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

    method = "Steepest descent (Golden section)"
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
        record("line_search", plots.plot_point_line_search_progress(result, 0, animate=animate))
        record("trial_order", plots.plot_line_search(result, 0, optimization_method=method))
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
