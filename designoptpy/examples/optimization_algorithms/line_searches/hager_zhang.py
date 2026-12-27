# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""What if rounding hides a decrease?

From (-3, 1), steepest descent follows (8, 8). The upper bound y = 5
limits the step t to 0.5. Along this line, (x - 1)² + 4(y - 2)² becomes
20 - 128 t + 320 t². Its derivative vanishes at t = 0.2.

Ordinary Wolfe requires enough decrease and a slope above a lower limit.
The trial at t = 0.5 fails the decrease test. The opposite slopes at
the start and the trial bracket a minimum. A secant step joins those
slopes with a straight line and tries its zero. Here the slope is linear,
so the secant finds the line minimum.

A second example minimizes 1 + x² from x = 1e-9. Both costs round to 1.
The approximate Wolfe test allows a small increase and puts an upper
limit on the slope as well. A zero slope passes both slope limits.

Try removing the constant 1 in rounded_search. Which test accepts now?

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip the run folder. After import, run(keep_figures=True)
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
    ApproximateWolfeOptions,
    Bounds,
    GradientOptimizationResult,
    LineSearchResult,
    LocalOptions,
    OptimizationProblem,
    approximate_wolfe_search,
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


def rounded_search() -> LineSearchResult:
    """Return a search whose measured costs hide a decrease of 1e-18."""
    search = approximate_wolfe_search(
        lambda x: float(1.0 + x[0] ** 2),
        starting_point=[1e-9],
        direction=[-1e-9],
        maximum_step=1.0,
        trial_gradient=lambda x: 2 * x,
    )
    print("Near the minimum of the small example")
    _explain(search)
    return search


def _explain(search: LineSearchResult) -> None:
    """Compare the recorded changes and slopes with both Wolfe tests."""
    options = search.wolfe_options
    assert isinstance(options, ApproximateWolfeOptions)
    initial = search.iterations[0]
    slope = initial.directional_derivative
    assert initial.objective is not None and slope is not None
    fraction = options.sufficient_decrease_fraction
    lower = options.curvature_fraction * slope
    upper = (2 * fraction - 1) * slope
    allowance = options.relative_value_tolerance * abs(initial.objective)
    print(f"Start cost {initial.objective:g}, slope {slope:g}")
    print(f"Ordinary Wolfe requires Armijo and slope >= {lower:g}")
    print(f"Approximate Wolfe requires change <= {allowance:g} and {lower:g} <= slope <= {upper:g}")
    for trial in search.iterations[1:]:
        assert trial.objective is not None and trial.directional_derivative is not None
        change = trial.objective - initial.objective
        armijo = fraction * trial.step_size * slope
        print(
            f"{trial.search_type} t = {trial.step_size:g}, cost {trial.objective:g},"
            f" change {change:.6g}, Armijo limit {armijo:.6g},"
            f" slope {trial.directional_derivative:.6g}"
        )
    print("Acceptance condition", search.acceptance_condition)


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
        else RunArchive("hager_zhang", results_folder=Path(results_folder))
    ) as archive:
        start = np.array([-3.0, 1.0])
        bounds = Bounds(np.full(2, -5.0), np.full(2, 5.0))
        options = ApproximateWolfeOptions()
        bowl = OptimizationProblem(
            objective=bowl_cost,
            bounds=bounds,
            initial_design=start[None, :],
            name="Elliptical bowl",
        )
        result = steepest_descent(
            bowl,
            gradient_function=lambda _, point: bowl_gradient(point),
            options=LocalOptions(objective_tolerance=1e-12),
            line_search=partial(approximate_wolfe_search, options=options),
        )
        explain_steps(start, bounds, options, result)
        rounded = check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                rounded,
                folder,
                show_figures,
                keep_figures,
                animate=animate,
                save_gifs=save_gifs,
            )
        return result


def explain_steps(
    start: FloatArray,
    bounds: Bounds,
    options: ApproximateWolfeOptions,
    result: GradientOptimizationResult,
) -> None:
    """Trace the decisions and check the recorded result."""
    direction = -bowl_gradient(start)
    maximum = float(bounds.maximum_step(start, direction)[0])
    search = approximate_wolfe_search(
        lambda point: float(bowl_cost(point[None, :])[0]),
        start,
        direction,
        maximum,
        trial_gradient=bowl_gradient,
        options=options,
        bounds=bounds,
    )
    print("First line from", start, "along", direction, f"up to t = {maximum:g}")
    _explain(search)
    print(f"Line minimum at t = {128 / 640:g}. Selected t = {search.step_size:.8g}")
    print(f"Step accepted {search.converged}, {search.n_evaluations} objective evaluations")
    first = result.history[0]
    assert isinstance(first, GradientIteration)
    print(f"First solver step t = {first.step_size:.8g}. First design", first.point)
    print(f"Difference from the standalone step {first.step_size - search.step_size:.3g}")


def check_solution(result: GradientOptimizationResult) -> LineSearchResult:
    """Check the full run and return the data for the decision figure."""
    rounded = rounded_search()
    target = np.array([1.0, 2.0])
    cost = bowl_cost(result.point[None, :])[0]
    print(result.status.value, result.point, f"Cost {cost:.5g} (minimum 0)")
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print(
        f"{result.n_iterations} iterations, {result.counts.objective} objective evaluations,"
        f" {result.counts.gradient} gradient evaluations"
    )
    return rounded


def plot_run(
    result: GradientOptimizationResult,
    rounded: LineSearchResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""

    from designoptpy.point import plotting as plots

    method = "Steepest descent (Hager and Zhang)"
    first = result.history[0]
    assert isinstance(first, GradientIteration) and first.line_search is not None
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
        record("wolfe", plots.plot_wolfe_conditions(first.line_search))
        record("rounded_wolfe", plots.plot_wolfe_conditions(rounded))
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
