# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How much does one batch of random samples tell us?

The Himmelblau function has four wells on [-4, 4]². Its two squared terms
vanish together at each minimum. Hence zero is a global lower bound.

Start at (-3, 0). Seven uniform draws complete the first batch. All eight
designs satisfy the bounds. Their costs alone decide which row to keep.
Each later batch can improve this incumbent, the best design seen so far.
The sample map includes every evaluation. The progress view follows the
incumbent, so repeated points mean no new sample improved the best cost.

Try solve(seed=7). Does doubling the budget with solve(seed=7, budget=256)
change which minimum lies closest to the best row?

Run this file directly. Use --no-show to save the figures without windows.
Use --no-save to skip the run folder. After import, run(keep_figures=True)
leaves the views open for inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting.figures import save_figure
from designoptpy.point import (
    OptimizationProblem,
    SamplingOptions,
    SamplingResult,
    sampling_optimization,
)

MINIMA = np.array(
    [
        [3.0, 2.0],
        [-2.805118086952745, 3.131312518250573],
        [-3.779310253377747, -3.2831859912861696],
        [3.5844283403304917, -1.8481265269644034],
    ]
)


def himmelblau(points: FloatArray) -> FloatArray:
    """Return one cost per design row with two coordinates."""
    x, y = points.T
    return np.asarray((x**2 + y - 11) ** 2 + (x + y**2 - 7) ** 2, dtype=float)


def solve(*, seed: int = 4, budget: int = 128) -> SamplingResult:
    """Return the Himmelblau run with a nonnegative seed and a positive row budget."""
    problem = OptimizationProblem.from_bounds(
        himmelblau,
        [-3, 0],
        [-4, -4],
        [4, 4],
        name="Himmelblau",
    )
    options = SamplingOptions(batch_size=8, max_evaluations=budget, rng=seed)
    return sampling_optimization(problem, options=options)


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> SamplingResult:
    """Check the first decision and compare the best observation with a known minimum.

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
    SamplingResult
        Complete run with the recorded search history.

    Raises
    ------
    ArithmeticError
        A recorded decision or the returned cost disagrees with the calculation.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("sampling_optimization", results_folder=Path(results_folder))
    ) as archive:
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        result = solve()
        assert result.evaluated_points is not None
        samples = result.evaluated_points
        costs = himmelblau(samples)
        first = int(np.argmin(costs[:8]))
        best = int(np.argmin(costs))
        print("First batch costs", costs[:8].round(3))
        print(f"Row {first + 1} wins at {samples[first]} with cost {costs[first]:.4g}.")
        print(f"Row {best + 1} has the lowest cost across all batches.")
        if not (
            np.array_equal(result.history[0].point, samples[first])
            and best == result.selected_observation_index
        ):
            raise ArithmeticError("Each incumbent must have the lowest cost observed so far.")

        cost = himmelblau(result.point[None, :])[0]
        if not (
            result.feasible and np.isclose(cost, result.objective_value, rtol=1e-12, atol=1e-14)
        ):
            raise ArithmeticError("The returned design must be feasible and reproduce its cost.")
        distances = np.linalg.norm(MINIMA - result.point, axis=1)
        nearest = MINIMA[np.argmin(distances)]
        print(f"Best observed design {result.point}, cost {cost:.6g}.")
        print(f"Nearest known minimum {nearest}, distance {np.min(distances):.4g}.")
        print("Known minimum 0. The search gives no global certificate.")
        print(
            f"{result.status.value}, {result.n_iterations} iterations, "
            f"{result.counts.objective} objective evaluations."
        )
        if folder is not None or show_figures or keep_figures:
            from designoptpy.point import plotting as plots

            existing = set(plt.get_fignums())
            try:
                with plt.ioff():
                    sample_map = plots.plot_point_optimization_contour_2d(
                        himmelblau, result.problem.bounds
                    )
                    axis = sample_map.axes[0]
                    axis.scatter(
                        samples[:8, 0],
                        samples[:8, 1],
                        s=30,
                        edgecolor="#754008",
                        facecolor="white",
                        linewidth=1.3,
                        label="First 8 samples",
                        zorder=4,
                    )
                    axis.scatter(
                        samples[8:, 0],
                        samples[8:, 1],
                        s=8,
                        color="#364956",
                        label="Later samples",
                        clip_on=False,
                        zorder=3,
                    )
                    axis.scatter(
                        samples[first, 0],
                        samples[first, 1],
                        marker="s",
                        s=46,
                        color="#9b4500",
                        edgecolor="white",
                        linewidth=0.45,
                        zorder=5,
                        label=f"Best of 8 · cost {costs[first]:.2f}",
                    )
                    axis.scatter(
                        result.point[0],
                        result.point[1],
                        marker="*",
                        s=215,
                        color="#07542c",
                        edgecolor="white",
                        linewidth=0.6,
                        zorder=5,
                        label=f"Best of {len(samples)} · cost {cost:.2f}",
                    )
                    axis.legend(
                        loc="lower center",
                        bbox_to_anchor=(0.5, 1.01),
                        ncol=2,
                        handletextpad=0.35,
                        columnspacing=1.1,
                        frameon=False,
                        borderaxespad=0.2,
                    )
                    if folder is not None:
                        save_figure(sample_map.figure, folder / "samples.png")
                    views = {
                        "summary": plots.plot_results(result),
                        "dashboard": plots.plot_point_optimization_results(result),
                        "progress": plots.plot_objective_value_progress_nd(
                            result, algorithm="Direct sampling"
                        ),
                    }
                    for index, view in enumerate(
                        plots.plot_point_design_variable_summaries(result), 1
                    ):
                        views[f"variable_{index}"] = view
                    if folder is not None:
                        for label, plot in views.items():
                            save_figure(plot.figure, folder / f"{label}.png")
                if show_figures:
                    plt.show(block=not keep_figures)
            except BaseException:
                keep_figures = False
                raise
            finally:
                if not keep_figures:
                    for number in set(plt.get_fignums()) - existing:
                        plt.close(number)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="open no windows")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    args = parser.parse_args()
    run(results_folder=None if args.no_save else "RESULTS", show_figures=not args.no_show)
