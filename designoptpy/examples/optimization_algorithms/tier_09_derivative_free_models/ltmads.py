# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How can a random triangular basis find a valley between the axes?

Lower triangular mesh adaptive direct search (LTMADS) polls both signs
of each basis vector. On a new mesh level, the solver draws one random
column and saves it for later visits. A triangular construction supplies
the other columns. Their nonzero diagonal keeps them independent.

The cost is |3x - 4y| + (x - 4)^2 / 4. Both terms vanish at (4, 3).
At (0, 0), each coordinate move raises the cost. Three failed polls
reduce the spacing from 8 to 1/8. With seed 3, the fourth poll includes
(8, 6) in mesh units. This step stays on the valley floor.

Call solve(seed=4). Compare the final cost and status with seed 3.
A failed poll at a small mesh size can miss descent along the valley.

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
    OptimizationProblem,
    PatternSearchOptions,
    PatternSearchResult,
    pattern_search,
)
from designoptpy.point.methods.pattern_search import PatternSearchIteration


def _objective(points: FloatArray) -> FloatArray:
    """Return one objective value per design in the valley."""
    x, y = points[:, 0], points[:, 1]
    return np.asarray(np.abs(3 * x - 4 * y) + (x - 4) ** 2 / 4, dtype=np.float64)


def solve(*, seed: int = 3) -> PatternSearchResult:
    """Predict the first valley step for seed 3 and return the full search.

    Parameters
    ----------
    seed : int
        Nonnegative seed for the triangular poll directions.

    Returns
    -------
    PatternSearchResult
        Accepted designs and all poll trials.
    """
    problem = OptimizationProblem.from_bounds(_objective, [0, 0], [-16, -16], [16, 16])
    options = PatternSearchOptions(
        poll="ltmads", initial_mesh_size=0.25, complete_poll=True, rng=seed
    )
    result = pattern_search(problem, options=options)
    fourth = result.history[3]
    assert isinstance(fourth, PatternSearchIteration)
    spacing = fourth.mesh_size * problem.bounds.width[0]
    # Cancel 3x - 4y at x = 8 mesh units.
    valley_step = spacing * np.array([8.0, 3 * 8 / 4])
    print("Fourth poll in mesh units", fourth.poll_points / spacing)
    print("Valley step if sampled", valley_step, "Cost", _objective(valley_step[None, :])[0])
    print("Recorded fourth design", fourth.point, "Cost", fourth.objective_value)

    target = np.array([4.0, 3.0])
    print(result.status.value, result.point, "Cost", result.objective_value)
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print("Iterations", result.n_iterations, "Objective evaluations", result.counts.objective)
    return result


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> PatternSearchResult:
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
    PatternSearchResult
        Full run with the recorded decisions.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("ltmads", results_folder=Path(results_folder))
    ) as archive:
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        result = solve()
        if folder is not None or show_figures or keep_figures:
            _show_run(result, folder, show_figures, keep_figures)
        return result


def _show_run(result: PatternSearchResult, folder: Path | None, show: bool, keep: bool) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.point import plotting as plots

    method = "LTMADS"
    existing = set(plt.get_fignums())
    try:
        with plt.ioff():
            views = {
                "summary": plots.plot_results(result),
                "contour": plots.plot_point_optimization_contour_2d(
                    result.problem.objective, result.problem.bounds
                ),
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
