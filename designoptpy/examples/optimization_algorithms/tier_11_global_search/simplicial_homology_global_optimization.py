# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how refining a triangulation changes the starts for local search.

Simplicial homology global optimization (SHGO) compares
each grid vertex with the vertices connected to it by an edge. Each square
has a diagonal from its lower left to its upper right corner. This gives
an interior vertex six neighbors. A vertex with lower cost than every
neighbor enters the minimizer pool. Each pool vertex starts a local run.

The cost ``2(x² - 1)² + (3y - x)²`` is a sum of squares. Both terms vanish
at (1, 1/3) and (-1, -1/3). On the first grid the center has cost 2.
All six neighbors cost more. Bisecting the grid adds two neighbors with
cost 1. Both enter the pool and the center leaves it. Nelder-Mead now
reaches both minima. The diagrams use the logged costs and local results.

The pool size stays at two through two more refinements. This triggers a
heuristic stop. Only the sum of squares proves the minimum cost here.
See :mod:`designoptpy.point.methods.simplicial_homology_global_optimization`.

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip the run folder.

Compare the last two grids. Does the number of vertices grow when the pool size stays fixed?

Inspect the changing starts from ``designoptpy``::

    from examples.optimization_algorithms.tier_11_global_search import (
        simplicial_homology_global_optimization as lesson,
    )
    result = lesson.run(results_folder=None, keep_figures=True)
    for grid in result.history:
        print(grid.vertex_count, grid.starts)
    for run_record in result.candidates:
        print(run_record.result.point, run_record.result.status)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.point import (
    OptimizationProblem,
    OptimizationStatus,
    SimplicialHomologyIteration,
    SimplicialHomologyResult,
)
from designoptpy.point import (
    solve as solve_point,
)


def _cost(points: FloatArray) -> FloatArray:
    """Return a cost that vanishes only at the two known minima."""
    x, y = points[:, 0], points[:, 1]
    return np.asarray(2 * (x**2 - 1) ** 2 + (3 * y - x) ** 2, dtype=np.float64)


def _grid(
    result: SimplicialHomologyResult, record: SimplicialHomologyIteration
) -> tuple[FloatArray, FloatArray, BoolArray, BoolArray]:
    """Read the recorded costs and check the starts against the triangle edges."""
    log = result.objective_log
    assert log is not None
    costs = {(x, y): value for (x, y), value in zip(log.samples, log.objectives[:, 0], strict=True)}
    axis = np.linspace(-2, 2, record.subdivisions + 1)
    vertices = np.array([(x, y) for x in axis for y in axis])
    values = np.array([costs[x, y] for x, y in vertices])

    # From a lower corner an edge goes right, up or diagonally to the upper right.
    step = axis[1] - axis[0]
    delta = vertices[None, :, :] - vertices[:, None, :]
    forward = np.all((delta >= 0) & (delta <= step), axis=2) & np.any(delta > 0, axis=2)
    neighbors = forward | forward.T
    lower = values[:, None] < values[None, :]
    selected = np.all(lower | ~neighbors, axis=1)
    if not (
        len(vertices) == record.vertex_count
        and np.count_nonzero(selected) == record.pool_size
        and np.array_equal(vertices[selected], sorted(record.starts.tolist()))
    ):
        raise ArithmeticError("The recorded starts must match the strict graph minima.")
    return vertices, values, neighbors, selected


def _draw(
    figure: Figure, result: SimplicialHomologyResult, grids: list[SimplicialHomologyIteration]
) -> None:
    """Compare the first two triangulations and the endpoints of their local runs."""
    ink, gray = "#12283d", "#465971"
    blue, purple = "#135d90", "#8a2b77"
    figure.suptitle(
        "How simplicial homology global optimization (SHGO) selects starts",
        fontsize=20,
        color=ink,
        y=0.975,
    )
    figure.text(
        0.5,
        0.895,
        r"Each circle shows the cost $2(x^2-1)^2+(3y-x)^2$. "
        "Each start costs less than all its neighbors.",
        color=gray,
        ha="center",
        fontsize=14,
    )
    figure.legend(
        handles=[
            Line2D([], [], lw=2, color=blue, label="Edge from a start"),
            Line2D([], [], marker="o", ms=12, color=blue, ls="none", label="Local start"),
            Line2D([], [], marker="D", ms=9, color=purple, ls="none", label="Nelder-Mead endpoint"),
            Line2D([], [], lw=1.8, color=purple, ls="--", label="Grid 1 start to endpoint"),
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.846),
        frameon=False,
        ncols=4,
        labelcolor=ink,
        handletextpad=0.5,
    )
    first_run = 0
    for index, record in enumerate(grids[:2]):
        center = 0.265 + 0.48 * index
        axes = figure.add_axes((center - 0.2, 0.265, 0.4, 0.495))
        vertices, values, neighbors, selected = _grid(result, record)
        ticks = np.unique(vertices[:, 0])
        axes.set(
            aspect="equal",
            xlim=(-2.33, 2.33),
            ylim=(-2.33, 2.33),
            xticks=ticks,
            yticks=ticks,
            xlabel="$x$",
        )
        axes.set_ylabel("$y$", rotation=0, labelpad=10, va="center")
        axes.xaxis.label.set_color(ink)
        axes.yaxis.label.set_color(ink)
        axes.spines[:].set_visible(False)
        axes.grid(False)
        axes.tick_params(length=0, colors=gray)
        axes.set_title(
            f"Grid {record.iteration} with {record.vertex_count} vertices",
            color=ink,
            fontsize=16,
            pad=10,
        )
        for i, j in zip(*np.nonzero(np.triu(neighbors)), strict=True):
            incident = selected[i] or selected[j]
            axes.plot(
                *vertices[[i, j]].T,
                lw=2 if incident else 1.1,
                color=blue if incident else "#8595a6",
            )
        for (x, y), value, start in zip(vertices, values, selected, strict=True):
            axes.plot(
                x, y, "o", ms=26, color=blue if start else "#e9eff5", mec="white", mew=1, zorder=3
            )
            axes.text(
                x,
                y,
                f"{value:g}",
                ha="center",
                va="center",
                color="white" if start else ink,
                fontsize=14,
                zorder=4,
            )
        for run in result.local_runs[first_run : first_run + record.pool_size]:
            if index == 0:
                axes.plot(*np.stack((run.start, run.result.point)).T, "--", color=purple, lw=1.8)
            axes.plot(*run.result.point, "D", color=purple, ms=10, mec="white", mew=1.5, zorder=5)
        first_run += record.pool_size
        caption = (
            "The center costs 2. Its six neighbors cost at least 22.\n"
            r"The only local run reaches $(1,\,1/3)$."
            if index == 0
            else "Two new vertices cost 1. They replace the center as starts.\n"
            "The runs now reach both minima."
        )
        for y, line in zip((0.17, 0.14), caption.splitlines(), strict=True):
            figure.text(center, y, line, color=ink, fontsize=14, ha="center")
    sizes = r" \rightarrow ".join(str(len(grid.starts)) for grid in grids)
    figure.text(
        0.5,
        0.06,
        f"Local starts per grid    ${sizes}$     "
        "SHGO stops after two refinements leave this count unchanged.",
        color=blue,
        ha="center",
        fontsize=14,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> SimplicialHomologyResult:
    """Solve the two-variable problem and compare the first two grids.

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
    SimplicialHomologyResult
        Complete run with the recorded search history.

    Raises
    ------
    ArithmeticError
        A recorded decision or the returned cost disagrees with the calculation.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(
            "simplicial_homology_global_optimization", results_folder=Path(results_folder)
        )
    ) as archive:
        problem = OptimizationProblem.from_bounds(_cost, [0, 0], [-2, -2], [2, 2])
        result = solve_point(problem, "simplicial-homology", log_evaluations=True)
        assert isinstance(result, SimplicialHomologyResult)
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
        else:
            explain_steps(result, False)
        return result


def explain_steps(result: SimplicialHomologyResult, draw: bool) -> Figure | None:
    """Trace the decisions and check the recorded result."""
    grids = [row for row in result.history if isinstance(row, SimplicialHomologyIteration)]
    if not (
        result.status is OptimizationStatus.POOL_SIZE_STABLE
        and not result.success
        and [row.pool_size for row in grids] == [1, 2, 2, 2]
        and np.array_equal(grids[0].starts, [[0, 0]])
        and sorted(grids[1].starts.tolist()) == [[-1, 0], [1, 0]]
        and np.array_equal(
            np.vstack([row.starts for row in grids]), [r.start for r in result.local_runs]
        )
        and len(result.candidates) == 2
    ):
        raise ArithmeticError("The grids must yield one start, then two on each refinement.")
    for local in result.local_runs[:3]:
        side = -1 if local.start[0] < 0 else 1
        if not local.result.converged or not np.allclose(local.result.point, [side, side / 3]):
            raise ArithmeticError("The displayed runs must reach the two known minima.")
    for grid in grids[:2]:
        _grid(result, grid)
    for grid in grids:
        print(
            f"Grid {grid.iteration} has {grid.vertex_count} vertices. "
            f"Local starts are {grid.starts.tolist()}."
        )
    for candidate in result.candidates:
        local_result = candidate.result
        print(f"Endpoint {local_result.point} has cost {local_result.objective_value:.3g}.")
    print(f"The search stopped with {result.status} after {result.n_iterations} grids.")
    print("The sum of squares proves the minimum cost is zero.")
    target_points = np.array([[1, 1 / 3], [-1, -1 / 3]])
    cost = _cost(result.point[None, :])[0]
    if not (result.feasible and np.isclose(cost, result.objective_value, rtol=1e-12, atol=1e-14)):
        raise ArithmeticError("The returned design must be feasible and reproduce its cost.")
    distances = np.linalg.norm(target_points - result.point, axis=1)
    nearest = target_points[np.argmin(distances)]
    print(f"Best observed design {result.point}, cost {cost:.6g}.")
    print(f"Nearest known minimum {nearest}, distance {np.min(distances):.4g}.")
    print("Known minimum 0. The search gives no global certificate.")
    print(
        f"{result.status.value}, {result.n_iterations} iterations, "
        f"{result.counts.objective} objective evaluations."
    )
    if draw:
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(12, 9.5), layout="none")
            _draw(figure, result, grids)
            return figure
    return None


def plot_run(
    result: SimplicialHomologyResult,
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
        decision = explain_steps(result, True)
        assert decision is not None
        record("simplicial_homology_global_optimization", decision)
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
                result, algorithm="Simplicial homology global optimization", animate=animate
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
