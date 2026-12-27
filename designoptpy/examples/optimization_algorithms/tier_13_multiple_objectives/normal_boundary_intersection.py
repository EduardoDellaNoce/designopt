# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why normal boundary intersection can return a dominated design.

Minimize two objectives on the interval from zero to one. The objectives
are x + p and 1 - x + p. Both include the penalty p = 3 x (1 - x).

Minimizing each objective separately gives the endpoints of the payoff
segment. Normal boundary intersection selects a point on this segment
and searches along a line through it. The figure follows the midpoint.
The solver maximizes the signed step t along the quasi-normal direction.
In this example, the direction (-1, -1) points toward the ideal point.
It is perpendicular to the payoff segment because both objectives have
the same range in the payoff table.

The midpoint line requires equal objectives. Their difference is 2 x - 1,
so only x = 0.5 works. This intersection requires a negative step.
Each endpoint improves both objectives. The driver keeps the local result
and excludes the intersection from its archive.
See :mod:`designoptpy.point.methods.normal_boundary_intersection`.

Try partitions=4 in run(). Which intersections survive the dominance check?
The front view shows the archive. The scalarized view follows the raw
objectives during the midpoint solve, including the rejected intersection.
The scalar history shows -t because the local solver minimizes. The path
views use the observed range of the free coordinate t. The midpoint path
has constant x, so its projections omit the contour background.

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip recording. After import, run(keep_figures=True)
leaves the views open for inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.point import (
    OptimizationProblem,
    OptimizationStatus,
    ScalarizedParetoFrontOptions,
    ScalarizedParetoFrontResult,
    scalarized_pareto_front,
)


def _objectives(x: FloatArray) -> FloatArray:
    """Add the same penalty to both objectives at each interior design."""
    return np.column_stack((x, 1 - x)) + 3 * x * (1 - x)


def _midpoint_solve(result: ScalarizedParetoFrontResult) -> tuple[FloatArray, FloatArray, float]:
    """Check the illustrated line and the archive against the returned observations."""
    if result.status is not OptimizationStatus.EVALUATIONS_COMPLETED or result.ideal is None:
        raise ArithmeticError("The illustration requires a complete grid.")
    table = result.payoff_table
    indices = [
        i
        for i, row in enumerate(result.subproblems)
        if row.method == "normal-boundary-intersection" and np.allclose(row.parameters, [0.5, 0.5])
    ]
    if len(indices) != 1 or not np.allclose(table, [[0, 1], [1, 0]]):
        raise ArithmeticError("Expected the two endpoint minima and one midpoint solve.")
    row = result.subproblems[indices[0]]
    midpoint = row.parameters @ table
    direction = -(table - result.ideal).sum(axis=0)
    x, t = row.result.point
    hit = row.objectives
    if not (
        hit is not None
        and np.allclose(direction, [-1, -1])
        and np.isclose(direction @ (table[1] - table[0]), 0)
        and np.allclose([x, t], [0.5, -0.75])
        and np.allclose(hit, midpoint + t * direction)
        and np.allclose(hit, _objectives(np.array([[x]]))[0])
        and np.all(table < hit)
        and row.dominated_by_archive
        and indices[0] not in result.archive_indices
        and np.allclose(result.pareto_objectives[np.argsort(result.pareto_objectives[:, 0])], table)
    ):
        raise ArithmeticError("Both archived endpoints must dominate the midpoint intersection.")
    return midpoint, hit, float(t)


def _draw(
    figure: Figure, table: FloatArray, midpoint: FloatArray, hit: FloatArray, t: float
) -> None:
    """Show why comparing objective pairs removes the point on the midpoint line."""
    ink, gray = "#12283d", "#465971"
    blue, purple, orange = "#006795", "#742a7b", "#a63e14"
    figure.text(
        0.5, 0.935, "A boundary point can be dominated", ha="center", color=ink, fontsize=22
    )
    figure.text(
        0.5,
        0.875,
        "Normal boundary intersection searches one line at a time. "
        "Lower values are better for both objectives.",
        color=gray,
        fontsize=13,
        ha="center",
    )

    axes = figure.add_axes((0.08, 0.125, 0.48, 0.72))
    ticks = [0, 0.5, 1, 1.25]
    axes.set(
        aspect="equal",
        xlim=(-0.065, 1.48),
        ylim=(-0.065, 1.48),
        xticks=ticks,
        yticks=ticks,
        xlabel="First objective $f_1$",
        ylabel="Second objective $f_2$",
    )
    axes.spines[:].set_visible(False)
    axes.xaxis.label.set_color(ink)
    axes.yaxis.label.set_color(ink)
    axes.tick_params(colors=gray, length=0)
    axes.grid(color="#dce3eb", alpha=1, lw=0.85)
    axes.set_axisbelow(True)

    curve = _objectives(np.linspace(0, 1, 401)[:, None])
    axes.plot(*curve.T, lw=2.7, color=ink)
    axes.annotate(
        "Feasible curve",
        xy=(curve[52, 0], curve[52, 1]),
        xytext=(0.04, 1.38),
        color=ink,
        fontsize=13,
        arrowprops={"arrowstyle": "-", "color": ink, "lw": 1.2},
    )
    axes.plot(*table.T, color=blue, lw=2)
    axes.text(0.28, 0.82, "Payoff segment", ha="center", va="center", rotation=-45, color=blue)
    axes.plot(*np.stack([midpoint + 0.035, hit]).T, "--", color=purple, lw=2)
    axes.annotate(
        "",
        xy=(0.05, 0.05),
        xytext=(midpoint[0], midpoint[1]),
        arrowprops={"arrowstyle": "-|>", "mutation_scale": 18, "lw": 2, "color": purple},
    )
    axes.text(0.22, 0.11, "Larger $t$", color=purple, rotation=45, va="center", ha="center")
    axes.text(0.81, 0.91, "Normal through M", color=purple, rotation=45, ha="center", va="center")
    axes.text(0.85, 0.75, f"C at $t={t:.2f}$", color=purple, rotation=45, ha="center", va="center")
    corner = midpoint + np.array([[-0.05, 0.05], [0, 0.1], [0.05, 0.05]])
    axes.plot(*corner.T, color=gray, lw=1.2)
    axes.plot(*midpoint, "o", ms=10, mfc="white", mec=purple, mew=2, zorder=4)
    axes.text(0.5, 0.38, "M", ha="center", color=purple, fontsize=14)
    points = np.vstack((table, hit))
    for label, point in zip("ABC", points, strict=True):
        color = orange if label == "C" else blue
        axes.plot(
            *point, "s" if label == "C" else "o", ms=21, color=color, mec="white", mew=1.5, zorder=4
        )
        axes.text(
            point[0],
            point[1],
            label,
            fontsize=13,
            ha="center",
            va="center",
            color="white",
            zorder=5,
        )

    left = 0.60
    figure.text(left, 0.775, "1   Join the individual minima", color=blue, fontsize=15)
    figure.text(
        left,
        0.675,
        "A minimizes $f_1$. B minimizes $f_2$.\n"
        f"Equal weights give $M=({midpoint[0]:.2f}, {midpoint[1]:.2f})$.",
        fontsize=13,
        color=ink,
        linespacing=1.5,
    )
    figure.text(left, 0.59, "2   Maximize $t$ on the line", color=purple, fontsize=15)
    figure.text(
        left,
        0.445,
        "$(f_1, f_2) = M + t(-1,-1)$\n"
        "Here the line is perpendicular to AB.\n"
        "It meets the curve only at C.",
        color=ink,
        fontsize=13,
        linespacing=1.5,
    )
    figure.text(left, 0.36, "3   Compare the objective pairs", color=ink, fontsize=15)
    for x, label in zip(
        (left, 0.704, 0.782, 0.856), ("Point", "$f_1$", "$f_2$", "Archive"), strict=True
    ):
        figure.text(x, 0.30, label, color=gray, fontsize=12)
    for i, (name, pair) in enumerate(zip("ABC", points, strict=True)):
        y = 0.25 - i * 0.05
        color = orange if name == "C" else blue
        figure.text(left + 0.016, y, name, color=color, fontsize=13)
        figure.text(0.693, y, f"{pair[0]:.2f}", color=ink, fontsize=13)
        figure.text(0.771, y, f"{pair[1]:.2f}", color=ink, fontsize=13)
        figure.text(0.856, y, "Excluded" if name == "C" else "Kept", color=color, fontsize=13)
    figure.text(left, 0.073, "Both objectives are lower at A and B.", color=orange, fontsize=13)


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> ScalarizedParetoFrontResult:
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
    ScalarizedParetoFrontResult
        Archive and local results for two payoff runs and three intersections.

    Raises
    ------
    ArithmeticError
        A recorded decision disagrees with the worked example.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("normal_boundary_intersection", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(_objectives, [0.5], [0], [1])
        options = ScalarizedParetoFrontOptions(method="normal-boundary-intersection", partitions=2)
        result = scalarized_pareto_front(problem, options=options)
        intersection = explain_steps(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                intersection,
                folder,
                show_figures=show_figures,
                keep_figures=keep_figures,
                save_gifs=save_gifs,
                animate=animate,
            )
        return result


def explain_steps(front: ScalarizedParetoFrontResult) -> tuple[FloatArray, FloatArray, float]:
    """Trace the decisions and check the recorded result."""
    print("At the midpoint, the equal costs are", _objectives(np.array([[0.5]]))[0])
    midpoint, hit, t = _midpoint_solve(front)
    print(f"The line through {midpoint} meets the curve at {hit} for t = {t:.2f}.")
    print("Both archived endpoints dominate this intersection.")
    print(front.pareto_objectives)
    print(front.status.value, front.counts.objective, "objective evaluations")
    return midpoint, hit, t


def plot_run(
    result: ScalarizedParetoFrontResult,
    intersection: tuple[FloatArray, FloatArray, float],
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
        front = result
        midpoint, hit, t = intersection
        middle = next(
            row.result
            for row in front.subproblems
            if row.method == "normal-boundary-intersection" and np.allclose(row.parameters, 0.5)
        )
        names = ("$x$", "$t$")
        record("front", plots.plot_point_multiobjective_optimization_results(result))
        record("summary", plots.plot_results(middle, variable_names=names, show_contour=False))
        record(
            "dashboard",
            plots.plot_point_optimization_results(
                middle,
                design_variable_names=names,
                show_contour=False,
                show_surface=False,
                show_constraints=False,
                pairwise_projections=True,
                use_design_space_as_axis_limits=False,
                contour_use_design_space_limits=False,
            ),
        )
        record("matrix", plots.plot_design_matrix(middle, variable_names=names, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(
                middle,
                algorithm="Normal boundary intersection",
                variable_names=names,
                show_contour=False,
                include_arrow=False,
                use_design_space_as_axis_limits=False,
                contour_use_design_space_limits=False,
                animate=animate,
            ),
        )
        record(
            "objectives",
            plots.plot_point_scalarized_objective_results(
                middle, base_objectives=_objectives(middle.point_history[:, :1])
            ),
        )
        for i, summary in enumerate(
            plots.plot_point_design_variable_summaries(
                middle,
                design_variable_names=names,
                use_design_space_as_axis_limits=False,
            ),
            1,
        ):
            record(f"variable_{i}", summary)
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(10.5, 7), layout="none")
            _draw(figure, front.payoff_table, midpoint, hit, t)
        record("selection", figure)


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
