# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare how two methods choose a first direction at the same feasible start.

Both methods minimize -x1 - x2/2 from the origin. Raising either coordinate
improves the objective, but x2 must stay at or below 0.25. The slack is the
distance 0.25 from the start to this horizontal limit. Each component of
the direction d lies between -1 and 1. Each method maximizes a common
margin b for objective decrease and motion into the feasible region.

Zoutendijk omits the inequality from its direction search because the slack
exceeds its activity tolerance. The direction points up and right. The line
search halves the step length twice to stay feasible.

Topkis-Veinott uses the slack in the direction search. To obtain an improvement
margin b, it requires both ``b <= d1 + d2/2`` and ``b <= 0.25 - d2``. For d1 = 1,
the largest common margin occurs at d2 = -0.5. This direction points down and
right. The solver can take the full step and improve the objective more.

Both runs continue to the corner (2.25, 0.25), where both variables
are as large as allowed. At the horizontal limit, Zoutendijk uses a
push-off factor of two. This requires d2 <= -2b and gives (1, -1).
The next full step can then reach the corner exactly.

After topkis, zoutendijk = run(), compare their first three points.
Look at decision.png for the first steps and constraints.png for the
full Topkis-Veinott path.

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
from matplotlib.figure import Figure

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    ConstrainedOptimizationResult,
    FeasibleDirectionsIteration,
    FeasibleDirectionsOptions,
    LinearConstraints,
    OptimizationProblem,
    feasible_directions,
)

_LIMIT = 0.25


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> tuple[ConstrainedOptimizationResult, ConstrainedOptimizationResult]:
    """Run the lesson and optionally draw the recorded steps.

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
    tuple[ConstrainedOptimizationResult, ConstrainedOptimizationResult]
        Full Topkis-Veinott and Zoutendijk runs, in that order.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("feasible_directions", results_folder=Path(results_folder))
    ) as archive:
        gradient = np.array([-1.0, -0.5])
        row = np.array([[0.0, 1.0]])
        problem = OptimizationProblem.from_bounds(
            lambda points: points @ gradient,
            [0, 0],
            [-3, -3],
            [2.25, 3],
            linear_constraints=LinearConstraints(2, row, np.array([_LIMIT])),
        )
        topkis, zoutendijk = (
            feasible_directions(
                problem,
                options=options,
                gradient_function=lambda _, point: gradient,
                jacobian_function=lambda _, point: (row, np.empty((0, 2))),
            )
            for options in (
                FeasibleDirectionsOptions(),
                FeasibleDirectionsOptions(variant="zoutendijk", push_off_factors=2.0),
            )
        )
        result = (topkis, zoutendijk)
        explain_steps(topkis, zoutendijk, gradient, problem)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(
    topkis: ConstrainedOptimizationResult,
    zoutendijk: ConstrainedOptimizationResult,
    gradient: FloatArray,
    problem: OptimizationProblem,
) -> None:
    """Trace the decisions and check the recorded result."""
    # At d1 = 1 the two margins agree when 1 + d2/2 = slack - d2.
    d2 = (_LIMIT - 1) / 1.5
    print("Predicted Topkis-Veinott direction", [1.0, d2])
    print("Without the inactive inequality both components can reach 1.")
    target = np.array([2.25, _LIMIT])
    for name, result in (("Topkis-Veinott", topkis), ("Zoutendijk", zoutendijk)):
        first = result.history[0]
        assert isinstance(first, FeasibleDirectionsIteration)
        print(name, "Direction", first.direction, "Slope", gradient @ first.direction)
        print("Step length", first.step_size, "First point", first.point)
        path = result.point_history
        feasible = np.all(problem.bounds.contains(path)) and np.all(path[:, 1] <= _LIMIT)
        print(result.status.value, result.point, "Entire path feasible", feasible)
        print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
        print(f"{result.n_iterations} iterations, {result.counts.objective} objective evaluations")


def plot_run(
    results: tuple[ConstrainedOptimizationResult, ConstrainedOptimizationResult],
    folder: Path | None,
    show: bool,
    keep: bool,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting import figure_style
    from designoptpy.point import plotting as plots

    method = "Topkis-Veinott"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        result, zoutendijk = results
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
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        record(
            "constraints",
            plots.plot_constraint_optimization_progress(
                result, optimization_method=method, animate=None if animate else False
            ),
        )
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(9.6, 7.5))
            first, second = result.history[0], zoutendijk.history[0]
            assert isinstance(first, FeasibleDirectionsIteration)
            assert isinstance(second, FeasibleDirectionsIteration)
            _draw(figure, first, second)
        record("decision", figure)


def _draw(
    figure: Figure, topkis: FeasibleDirectionsIteration, zoutendijk: FeasibleDirectionsIteration
) -> None:
    """Draw solid steps to the accepted points and a dashed arrow for unused motion."""
    axes = figure.subplots()
    ink, gray = "#12283d", "#465b70"
    blue, purple = TOL_BRIGHT["blue"], TOL_BRIGHT["purple"]
    axes.set_title("A nearby constraint changes the search direction", fontsize=18, pad=38)
    axes.text(
        0.5,
        1.035,
        r"Minimize $-x_1 - x_2/2$ from the origin subject to $x_2 \leq 0.25$",
        transform=axes.transAxes,
        ha="center",
        color=gray,
        fontsize=13,
    )
    axes.set_aspect("equal")
    axes.set(xlim=(-0.7, 2), ylim=(-0.8, 1.2), xlabel=r"$x_1$", ylabel=r"$x_2$")
    axes.set_xticks([0, 0.5, 1, 1.5])
    axes.set_yticks([-0.5, 0, 0.5, 1])
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)
    axes.axhspan(-0.8, _LIMIT, color="#edf5f0")
    axes.plot([-0.22, 0], [0, 0], color=gray, linewidth=1)
    axes.axhline(_LIMIT, color=gray, linewidth=1.5)
    axes.text(1.93, _LIMIT + 0.045, r"Feasible at or below $x_2 = 0.25$", ha="right", color=gray)
    axes.annotate(
        "",
        xy=(-0.18, _LIMIT),
        xytext=(-0.18, 0),
        arrowprops={"arrowstyle": "<->", "color": gray, "lw": 1.5},
    )
    axes.text(-0.24, _LIMIT / 2, f"Slack {_LIMIT:g}", ha="right", va="center", color=gray)

    axes.text(
        -0.6,
        0.98,
        "Zoutendijk omits the limit when choosing $d$\n"
        rf"because the slack exceeds $\varepsilon = {zoutendijk.epsilon:g}$.",
        va="top",
        color=ink,
        linespacing=1.55,
    )
    axes.text(
        -0.6,
        -0.52,
        "Topkis-Veinott uses the slack to choose $d$\nand turns toward the feasible interior.",
        va="top",
        color=ink,
        linespacing=1.5,
    )

    for step, color in ((zoutendijk, purple), (topkis, blue)):
        # The origin makes the direction tip d and the accepted design alpha*d.
        x, y = step.point
        axes.annotate(
            "",
            xy=(x, y),
            xytext=(0, 0),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 3, "shrinkB": 6},
        )
        if step.step_size < 1:
            head = step.point + 0.94 * (step.direction - step.point)
            axes.plot(*np.column_stack((step.point, head)), "--", color=color, lw=2.5)
            axes.annotate(
                "",
                xy=(step.direction[0], step.direction[1]),
                xytext=(head[0], head[1]),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": color,
                    "lw": 2.5,
                    "shrinkA": 0,
                    "shrinkB": 0,
                    "mutation_scale": 18,
                },
            )
        axes.plot(x, y, "o", ms=11, color=color, markeredgecolor="white", zorder=4)
    axes.plot(0, 0, "o", ms=10, color=ink, markeredgecolor="white", zorder=4)
    axes.text(0, -0.085, "Start", ha="center", va="top", color=ink)
    axes.text(
        zoutendijk.direction[0] + 0.05,
        zoutendijk.direction[1],
        "Zoutendijk direction\n"
        + rf"$d = ({zoutendijk.direction[0]:g}, {zoutendijk.direction[1]:g})$",
        va="center",
        color=purple,
        linespacing=1.5,
    )
    axes.text(
        zoutendijk.point[0] + 0.08,
        zoutendijk.point[1] - 0.055,
        rf"Accepted after two halvings   $\alpha = {zoutendijk.step_size:g}$"
        + "\n"
        + f"Objective decrease  {-zoutendijk.objective_value:g}",
        linespacing=1.45,
        va="top",
        color=purple,
    )
    axes.text(
        topkis.point[0] + 0.06,
        topkis.point[1],
        "Topkis-Veinott direction\n"
        + rf"$d = ({topkis.direction[0]:g}, {topkis.direction[1]:g})$"
        + "\n"
        + rf"Full step accepted   $\alpha = {topkis.step_size:g}$"
        + "\n"
        + f"Objective decrease  {-topkis.objective_value:g}",
        va="center",
        color="#305f90",
        linespacing=1.5,
    )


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
