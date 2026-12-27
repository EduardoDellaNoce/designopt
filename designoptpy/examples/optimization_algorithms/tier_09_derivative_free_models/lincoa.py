# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why LINCOA can sample outside a linear constraint and step along its boundary.

Linearly constrained optimization by quadratic approximation (LINCOA)
fits a model to the cost at five initial designs in this example.
The cost is ``2(x - 1)^2 + 2y^2``. The linear constraint is ``x + y <= 0``.

The samples one unit to either side of the start determine the curvature
along each axis. Along x, the second difference is 8 - 2(2) + 0 = 4.
Along y, it is 4 - 2(2) + 4 = 4. Both calculations use an infeasible
sample. The cost must be defined there. The first model sets the unknown
mixed derivative to zero. This reproduces the cost exactly here.

At the start, moving toward the cheapest sample violates the constraint.
The active constraint restricts the search to directions along the boundary.
On that line, y = -x and the cost is ``4(x - 0.5)^2 + 1``. The first
trust step reaches its minimum within the trust radius. Each cost contour
is a circle around (1, 0). The smallest circle that touches the feasible
region gives the solution. See :mod:`designoptpy.point.methods.lincoa`.

Compare decision.png with run().history[0].interpolation_points.
Remove the samples with x + y > 0. Can the remaining costs still determine both curvatures?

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
from matplotlib.patches import Circle
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, darker_color
from designoptpy.point import (
    ConstrainedOptimizationResult,
    LincoaIteration,
    LincoaOptions,
    LinearConstraints,
    OptimizationProblem,
    lincoa,
)


def _cost(points: FloatArray) -> FloatArray:
    """Return twice the squared distance to the unconstrained minimum."""
    x, y = points.T
    cost: FloatArray = 2 * (x - 1) ** 2 + 2 * y**2
    return cost


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> ConstrainedOptimizationResult:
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
    ConstrainedOptimizationResult
        Full run with the recorded decisions.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("lincoa", results_folder=Path(results_folder))
    ) as archive:
        limit = LinearConstraints(2, np.array([[1.0, 1.0]]), np.zeros(1))
        problem = OptimizationProblem.from_bounds(
            _cost, [0, 0], [-2, -2], [2, 2], linear_constraints=limit
        )
        result = lincoa(problem, options=LincoaOptions(retain_model=True))
        explain_steps(result, limit)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(result: ConstrainedOptimizationResult, limit: LinearConstraints) -> None:
    """Trace the decisions and check the recorded result."""
    first = result.history[0]
    assert isinstance(first, LincoaIteration)
    points, values = first.interpolation_points, first.interpolation_values
    assert points is not None and values is not None
    samples = np.eye(2)
    curvatures = _cost(samples) - 2 * _cost(np.zeros((1, 2))) + _cost(-samples)
    print(
        "Cheapest sample",
        points[values.argmin()],
        "Infeasible samples",
        points[~limit.evaluate(points).feasible()],
    )
    print("Second differences", curvatures, "Recorded Hessian", first.model_hessian)
    print("Minimum on y = -x at (0.5, -0.5). Recorded trial", first.trial_point)
    print("Final residual x + y", result.point.sum())

    target = np.array([0.5, -0.5])
    print(result.status.value, result.point, "Cost", result.objective_value)
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print("Iterations", result.n_iterations, "Objective evaluations", result.counts.objective)


def plot_run(
    result: ConstrainedOptimizationResult,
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

    method = "LINCOA"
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
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        record(
            "constraints",
            plots.plot_constraint_optimization_progress(
                result, optimization_method=method, animate=None if animate else False
            ),
        )
        for number, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{number}", view)
        with plt.rc_context(figure_style(font_size=14)):
            figure = plt.figure(figsize=(11.5, 7.5), layout="none")
            first = result.history[0]
            assert isinstance(first, LincoaIteration)
            limit = result.problem.linear_constraints
            assert limit is not None
            _draw(figure, first, limit)
        record("decision", figure)


def _draw(figure: Figure, first: LincoaIteration, limit: LinearConstraints) -> None:
    """Show the initial sample costs and enlarge the region of the first step."""
    points, values = first.interpolation_points, first.interpolation_values
    assert points is not None and values is not None
    center, trial = first.model_center, first.trial_point
    assert trial is not None
    feasible = limit.evaluate(points).feasible()
    target = points[values.argmin()]
    initial = values[np.all(points == center, axis=1)][0]

    ink, gray = "#12283d", "#42566e"
    blue, red, green = "#205d94", darker_color(BAD_COLOR), darker_color(GOOD_COLOR)
    halo = [withStroke(linewidth=2.5, foreground="white")]
    shaded_halo = [withStroke(linewidth=2.5, foreground="#e1f1eb")]
    figure.suptitle(
        "LINCOA samples across the constraint and steps along it", y=0.97, fontsize=22, color=ink
    )
    figure.text(
        0.5,
        0.875,
        r"Minimize $f = 2(x-1)^2 + 2y^2$ subject to $x+y \leq 0$.  The shaded side is feasible.",
        ha="center",
        color=gray,
        fontsize=16,
    )
    samples = figure.add_axes((0.075, 0.22, 0.39, 0.54))
    step = figure.add_axes((0.565, 0.22, 0.39, 0.54))
    for axes, title, left, right, ticks in (
        (samples, "Fit a model to five samples", -1.35, 1.35, [-1, 0, 1]),
        (step, "The model guides the first step", -0.32, 1.38, [0, 0.5, 1]),
    ):
        axes.set_title(title, fontsize=17, pad=12, color=ink)
        axes.set(
            xlim=(left, right),
            ylim=(-right, -left),
            xticks=ticks,
            yticks=[-t for t in ticks],
            xlabel="$x$",
            ylabel="$y$",
            aspect="equal",
        )
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0, colors=gray)
        axes.yaxis.labelpad = 10
        axes.grid(False)
        axes.fill([left, left, right], [-right, -left, -right], color="#e1f1eb", lw=0)
        axes.plot([left, right], [-left, -right], color=ink, linewidth=1.9)
        axes.annotate(
            "$x+y=0$",
            xy=(0.93, 0.07),
            xytext=(0.75, 0.055),
            xycoords="axes fraction",
            textcoords="axes fraction",
            color=ink,
            ha="center",
            va="center",
            path_effects=shaded_halo,
            arrowprops={"arrowstyle": "-", "color": ink},
        )

    for x, y in points:
        if np.allclose([x, y], center):
            continue
        samples.plot([center[0], x], [center[1], y], "--", lw=1.5, color="#708196")
    for (x, y), value, inside in zip(points, values, feasible, strict=True):
        color = blue if inside else red
        samples.plot(
            x,
            y,
            "o" if inside else "X",
            color=color,
            ms=13 if inside else 15,
            mec="white",
            mew=1.4,
            zorder=5,
        )
        samples.annotate(
            f"Cost {value:.0f}",
            xy=(x, y),
            xytext=(0 if x else 16, 12 if y == 0 else 0),
            textcoords="offset points",
            ha="center" if x != 0 else "left",
            va="bottom" if y == 0 else "center",
            color=color,
            path_effects=shaded_halo if x < 0 or y < 0 else halo,
        )

    # The cost contour through the accepted trial is tangent to the boundary.
    radius = float(np.linalg.norm(target - trial))
    step.add_patch(
        Circle(
            (target[0], target[1]),
            radius,
            fill=False,
            lw=1.8,
            edgecolor=gray,
        )
    )
    step.plot(*target, "X", color=red, ms=15, mec="white", mew=1.4, zorder=5)
    step.text(
        1, 0.14, f"Infeasible, cost {values.min():.0f}", color=red, ha="center", path_effects=halo
    )
    step.plot(*center, "o", color=blue, ms=13, mec="white", mew=1.4, zorder=5)
    step.annotate(
        "",
        xy=(trial[0], trial[1]),
        xytext=(center[0], center[1]),
        arrowprops={
            "arrowstyle": "-|>",
            "color": green,
            "lw": 3.2,
            "shrinkA": 7,
            "shrinkB": 12,
            "mutation_scale": 14,
            "path_effects": [withStroke(linewidth=5.0, foreground="white")],
        },
        zorder=4,
    )
    step.plot(*trial, "D", color=green, mec="white", mew=1.5, ms=13, zorder=5)
    step.text(
        -0.2, -0.17, f"Start\nCost {initial:.0f}", color=blue, va="top", ha="left", linespacing=1.25
    )
    step.text(
        0.39,
        -0.61,
        f"Feasible minimum\nCost {first.objective_value:.0f}",
        color=green,
        va="top",
        ha="right",
        linespacing=1.25,
    )
    step.annotate(
        f"Model cost {first.objective_value:.0f}",
        xy=(target[0], target[1] - radius),
        xytext=(1, -0.43),
        ha="center",
        color=gray,
        arrowprops={"arrowstyle": "-", "color": gray, "shrinkB": 4},
    )
    figure.text(
        0.27,
        0.055,
        "Curvature along $x$ is $8-2(2)+0=4$.\nThe 0 comes from the infeasible sample at $(1,0)$.",
        ha="center",
        color=ink,
        fontsize=14,
        linespacing=1.35,
    )
    figure.text(
        0.76,
        0.055,
        "The model equals $f$. Its minimizer $(1,0)$ is infeasible.\n"
        "The step follows the line to the lowest feasible cost.",
        ha="center",
        color=ink,
        fontsize=14,
        linespacing=1.35,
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
