# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how constrained optimization by linear approximations (COBYLA) chooses a trial.

Minimize y subject to x <= 2 in a square with sides from 0 to 10.
The objective and constraint are affine, so the interpolation models are exact.
The initial design (5, 5) violates the constraint by 3. The other two initial
samples are (10, 5) and (5, 10). Neither improves the merit.
The horizontal sample raises only the constraint residual by 5.
The vertical sample raises only the cost by 5. Dividing by the spacing
gives slopes (1, 0) for the residual and (0, 1) for the cost.

The trust region is a disk of radius 5 about the initial design.
The smallest possible violation in the disk is zero. Every point in its
shaded cap attains this value. Among those points, COBYLA selects the one
with the lowest y. Moving at least 3 units left leaves at most 4 units
of downward movement. The two legs in decision.png explain one trial.
The solver evaluates only their combined displacement.

The first trial minimizes y in the cap. The full square allows a lower
value. All points with y = 0 and 0 <= x <= 2 are global minimizers.

Inspect run().history[0].simplex. Which point did the trial replace?
How far could the solver move down if the disk radius were only 3?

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

from designoptpy.core.io import RunArchive
from designoptpy.core.plotting.style import GOOD_COLOR, darker_color
from designoptpy.point import (
    CobylaIteration,
    CobylaOptions,
    ConstrainedOptimizationResult,
    LinearConstraints,
    OptimizationProblem,
    cobyla,
)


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
        else RunArchive("cobyla", results_folder=Path(results_folder))
    ) as archive:
        constraint = LinearConstraints(
            dimension=2, inequality_matrix=np.array([[1.0, 0.0]]), inequality_rhs=np.array([2.0])
        )
        problem = OptimizationProblem.from_bounds(
            lambda points: points[:, 1], [5, 5], [0, 0], [10, 10], linear_constraints=constraint
        )
        options = CobylaOptions(initial_radius=5, retain_simplex=True)
        result = cobyla(problem, options=options)
        explain_steps(result, constraint, options)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(
    result: ConstrainedOptimizationResult, constraint: LinearConstraints, options: CobylaOptions
) -> None:
    """Trace the decisions and check the recorded result."""
    first = result.history[0]
    assert isinstance(first, CobylaIteration)
    x, y = result.initial_point
    assert constraint.inequality_rhs is not None
    left = x - constraint.inequality_rhs[0]
    down = np.sqrt(options.initial_radius**2 - left**2)
    print("Motion to the boundary", left, "Remaining downward reach", down)
    print("Lowest point in the cap", np.array([x - left, y - down]), "Recorded", first.point)
    print("First updated simplex", first.simplex)
    print(result.status.value, result.point, "Residual x - 2", result.point[0] - 2)
    print("Cost", result.objective_value, "Minimum 0")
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

    method = "COBYLA"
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
            figure = plt.figure(figsize=(11.5, 6.5), layout="none")
            first = result.history[0]
            assert isinstance(first, CobylaIteration)
            _draw(figure, result, first)
        record("decision", figure)


def _draw(figure: Figure, result: ConstrainedOptimizationResult, step: CobylaIteration) -> None:
    """Show the two coordinate changes of the single accepted trust step."""
    center = result.initial_point
    x0, y0 = center
    x, y = step.point
    radius = step.radius
    ink, gray = "#12283d", "#475e72"
    blue, purple, green = "#205d94", "#902563", darker_color(GOOD_COLOR)
    halo = [withStroke(linewidth=4, foreground="white")]

    figure.suptitle("How COBYLA chooses a step in two stages", fontsize=22, color=ink, y=0.965)
    figure.text(
        0.5,
        0.86,
        "Minimize the cost $y$ subject to $x \\leq 2$ within a trust region of radius 5.",
        ha="center",
        color=gray,
        fontsize=15,
    )
    axes = figure.add_axes((0.055, 0.11, 0.46, 0.695))
    axes.set(
        xlim=(-0.5, 10.5),
        ylim=(-0.5, 10.5),
        aspect="equal",
        xticks=[0, x, x0, 10],
        yticks=[0, y, y0, 10],
        xlabel="$x$",
        ylabel="$y$",
    )
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0, colors=gray)
    axes.grid(False)

    # The cap contains every possible outcome of the feasibility stage.
    horizontal = np.linspace(x0 - radius, x, 301)
    half_height = np.sqrt(radius**2 - (horizontal - x0) ** 2)
    axes.fill_between(
        horizontal,
        y0 - half_height,
        y0 + half_height,
        facecolor="#e1f3eb",
        edgecolor="#488165",
        hatch="///",
        lw=0,
    )
    axes.add_patch(Circle((x0, y0), radius, fill=False, lw=2, edgecolor=gray))
    axes.plot([x, x], [0, 10], "--", color=blue, lw=1.6)
    axes.plot([0, x], [y, y], ":", color=gray, lw=1.5)
    axes.text(5.2, 8.15, "Trust region", color=gray, ha="center", fontsize=14)
    axes.text(x - 0.25, 9.6, f"$x={x:.0f}$", color=blue, va="center", ha="right")

    for start, end, color, gap in (
        ((x0, y0), (x, y0), blue, 4),
        ((x, y0), (x, y), purple, 9),
    ):
        axes.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": 2.5,
                "mutation_scale": 19,
                "shrinkA": 0,
                "shrinkB": gap,
            },
        )
    axes.text((x0 + x) / 2, y0 + 0.28, f"{x0 - x:.0f} left", ha="center", color=blue)
    axes.text(x + 0.34, y0 - 0.62, f"{y0 - y:.0f} down", va="center", color=purple)
    axes.plot([x, x0], [y, y0], color=ink, lw=1.8, ls=(0, (5, 3)))
    axes.text(
        4.30,
        1.90,
        f"Step length {radius:.0f}",
        fontsize=14,
        color=ink,
        rotation=np.degrees(np.arctan2(y0 - y, x0 - x)),
        ha="center",
    )
    axes.plot(x0, y0, "o", ms=11, color=blue, mec="white", mew=1.4, zorder=5)
    axes.text(x0 + 0.43, y0 + 0.15, f"Start $({x0:.0f}, {y0:.0f})$", va="center", color=blue)
    axes.plot(x, y, "D", ms=12, color=green, mec="white", mew=1.5, zorder=5)
    axes.text(
        x + 0.55,
        y + 0.05,
        f"Accepted $({x:.0f}, {y:.0f})$",
        va="center",
        color=green,
        path_effects=halo,
    )

    figure.text(0.54, 0.70, "1. Minimize violation", color=blue, fontsize=17)
    figure.text(
        0.54,
        0.665,
        "At the start, $x$ exceeds its limit by 3.\n"
        "Moving left by at least 3 reaches the striped\n"
        "region. Every point there satisfies the limit.",
        color=ink,
        fontsize=14,
        va="top",
        linespacing=1.45,
    )
    figure.text(0.54, 0.43, "2. Minimize cost at zero violation", color=purple, fontsize=17)
    figure.text(
        0.54,
        0.395,
        "Going farther left leaves less room to descend.\n"
        "At $x=2$, the drop is 4 since $3^2+4^2=5^2$.",
        color=ink,
        fontsize=14,
        va="top",
        linespacing=1.45,
    )
    figure.text(
        0.54,
        0.255,
        "The arrows describe one trial. COBYLA evaluates\n"
        f"only the endpoint, where $y = {step.objective_value:.0f}$.",
        linespacing=1.6,
        color=ink,
        va="top",
        fontsize=14,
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
