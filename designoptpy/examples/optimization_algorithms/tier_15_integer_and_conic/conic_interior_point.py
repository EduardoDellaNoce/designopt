# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Find the smallest circle that covers three points with second-order cones.

The design is the radius r and the center (x, y). For each point (a, b),
the distance from the center must be at most r. A second-order cone contains
vectors whose first entry is at least the Euclidean norm of the remaining entries.
Thus the three entries (r, x - a, y - b) form one cone constraint per point.
Minimizing the first design variable finds the smallest enclosing circle.

An independent check uses symmetry. The points are A (0, 0), B (6, 0) and C (3, 4).
At any height y, moving the center to x = 3 reduces the larger distance to A and B.
It also reduces the distance to C. On this line the first distance is sqrt(9 + y²).
The distance to C is |4 - y|. The larger of the two decreases until they meet,
then increases. Solving 9 + y² = (4 - y)² gives y = 7/8 and r = 25/8.

The feasible circle gives an upper bound on the minimum radius. The dual
multipliers give a lower bound. Their gap measures how much smaller any
feasible circle could be. See :mod:`designoptpy.point.methods.conic_interior_point`.

A predictor estimates how close a step comes to the cone boundary. A
corrector adjusts that direction. Internal slack blocks stay inside the
cones, but the trial circle can still miss a point. The largest uncovered
distance measures its primal residual.

For a lower bound, take three multiplier blocks z in the same cones as
the slacks. The vector h stacks (0, -a, -b) for the three points.
Each block has a nonnegative dot product with its slack by
the Cauchy-Schwarz inequality. If the blocks sum to (1, 0, 0), adding
the products gives r + h @ z >= 0. Thus -h @ z bounds every feasible radius.

Compare the first circle with decision.png. How much does it miss by?::

    from examples.optimization_algorithms.tier_15_integer_and_conic import conic_interior_point
    trial = conic_interior_point.run(results_folder=None,show_figures=False, max_steps=1)
    print(trial.status, trial.history[0].primal_residual, trial.dual_lower_bound)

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
from designoptpy.core.plotting.style import GOOD_COLOR, ITEM_COLORS, darker_color
from designoptpy.point import (
    ConicInteriorPointIteration,
    ConicInteriorPointOptions,
    ConicProgram,
    ConicProgrammingResult,
    OptimizationStatus,
    SecondOrderCone,
    solve_conic_program,
)

POINTS = np.array([[0.0, 0.0], [6.0, 0.0], [3.0, 4.0]])


def run(
    *,
    max_steps: int = 100,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> ConicProgrammingResult:
    """Solve the enclosing-circle problem and check the radius by symmetry.

    Parameters
    ----------
    max_steps : int
        Nonnegative limit on predictor-corrector pairs.
    results_folder : str, Path or None, default="RESULTS"
        Parent of the run folder. None writes no files.
    show_figures : bool, default=True
        Show the figures after recording the run.
    keep_figures : bool, default=False
        Leave the figures open for inspection and return without waiting.
    animate : bool
        False selects still figures only.
    save_gifs : bool
        Save each replay alongside its still image.

    Returns
    -------
    ConicProgrammingResult
        Certified radius, center, bounds and recorded interior-point steps.

    Raises
    ------
    ArithmeticError
        The bounds or the three tight distances disagree with the geometric solution.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("conic_interior_point", results_folder=Path(results_folder))
    ) as archive:
        # For each point (a, b), h - G @ [r, x, y] must give [r, x - a, y - b].
        program = ConicProgram(
            c=np.array([1.0, 0.0, 0.0]),
            A=np.empty((0, 3)),
            b=np.empty(0),
            G=np.tile(-np.eye(3), (len(POINTS), 1)),
            h=np.column_stack((np.zeros(len(POINTS)), -POINTS)).ravel(),
            cones=(SecondOrderCone(3),) * len(POINTS),
        )

        result = solve_conic_program(
            program, options=ConicInteriorPointOptions(max_iterations=max_steps)
        )
        explain_steps(result, program)
        distances, gap = (
            check_solution(result)
            if result.status is OptimizationStatus.OPTIMAL
            else (np.linalg.norm(POINTS - result.point[1:], axis=1), None)
        )
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                distances,
                gap,
                folder,
                show_figures,
                keep_figures,
                animate=animate,
                save_gifs=save_gifs,
            )
        return result


def explain_steps(result: ConicProgrammingResult, program: ConicProgram) -> None:
    """Trace the decisions and check the recorded result."""
    if result.history:
        first = result.history[0]
        assert isinstance(first, ConicInteriorPointIteration)
        distances = np.linalg.norm(POINTS - first.point[1:], axis=1)
        missed = max(0.0, distances.max() - first.point[0])
        print(
            "First step length",
            first.step_length,
            "Largest uncovered distance",
            missed,
            "Recorded residual",
            first.primal_residual,
        )

    # Work in units of 1/64. Each integer triple lies on its cone boundary.
    blocks = np.array([[25, -24, -7], [25, 24, -7], [14, 0, 14]])
    radii, dx, dy = blocks.T
    if not (
        np.all(radii >= 0)
        and np.array_equal(radii**2, dx**2 + dy**2)
        and np.array_equal(blocks.sum(axis=0), [64, 0, 0])
    ):
        raise ArithmeticError("Each multiplier must lie in its cone and the three must balance.")
    lower = -program.h @ blocks.ravel() / 64
    print(f"Hand calculation gives radius >= {lower:g}.")
    if lower != 25 / 8:
        raise ArithmeticError("The hand calculation must match the radius from symmetry.")
    print(
        result.status.value,
        result.point,
        "Steps",
        result.n_iterations,
        "Lower bound",
        result.dual_lower_bound,
        "Candidate cost",
        result.objective_value,
        "Gap",
        result.duality_gap,
    )


def check_solution(result: ConicProgrammingResult) -> tuple[FloatArray, float]:
    """Check the full run and return the data for the decision figure."""
    radius, x, y = result.point
    distances = np.linalg.norm(POINTS - result.point[1:], axis=1)
    lower, upper, gap = result.dual_lower_bound, result.objective_value, result.duality_gap
    if not (
        result.status is OptimizationStatus.OPTIMAL
        and result.feasible
        and lower is not None
        and lower <= 25 / 8 <= upper
        and gap is not None
        and 0 <= gap < 1e-8
        and np.allclose(result.point, [25 / 8, 3, 7 / 8], atol=1e-8, rtol=0.0)
        and np.allclose(distances, radius, atol=1e-8, rtol=0.0)
    ):
        raise ArithmeticError("The solver must certify radius 25/8 at center (3, 7/8).")
    print(f"The center is ({x:.6f}, {y:.6f}). The radius is {radius:.6f}.")
    for name, distance in zip("ABC", distances, strict=True):
        print(f"Distance to {name} = {distance:.6f}.")
    print(f"{lower:.17g} <= minimum radius <= {upper:.17g}.")
    return distances, gap


def plot_run(
    result: ConicProgrammingResult,
    distances: FloatArray,
    gap: float | None,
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

    method = "Conic interior point"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(
                result,
                algorithm=method,
                show_contour=False,
                use_design_space_as_axis_limits=False,
                variable_names=("Radius", "Center x", "Center y"),
                animate=animate,
            ),
        )
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        if gap is not None:
            with plt.rc_context(figure_style(font_size=14)):
                figure = plt.figure(figsize=(13.2, 7.6), layout="none")
                _draw(figure, POINTS, result.point, distances, result.n_iterations, gap)
            record("decision", figure)


def _draw(
    figure: Figure,
    points: FloatArray,
    design: FloatArray,
    distances: FloatArray,
    iterations: int,
    gap: float,
) -> None:
    """Connect the three tight radii to the two competing distance curves."""
    ink, gray = "#12283d", "#42566e"
    blue, purple, green = darker_color(ITEM_COLORS[0], 0.85), "#833978", darker_color(GOOD_COLOR)
    halo = [withStroke(linewidth=4, foreground="white")]
    radius, x, y = design

    figure.suptitle(
        "How small can a circle covering three points be?", y=0.965, fontsize=22, color=ink
    )
    figure.text(
        0.5,
        0.865,
        r"Minimize $r$.   Each point $(a,b)$ gives one second-order cone constraint "
        r"$\sqrt{(x-a)^2+(y-b)^2}\leq r$.",
        ha="center",
        color=gray,
        fontsize=16,
    )
    circle = figure.add_axes((0.015, 0.205, 0.445, 0.555))
    chart = figure.add_axes((0.55, 0.245, 0.41, 0.515))
    circle.set_title("All three points touch the circle", color=ink, fontsize=17, pad=13)
    circle.set(xlim=(-2.1, 8.1), ylim=(-2.5, 4.85), aspect="equal")
    circle.set_axis_off()
    circle.add_patch(Circle((x, y), radius, fc="#f2f7fb", ec=ink, lw=2))
    circle.plot([0, 6], [0, 0], color="#899bad", lw=1.4)
    circle.plot([x, x], [0, y], color=gray, lw=1.5)
    circle.text(x, -0.34, "$y=0$", color=gray, ha="center", va="center")
    circle.text(x + 0.14, 0.32, f"{y:.3f}", color=gray, va="center")
    for i, (name, (a, b)) in enumerate(zip("ABC", points, strict=True)):
        color = purple if name == "C" else blue
        circle.plot([x, a], [y, b], color=color, lw=2.6, ls="--" if name == "C" else "-")
        circle.plot(a, b, "o", color=color, ms=13, mec="white", mew=1.5)
        circle.annotate(
            f"{name} ({a:g}, {b:g})",
            (a, b),
            xytext=((-13, -5), (13, -5), (0, 15))[i],
            textcoords="offset points",
            ha=("right", "left", "center")[i],
            va="center",
            color=color,
        )
        circle.annotate(
            f"{distances[i]:.3f}",
            ((x + a) / 2, (y + b) / 2),
            xytext=((0, 19), (0, 19), (12, 0))[i],
            textcoords="offset points",
            ha="left" if i == 2 else "center",
            va="center",
            color=color,
        )
    circle.plot(x, y, "D", color=green, ms=12, mec="white", mew=1.5)
    circle.annotate(
        f"Center\n({x:.0f}, {y:.3f})",
        xy=(x, y),
        xytext=(-12, 49),
        textcoords="offset points",
        ha="right",
        va="center",
        color=green,
        linespacing=1.3,
        arrowprops={"arrowstyle": "-", "color": green, "lw": 1.2, "shrinkB": 9},
    )

    chart.set_title("The farthest point sets the required radius", color=ink, fontsize=17, pad=13)
    chart.set(
        xlim=(0, 2), ylim=(1.97, 4.1), xlabel="Center height $y$ at $x=3$", ylabel="Radius $r$"
    )
    chart.set_xticks([0, 0.5, 1, 1.5, 2], ["0", "0.5", "1", "1.5", "2"])
    chart.set_yticks([2, 2.5, 3, 3.5, 4], ["2", "2.5", "3", "3.5", "4"])
    chart.spines[:].set_visible(False)
    chart.tick_params(length=0, pad=7, colors=gray)
    chart.xaxis.label.set_color(ink)
    chart.yaxis.label.set_color(ink)
    chart.grid(False)
    chart.grid(axis="y", color="#d4dee8", linewidth=1, alpha=1)
    chart.set_axisbelow(True)
    height = np.sort(np.r_[np.linspace(0, 2, 301), y])
    base = np.hypot(3, height)
    top = 4 - height
    chart.fill_between(height, np.maximum(base, top), 4.1, color="#e0f2eb")
    chart.plot(height, base, color=blue, lw=2.6)
    chart.plot(height, top, "--", color=purple, lw=2.6)
    chart.text(1.13, 3.82, "Covers all three points", color=green, ha="center")
    chart.text(0.05, 3.40, r"To C   $4-y$", color=purple, path_effects=halo)
    chart.text(1.23, 3.08, r"To A and B   $\sqrt{9+y^2}$", color=blue, path_effects=halo)
    chart.plot([0, y, y], [radius, radius, 2], ":", color=green, lw=1.8)
    chart.plot(y, radius, "D", ms=12, color=green, mec="white", mew=1.5)
    chart.annotate(
        f"Minimum\n$y={y:.3f},\\ r={radius:.3f}$",
        xy=(y, radius),
        xytext=(0.41, 2.23),
        color=green,
        ha="center",
        linespacing=1.3,
        arrowprops={"arrowstyle": "->", "color": green, "lw": 1.5, "shrinkB": 9},
    )
    figure.text(
        0.5,
        0.102,
        "Symmetry puts the center at $x=3$. The A and B cone boundaries coincide on this line.",
        ha="center",
        color=ink,
        fontsize=15,
    )
    mantissa, exponent = f"{gap:.1e}".split("e")
    gap_label = rf"${mantissa}\times 10^{{{int(exponent)}}}$" if gap else "0"
    figure.text(
        0.5,
        0.043,
        f"After {iterations} interior-point steps, $r$ is {gap_label} above the dual lower bound.",
        ha="center",
        color=gray,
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
