# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Find the smallest circle that covers three points with second-order cones.

Run ``python examples/simple_examples/conic_interior_point.py`` from ``designoptpy``.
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

The script saves console output and a figure in ``RESULTS/conic_interior_point/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the solver's three cone blocks and bounds from ``designoptpy``::

    from examples.simple_examples.conic_interior_point import run
    result = run(results_folder=None, keep_figures=True)
    print(result.slack_values.reshape(3, 3))
    print(result.dual_lower_bound, result.objective_value, result.duality_gap)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import GOOD_COLOR, ITEM_COLORS, darker_color
from designoptpy.point import (
    ConicProgram,
    ConicProgrammingResult,
    OptimizationStatus,
    SecondOrderCone,
    solve_conic_program,
)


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


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ConicProgrammingResult:
    """Solve the enclosing-circle problem and check the radius by symmetry.

    Parameters
    ----------
    results_folder : str, Path or None, default="RESULTS"
        Parent of the run folder. None writes no files.
    show_figures : bool, default=True
        Show the figure after recording the run.
    keep_figures : bool, default=False
        Leave the figure open for inspection and return without waiting.

    Returns
    -------
    ConicProgrammingResult
        Certified radius, center, bounds and recorded interior-point steps.

    Raises
    ------
    ArithmeticError
        The bounds or the three tight distances disagree with the geometric solution.
    """
    points = np.array([[0.0, 0.0], [6.0, 0.0], [3.0, 4.0]])
    # For each point (a, b), h - G @ [r, x, y] must give [r, x - a, y - b].
    program = ConicProgram(
        c=np.array([1.0, 0.0, 0.0]),
        A=np.empty((0, 3)),
        b=np.empty(0),
        G=np.tile(-np.eye(3), (len(points), 1)),
        h=np.column_stack((np.zeros(len(points)), -points)).ravel(),
        cones=(SecondOrderCone(3),) * len(points),
    )
    result = solve_conic_program(program)
    radius, x, y = result.point
    distances = np.linalg.norm(points - result.point[1:], axis=1)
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

    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("conic_interior_point", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(f"The center is ({x:.6f}, {y:.6f}). The radius is {radius:.6f}.")
            for name, distance in zip("ABC", distances, strict=True):
                print(f"Distance to {name} = {distance:.6f}.")
            print(f"After {result.n_iterations} steps the solver verified both bounds.")
            print(f"{lower:.17g} <= minimum radius <= {upper:.17g}.")
            print(f"The duality gap is {gap:.3g}. The geometric check gives 25/8.")
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=14)):
                    figure = plt.figure(figsize=(13.2, 7.6), layout="none")
                    _draw(figure, points, result.point, distances, result.n_iterations, gap)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "conic_interior_point.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find the smallest circle covering three points.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)
