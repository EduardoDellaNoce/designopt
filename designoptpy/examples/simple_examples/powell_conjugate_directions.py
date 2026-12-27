# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how Powell learns a search direction from two coordinate searches.

Run ``python examples/simple_examples/powell_conjugate_directions.py`` from ``designoptpy``.
The objective is ``f(x, y) = (x - y)² + (x - 4)² + (y - 4)²``.
For any fixed x, the vertical minimum lies at ``y = (x + 4) / 2``.
The start and the end of the first coordinate sweep both satisfy this equation.
Their displacement gives a direction that keeps y optimal as x changes.
This is a conjugate direction for the vertical search.

Powell tests the proposed direction by extending the displacement once more.
The probe helps decide whether to replace the direction of largest decrease.
The solver then minimizes along the new line. Here the minimum comes before
the probe. See :mod:`designoptpy.point.methods.powell_conjugate_directions`
for the replacement rule and the limits of this quadratic argument.

The script saves the figure and console output in
``RESULTS/powell_conjugate_directions/<timestamp>``. Use ``--no-save`` to skip
recording. Use ``--no-show`` to suppress the window.

Compare the direction sets in a Python session started in ``designoptpy``::

    from examples.simple_examples.powell_conjugate_directions import run
    result = run(results_folder=None, keep_figures=True)
    first, second = result.history[:2]
    print(first.directions, second.directions)
    print(first.extrapolated_objective, first.line_searches[-1].accepted_trial)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import GOOD_COLOR, TOL_BRIGHT
from designoptpy.point import (
    ConstrainedOptimizationResult,
    ObjectiveEvaluation,
    OptimizationProblem,
    PowellConjugateDirectionsIteration,
    powell_conjugate_directions,
)


def _objective(points: FloatArray) -> FloatArray:
    """Return one value per design in the tilted quadratic valley."""
    x, y = points[:, 0], points[:, 1]
    return (x - y) ** 2 + (x - 4) ** 2 + (y - 4) ** 2


def _draw(
    figure: Figure,
    cycle: PowellConjugateDirectionsIteration,
    horizontal: ObjectiveEvaluation,
    vertical: ObjectiveEvaluation,
    probe: FloatArray,
) -> None:
    """Draw the accepted path over contours and mark the separate extrapolation probe."""
    axes = figure.subplots()
    axes.set_title("Powell replaces the horizontal search with a diagonal", pad=39, fontsize=18)
    axes.text(
        0.5,
        1.035,
        r"For each $x$, the diagonal gives the $y$ that minimizes $f(x, y)$.",
        transform=axes.transAxes,
        ha="center",
        color="#354861",
        fontsize=13,
    )
    axes.set_aspect("equal")
    axes.set(xlabel="$x$", ylabel="$y$", xlim=(-0.85, 7.1), ylim=(0.8, 6.1))
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)

    x, y = np.meshgrid(np.linspace(-0.85, 7.1, 320), np.linspace(0.8, 6.1, 220))
    values = _objective(np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
    contours = axes.contour(
        x, y, values, levels=[1.5, 6, 12, 24, 40, 60], colors="#a2afbf", linewidths=1
    )
    axes.clabel(
        contours,
        manual=[(1, 4.65), (2, 4.8), (5.5, 1.9), (6.6, 1.55)],
        fmt="%g",
        colors="#526174",
        fontsize=11,
    )
    blue = TOL_BRIGHT["blue"]
    purple = TOL_BRIGHT["purple"]
    halo = [withStroke(linewidth=4, foreground="white")]
    start, bend, sweep, end = cycle.starting_point, horizontal.point, vertical.point, cycle.point
    axes.plot(*np.column_stack((start, probe)), "--", color=purple, linewidth=2)
    dx, dy = sweep - start
    axes.text(
        1.4,
        2.92,
        "Sweep displacement",
        rotation=np.degrees(np.arctan2(dy, dx)),
        ha="center",
        va="center",
        color=purple,
        path_effects=halo,
    )
    axes.text(
        4.74,
        4.60,
        "Repeat from $y$ search",
        rotation=np.degrees(np.arctan2(dy, dx)),
        ha="center",
        va="center",
        color=purple,
        path_effects=halo,
    )
    for source, target, color in (
        (start, bend, blue),
        (bend, sweep, blue),
        (sweep, end, GOOD_COLOR),
    ):
        axes.annotate(
            "",
            xy=(target[0], target[1]),
            xytext=(source[0], source[1]),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 3, "shrinkB": 4},
        )
    for point, label, value, color, offset in (
        (start, "Start", cycle.starting_objective_value, "#12283d", (22, -13)),
        (bend, "$x$ search", horizontal.objective, blue, (0, -12)),
        (sweep, "$y$ search", vertical.objective, blue, (-21, 13)),
        (end, "Line minimum", cycle.objective_value, GOOD_COLOR, (37, -15)),
        (probe, "Extension probe", cycle.extrapolated_objective, purple, (0, 15)),
    ):
        is_probe = point is probe
        axes.plot(
            *point,
            marker="D" if is_probe else "o",
            markersize=9,
            markerfacecolor="white" if is_probe else color,
            markeredgecolor=color if is_probe else "white",
            markeredgewidth=2 if is_probe else 1,
            zorder=4,
        )
        axes.annotate(
            f"{label}\n$f = {value:.3g}$",
            xy=(point[0], point[1]),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="bottom" if offset[1] > 0 else "top",
            linespacing=1.35,
            bbox={"fc": "white", "ec": "none", "pad": 0.4},
            color=color,
            path_effects=halo,
        )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ConstrainedOptimizationResult:
    """Solve a tilted quadratic and show Powell's first direction replacement.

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
    ConstrainedOptimizationResult
        Full solver result with the direction sets and line searches of each cycle.

    Raises
    ------
    ArithmeticError
        The first cycle misses the illustrated replacement or the minimum.
    """
    problem = OptimizationProblem.from_bounds(_objective, [0, 2], [-2, -2], [8, 8])
    result = powell_conjugate_directions(problem)
    if not result.success or not result.history:
        raise ArithmeticError("Powell did not complete the solve.")
    first = result.history[0]
    assert isinstance(first, PowellConjugateDirectionsIteration)
    if first.replaced_direction != 0 or first.extrapolated_objective is None:
        raise ArithmeticError("The first cycle must replace the horizontal direction.")
    horizontal, vertical, diagonal = (search.accepted_evaluation for search in first.line_searches)
    if horizontal is None or vertical is None or diagonal is None:
        raise ArithmeticError("The illustration requires three accepted steps.")

    displacement = vertical.point - first.starting_point
    probe = vertical.point + displacement
    fraction = (diagonal.point[0] - vertical.point[0]) / displacement[0]
    if not (
        0 < fraction < 1
        and np.allclose(diagonal.point, vertical.point + fraction * displacement)
        and np.isclose(first.extrapolated_objective, _objective(probe[None, :])[0])
        and np.allclose(first.point, [4, 4])
    ):
        raise ArithmeticError("The new line must reach the minimum before the probe.")

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("powell_conjugate_directions", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        decrease = first.starting_objective_value - horizontal.objective
        print(f"The horizontal search reduces f by {decrease:g}.")
        print(f"The vertical search reduces f by {horizontal.objective - vertical.objective:g}.")
        print(
            f"Powell tests the displacement {displacement} at {probe}, "
            f"where f = {first.extrapolated_objective:g}."
        )
        print("Powell replaces the horizontal direction, which gave the larger decrease.")
        print(
            f"The accepted step uses {fraction:.1%} of the displacement "
            f"and reaches {diagonal.point}."
        )
        print(f"The new search reduces f from {vertical.objective:g} to {diagonal.objective:g}.")
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(10.5, 7.6))
                try:
                    _draw(figure, first, horizontal, vertical, probe)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "powell_conjugate_directions.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect Powell's first direction replacement.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
