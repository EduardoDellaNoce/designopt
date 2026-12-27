# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why truncated Newton stops the inner solve at negative curvature.

Run ``python examples/simple_examples/truncated_newton.py`` from ``designoptpy``.
The objective ``f(x, y) = x**2 - y**2`` has a saddle at the origin.
An exact Newton solve goes there because it seeks a zero gradient.
On the box from -2 to 2 in both coordinates, the minima are (0, ±2).

The figure follows the first outer step from (1, 0.5). The inner conjugate
gradient (CG) solve first minimizes the quadratic along the negative gradient.
The next CG direction p has negative curvature, ``p.T @ H @ p < 0``, where H is
the Hessian. The dashed arrow shows this direction. The dotted line extends
it back to the saddle, a maximum along this line. CG keeps its first step.
The Armijo line search tests this step and accepts its full length.
See :mod:`designoptpy.point.methods.truncated_newton` for the stopping rules.

The script saves the console output and figure in ``RESULTS/truncated_newton/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect what happens when CG detects negative curvature on its first pass
in the next outer iteration. Start Python in ``designoptpy`` and run::

    from examples.simple_examples.truncated_newton import run
    result = run(results_folder=None, keep_figures=True)
    second = result.history[1]
    print(second.inner_exit, second.descent_fallback, second.point)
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
from designoptpy.core.plotting.style import GOOD_COLOR
from designoptpy.point import (
    GradientOptimizationResult,
    OptimizationProblem,
    TruncatedNewtonIteration,
    truncated_newton,
)


def _objective(points: FloatArray) -> FloatArray:
    """Return one saddle function value per design row."""
    return points[:, 0] ** 2 - points[:, 1] ** 2


def _draw(figure: Figure, first: TruncatedNewtonIteration, second_direction: FloatArray) -> None:
    """Show the accepted first step and the line where the model bends downward."""
    axes = figure.subplots()
    axes.set_title(
        "Negative curvature stops the Newton solve early", fontsize=18, pad=40, color="#12283d"
    )
    axes.text(
        0.5,
        1.035,
        r"For $f(x,y)=x^2-y^2$, the line search accepts the first conjugate gradient step.",
        transform=axes.transAxes,
        ha="center",
        color="#354861",
        fontsize=13,
    )
    axes.set_aspect("equal")
    axes.set_xlabel("$x$")
    axes.set_ylabel("$y$", rotation=0, labelpad=12)
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)
    x, y = np.meshgrid(np.linspace(-1.6, 1.6, 321), np.linspace(-0.4, 1.9, 231))
    values = _objective(np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
    contours = axes.contour(
        x, y, values, levels=[-3, -2, -1, -0.5, 0, 0.5, 1, 2], colors="#b5bfcc", linewidths=1
    )
    axes.clabel(
        contours,
        manual=[(1.48, 0.42), (1.45, 1.05), (1.43, 1.43), (1.4, 1.72), (0.85, 1.65)],
        fmt=lambda level: f"${level:g}$",
        colors="#526174",
        fontsize=11,
    )
    axes.set(xlim=(-1.6, 1.6), ylim=(-0.4, 1.9))
    halo = [withStroke(linewidth=4, foreground="white")]
    purple = "#992063"
    blue = "#265c90"
    ink = "#12283d"
    start, end = first.starting_point, first.point

    # The second CG line passes through the endpoint of the first CG step.
    axes.plot([0, end[0]], [0, end[1]], color=purple, linestyle=":", linewidth=1.5)
    axes.annotate(
        "The saddle is a maximum\nalong this line",
        xy=(-0.34, 0.68),
        xytext=(-0.51, 0.68),
        arrowprops={"arrowstyle": "-", "color": purple, "lw": 1.2},
        ha="right",
        va="center",
        color=purple,
        linespacing=1.4,
        path_effects=halo,
    )
    tip = end + 0.53 * second_direction / np.linalg.norm(second_direction)
    head = end + 0.9 * (tip - end)
    axes.plot(*np.column_stack((end, head)), color=purple, linestyle="--", linewidth=2)
    axes.annotate(
        "",
        xy=(tip[0], tip[1]),
        xytext=(head[0], head[1]),
        arrowprops={"arrowstyle": "-|>", "color": purple, "lw": 2, "shrinkA": 0, "shrinkB": 0},
    )
    axes.text(
        -0.66,
        1.57,
        "The second direction has\nnegative curvature",
        linespacing=1.4,
        color=purple,
        ha="left",
        va="center",
        path_effects=halo,
    )
    axes.annotate(
        "",
        xy=(end[0], end[1]),
        xytext=(start[0], start[1]),
        arrowprops={"arrowstyle": "-|>", "color": blue, "lw": 3, "shrinkA": 5, "shrinkB": 6},
    )
    axes.text(
        0.22,
        1.025,
        "First step",
        color=blue,
        rotation=np.degrees(np.arctan(first.search_direction[1] / first.search_direction[0])),
        ha="center",
        va="center",
        path_effects=halo,
    )
    for point, label, value, marker, color, offset, align in (
        (start, "Start", _objective(start[None, :])[0], "o", ink, (-2, -13), "right"),
        (end, "Accepted", first.objective_value, "D", GOOD_COLOR, (-14, 0), "right"),
        (np.zeros(2), "Full Newton step\nends at the saddle", 0.0, "X", ink, (32, -4), "left"),
    ):
        axes.plot(
            *point, marker=marker, markersize=11, color=color, markeredgecolor="white", zorder=4
        )
        axes.annotate(
            f"{label}\n$f={value:.2f}$",
            xy=(point[0], point[1]),
            xytext=offset,
            textcoords="offset points",
            ha=align,
            va="center" if offset[1] == 0 else "top",
            linespacing=1.4,
            color=color,
            path_effects=halo,
        )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> GradientOptimizationResult:
    """Solve a bounded saddle problem and illustrate the first truncated Newton step.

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
    GradientOptimizationResult
        Full solve with one record per outer step.

    Raises
    ------
    ArithmeticError
        The first step differs from the illustration or the solve misses the minimum.
    """
    problem = OptimizationProblem.from_bounds(_objective, [1, 0.5], [-2, -2], [2, 2])
    probes: list[tuple[FloatArray, float]] = []

    def product(point: FloatArray, vector: FloatArray) -> FloatArray:
        """Keep the first two CG directions. The Hessian is constant at every point."""
        image = vector * [2, -2]
        if len(probes) < 2:
            probes.append((vector.copy(), float(vector @ image)))
        return image

    result = truncated_newton(
        problem,
        gradient_function=lambda scalar, x: x * [2, -2],
        hessian_vector_function=product,
    )
    first = result.history[0]
    assert isinstance(first, TruncatedNewtonIteration)
    if not (
        first.inner_exit == "negative_curvature"
        and first.inner_iterations == 2
        and not first.descent_fallback
        and first.line_search is not None
        and first.line_search.converged
        and first.step_size == 1
        and first.objective_value < result.initial_objective_value
    ):
        raise ArithmeticError(
            "The first search must accept the full step after negative curvature."
        )
    # The exact Newton point is the origin. It lies on the second CG line.
    second, curvature = probes[1]
    if curvature >= 0 or not np.allclose(first.point, second * (first.point[0] / second[0])):
        raise ArithmeticError(
            "The second direction must have negative curvature and cross the saddle."
        )
    if not result.success or not np.allclose(result.point, [0, 2]):
        raise ArithmeticError("The solver missed the minimum at the upper bound.")

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("truncated_newton", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(f"The second conjugate gradient direction has curvature {curvature:.3f}.")
        print(f"The line search accepts the first step to {first.point}.")
        print(
            f"The objective falls from {result.initial_objective_value:.3f} "
            f"to {first.objective_value:.3f}."
        )
        print(f"The full solve reaches {result.point} in {result.n_iterations} outer steps.")
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(9.5, 8.0))
                try:
                    _draw(figure, first, second)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "truncated_newton.png")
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
    parser = argparse.ArgumentParser(description="Inspect a truncated Newton step near a saddle.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
