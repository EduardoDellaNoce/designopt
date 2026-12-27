# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why truncated Newton stops the inner solve at negative curvature.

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

Inspect the next outer step. What if the first CG direction already
has negative curvature?

    from examples.optimization_algorithms.tier_04_step_control.truncated_newton import run
    second = run().history[1]
    print(second.inner_exit, second.descent_fallback, second.point)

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
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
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


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> GradientOptimizationResult:
    """Run the lesson and check the returned design against the known minimum.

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
    GradientOptimizationResult
        Complete saddle run with inner stop reasons and line searches.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("truncated_newton", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(_objective, [1, 0.5], [-2, -2], [2, 2])
        result = truncated_newton(
            problem,
            gradient_function=lambda scalar, x: x * [2, -2],
            hessian_vector_function=lambda x, v: v * [2, -2],
        )
        first, second = check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                folder,
                show_figures,
                keep_figures,
                first,
                second,
                animate=animate,
                save_gifs=save_gifs,
            )
        return result


def check_solution(
    result: GradientOptimizationResult,
) -> tuple[TruncatedNewtonIteration, FloatArray]:
    """Check the full run and return the data for the decision figure."""
    first = result.history[0]
    assert isinstance(first, TruncatedNewtonIteration)
    # Reconstruct two CG directions for H p = -g, starting with p = 0.
    diagonal = np.array([2.0, -2.0])
    downhill = -first.gradient
    image = diagonal * downhill
    alpha = (downhill @ downhill) / (downhill @ image)
    residual = downhill - alpha * image
    beta = (residual @ residual) / (downhill @ downhill)
    second = residual + beta * downhill
    curvature = second @ (diagonal * second)
    print("First inner step", alpha * downhill, "Recorded direction", first.search_direction)
    print("Second inner direction", second, f"has curvature {curvature:.3f}.")
    print("Inner stop", first.inner_exit, "Line search step", first.step_size)
    print(f"Cost changes from {result.initial_objective_value:g} to {first.objective_value:g}.")
    target = np.array([0.0, 2.0])
    cost = _objective(result.point[None, :])[0]
    print(result.status.value, result.point, f"Cost {cost:.5g} (minimum -4)")
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print(f"{result.n_iterations} iterations, {result.counts.objective} objective evaluations")
    return first, second


def plot_run(
    result: GradientOptimizationResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    first: TruncatedNewtonIteration,
    second: FloatArray,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.point import plotting as plots

    method = "Truncated Newton"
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
            plots.plot_objective_value_progress_nd(
                result,
                algorithm=method,
                use_design_space_as_axis_limits=False,
                contour_use_design_space_limits=False,
                animate=animate,
            ),
        )
        record("gradient_norm", plots.plot_gradients(result, optimization_method=method))
        record(
            "directions",
            plots.plot_point_gradient_progress(result, optimization_method=method, animate=animate),
        )
        record("line_search", plots.plot_point_line_search_progress(result, 0, animate=animate))
        record("trial_order", plots.plot_line_search(result, 0, optimization_method=method))
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(9.5, 8.0))
            _draw(figure, first, second)
        record("truncated_newton", figure)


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
        fmt="$%g$",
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
