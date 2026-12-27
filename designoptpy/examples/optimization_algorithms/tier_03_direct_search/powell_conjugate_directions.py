# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how Powell learns a search direction from two coordinate searches.

The objective is ``f(x, y) = (x - y)² + (x - 4)² + (y - 4)²``.
For any fixed x, the vertical minimum lies at ``y = (x + 4) / 2``.
The start and the end of the first coordinate sweep both satisfy this equation.
Their displacement gives a direction that keeps y optimal as x changes.
This is a conjugate direction for the vertical search.

Powell tests the proposed direction by extending the displacement once more.
The probe helps decide whether to replace the direction of largest decrease.
The solver then minimizes along the new line. The start, sweep endpoint
and probe are equally spaced. Their costs determine a parabola whose minimum
predicts where the line search will stop. This prediction is exact here.
See :mod:`designoptpy.point.methods.powell_conjugate_directions`
for the replacement rule and the limits of this quadratic argument.

Which direction survives to the second sweep?

    from examples.optimization_algorithms.tier_03_direct_search import powell_conjugate_directions
    result = powell_conjugate_directions.run(results_folder=None, show_figures=False)
    first, second = result.history[:2]
    print(first.directions, second.directions)
    print(first.extrapolated_objective, first.line_searches[-1].accepted_trial)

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


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> ConstrainedOptimizationResult:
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
    ConstrainedOptimizationResult
        The direction sets and line searches of every cycle.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("powell_conjugate_directions", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(_objective, [0, 2], [-2, -2], [8, 8])
        result = powell_conjugate_directions(problem)
        first, horizontal, vertical, probe = check_solution(result)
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
                horizontal,
                vertical,
                probe,
                animate=animate,
                save_gifs=save_gifs,
            )
        return result


def check_solution(
    result: ConstrainedOptimizationResult,
) -> tuple[
    PowellConjugateDirectionsIteration, ObjectiveEvaluation, ObjectiveEvaluation, FloatArray
]:
    """Check the full run and return the data for the decision figure."""
    first = result.history[0]
    assert isinstance(first, PowellConjugateDirectionsIteration)
    horizontal, vertical, diagonal = (search.accepted_evaluation for search in first.line_searches)
    assert horizontal is not None and vertical is not None and diagonal is not None
    displacement = vertical.point - first.starting_point
    probe = vertical.point + displacement
    decreases = [
        first.starting_objective_value - horizontal.objective,
        horizontal.objective - vertical.objective,
    ]
    print(f"Cost decreases along x and y are {decreases[0]:g} and {decreases[1]:g}.")
    print("Index of largest decrease", np.argmax(decreases), "Replaced", first.replaced_direction)
    print("Displacement", displacement, "Extension probe", probe)
    # Measure t from the sweep endpoint. The start and probe have t = -1 and +1.
    start, end, beyond = _objective(np.vstack((first.starting_point, vertical.point, probe)))
    slope = (beyond - start) / 2
    curvature = start - 2 * end + beyond
    fraction = -slope / curvature
    print(f"Probe cost {beyond:g}. Slope at sweep end {slope:g}. Curvature {curvature:g}.")
    print(f"The minimum lies {fraction:.1%} of the displacement beyond the sweep.")
    print("Predicted design", vertical.point + fraction * displacement, "Recorded", diagonal.point)
    target = np.array([4.0, 4.0])
    cost = _objective(result.point[None, :])[0]
    print(result.status.value, result.point, f"Cost {cost:.5g} (minimum 0)")
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print(f"{result.n_iterations} iterations, {result.counts.objective} objective evaluations")
    return first, horizontal, vertical, probe


def plot_run(
    result: ConstrainedOptimizationResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    first: PowellConjugateDirectionsIteration,
    horizontal: ObjectiveEvaluation,
    vertical: ObjectiveEvaluation,
    probe: FloatArray,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.point import plotting as plots

    method = "Powell conjugate directions"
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
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(10.5, 7.6))
            _draw(figure, first, horizontal, vertical, probe)
        record("powell_conjugate_directions", figure)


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
