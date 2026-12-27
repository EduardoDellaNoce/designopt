# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how dividing rectangles (DIRECT) balances refinement and exploration.

Minimize the distance to (0.54, 0.48) in a unit square. Each rectangle has one
sample at its center. The sample gives the objective value f. The distance d
from the center to a corner measures how much room remains to explore.

The figure shows the choice before the third update. For a possible slope K,
DIRECT compares the predictions f - K d. Draw a line of slope K below the
points in the right panel. Move it up until it touches a point. Its intercept
equals the smallest prediction. Varying K traces the lower-right convex hull.
DIRECT also requires enough predicted improvement over the best value so far.

A shallow line touches the center with the lowest value. A steeper line favors
a wider search. DIRECT considers all positive slopes and splits all three
numbered rectangles in this update. The three slopes in the figure illustrate
the choice. The solver needs no slope input. The iteration limit ends the run
without a global certificate. See :mod:`designoptpy.point.methods.dividing_rectangles`.

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip the run folder.

Inspect the next update. Does a wide rectangle still qualify for division?

Inspect the selected centers and the new probes in Python from ``designoptpy``::

    from examples.optimization_algorithms.tier_11_global_search import (
        dividing_rectangles as lesson,
    )
    result = lesson.run(results_folder=None, keep_figures=True)
    third = result.history[2]
    print(third.potentially_optimal_centers, third.potentially_optimal_sizes)
    print(third.trial_points, third.trial_objectives)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.point import (
    DividingRectanglesIteration,
    DividingRectanglesOptions,
    DividingRectanglesResult,
    OptimizationProblem,
    dividing_rectangles,
)

# The first two updates divide the unit square into strips and smaller squares.
# Give each lower-left corner, width and height in ninths of the unit length.
_BOXES = (
    np.array(
        [
            [0, 0, 3, 9],
            [3, 0, 3, 3],
            [3, 3, 1, 3],
            [4, 3, 1, 1],
            [4, 4, 1, 1],
            [4, 5, 1, 1],
            [5, 3, 1, 3],
            [3, 6, 3, 3],
            [6, 0, 3, 3],
            [6, 3, 3, 3],
            [6, 6, 3, 3],
        ]
    )
    / 9
)
_SLOPES = np.array([0.1, 0.6, 1.2])


def _distance(points: FloatArray) -> FloatArray:
    """Return one distance to the target per sample row."""
    return np.linalg.norm(points - [0.54, 0.48], axis=1)


def _selection(
    result: DividingRectanglesResult, epsilon: float
) -> tuple[FloatArray, FloatArray, FloatArray, list[int]]:
    """Match the diagram to the observed centers and check each illustrated slope."""
    coverage = np.zeros((9, 9), dtype=int)
    for x, y, width, height in np.rint(9 * _BOXES).astype(int):
        coverage[y : y + height, x : x + width] += 1
    if not np.all(coverage == 1):
        raise ArithmeticError("The drawn rectangles must tile the unit square.")
    centers = _BOXES[:, :2] + _BOXES[:, 2:] / 2
    sizes = np.linalg.norm(_BOXES[:, 2:], axis=1) / 2
    points = [result.initial_point[None, :]]
    observations = [np.array([result.initial_objective_value])]
    for step in result.history[:2]:
        assert isinstance(step, DividingRectanglesIteration)
        assert step.trial_points is not None and step.trial_objectives is not None
        points.append(step.trial_points)
        observations.append(step.trial_objectives)

    matches = np.all(np.isclose(centers[:, None, :], np.vstack(points)), axis=2)
    if not (np.all(matches.sum(axis=0) == 1) and np.all(matches.sum(axis=1) == 1)):
        raise ArithmeticError("The drawn centers must match the samples before iteration three.")
    values = np.concatenate(observations)[matches.argmax(axis=1)]
    scores = values - _SLOPES[:, None] * sizes
    selected = scores.argmin(axis=1).tolist()
    third = result.history[2]
    assert isinstance(third, DividingRectanglesIteration)
    assert third.trial_points is not None
    probes = np.abs(third.trial_points[None, :, :] - centers[selected, None, :])
    inside = np.all(probes < _BOXES[selected, None, 2:] / 2, axis=2)
    if not (np.all(inside.any(axis=1)) and np.all(inside.sum(axis=0) == 1)):
        raise ArithmeticError("The next probes must visit exactly the numbered rectangles.")
    order = np.argsort(third.potentially_optimal_sizes)
    if not (
        len(order) == len(set(selected)) == len(_SLOPES)
        and np.allclose(centers[selected], third.potentially_optimal_centers[order])
        and np.allclose(sizes[selected], third.potentially_optimal_sizes[order])
        and np.all(scores.min(axis=1) <= values.min() - epsilon * abs(values.min()))
        and np.all(np.sum(scores == scores.min(axis=1, keepdims=True), axis=1) == 1)
    ):
        raise ArithmeticError("Each illustrated slope must select its recorded rectangle.")
    return centers, sizes, values, selected


def _draw(
    figure: Figure, centers: FloatArray, sizes: FloatArray, values: FloatArray, selected: list[int]
) -> None:
    """Link the three selected rectangles to their points on the lower hull."""
    ink, gray = "#12283d", "#465971"
    colors = ("#006795", "#a63e14", "#742a7b")
    fills = ("#c1e6f4", "#ffe4ca", "#f0dff2")
    figure.text(
        0.5,
        0.95,
        "Why DIRECT splits three rectangles at once",
        ha="center",
        color=ink,
        fontsize=20,
    )
    figure.text(
        0.5,
        0.895,
        "Small slopes $K$ favor low values $f$. "
        "Larger slopes favor larger rectangles, where more remains unexplored.",
        ha="center",
        fontsize=13,
        color=gray,
    )
    box, hull = figure.subplots(1, 2)
    figure.subplots_adjust(left=0.065, right=0.97, bottom=0.225, top=0.79, wspace=0.35)
    box.set_title("11 rectangles before iteration 3", color=ink, pad=13, fontsize=15)
    hull.set_title("Three centers on the lower hull", color=ink, pad=13, fontsize=15)
    for axes in (box, hull):
        axes.spines[:].set_visible(False)
        axes.grid(False)
        axes.tick_params(length=0, colors=gray, pad=9)
        axes.xaxis.label.set_color(ink)
        axes.yaxis.label.set_color(ink)
    box.set_aspect("equal")
    box.set(xlim=(0, 1), ylim=(0, 1), xlabel="$x$", xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
    box.set_ylabel("$y$", rotation=0, labelpad=10)
    for i, (x, y, width, height) in enumerate(_BOXES):
        active = i in selected
        box.add_patch(
            Rectangle(
                (x, y),
                width,
                height,
                clip_on=False,
                zorder=2 if active else 1,
                facecolor=fills[selected.index(i)] if active else "#f9fbfd",
                edgecolor=colors[selected.index(i)] if active else "#8393a4",
                linewidth=1.8 if active else 1,
            )
        )
    box.scatter(*centers.T, s=35, color="#67798f", zorder=3)
    largest = selected[-1]
    corner = _BOXES[largest, :2] + _BOXES[largest, 2:]
    box.plot(*np.stack((centers[largest], corner)).T, ":", color=colors[-1], lw=1.8, zorder=3)
    box.text(0.18, 0.77, "$d$", color=colors[-1], fontsize=18)

    hull.set(
        xlim=(0, 0.58),
        ylim=(-0.04, 0.5),
        xlabel="Size $d$ (center to corner)",
        ylabel="Center value $f$",
    )
    hull.grid(axis="y", color="#dce3eb", alpha=1, linewidth=0.8)
    hull.scatter(sizes, values, s=35, color="#67798f", zorder=3)
    hull.text(0.415, 0.452, "Gray dots mark other centers", ha="center", color=gray, fontsize=12)
    hull.plot(sizes[selected], values[selected], color=ink, lw=2.2)
    segments = ((0.0, 0.29), (0.03, 0.34), (0.39, 0.572))
    for slope, color, limits in zip(_SLOPES, colors, segments, strict=True):
        offset = np.min(values - slope * sizes)
        span = np.asarray(limits)
        hull.plot(span, offset + slope * span, ls=(1.6, (4, 2)), color=color, lw=1.8)
    hull.annotate(
        "Lower hull",
        xy=(0.34, np.interp(0.34, sizes[selected], values[selected])),
        xytext=(0.352, 0.34),
        color=ink,
        ha="center",
        fontsize=13,
        arrowprops={"arrowstyle": "-", "color": ink, "lw": 1.2},
    )
    hull.text(0.253, 0.021, "$K=0.1$", ha="center", color=colors[0], fontsize=13)
    hull.text(0.317, 0.105, "$K=0.6$", ha="center", rotation=31, color=colors[1], fontsize=13)
    hull.text(0.479, 0.229, "$K=1.2$", ha="center", rotation=51, color=colors[2], fontsize=13)
    for k, i in enumerate(selected):
        for axes, (x, y) in ((box, centers[i]), (hull, (sizes[i], values[i]))):
            axes.plot(
                x,
                y,
                "o",
                markersize=20 if axes is box else 14,
                color=colors[k],
                markeredgecolor="white",
                zorder=4,
            )
            axes.annotate(
                str(k + 1),
                (x, y),
                xytext=(0, -1 if axes is box else -0.5),
                textcoords="offset points",
                color="white",
                fontsize=12 if axes is hull else 13,
                ha="center",
                va="center",
                zorder=5,
            )

    figure.text(
        0.5,
        0.085,
        "Slide a dashed line up from below. "
        "The first point it touches minimizes $f-Kd$. Three example slopes are shown.",
        ha="center",
        fontsize=13,
        color=ink,
    )
    for k, (slope, label) in enumerate(
        zip(_SLOPES, ("Refine at", "Balance at", "Explore at"), strict=True)
    ):
        figure.text(
            0.19 + k * 0.31,
            0.028,
            f"{k + 1}   {label} $K={slope:g}$",
            color=colors[k],
            ha="center",
            fontsize=13,
        )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> DividingRectanglesResult:
    """Check the third rectangle selection and follow the remaining updates.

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
    DividingRectanglesResult
        Complete run with the recorded search history.

    Raises
    ------
    ArithmeticError
        A recorded decision or the returned cost disagrees with the calculation.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("dividing_rectangles", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(_distance, [0.5, 0.5], [0, 0], [1, 1])
        options = DividingRectanglesOptions(max_iterations=18, retain_trials=True)
        result = dividing_rectangles(problem, options=options)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                folder,
                show_figures=show_figures,
                keep_figures=keep_figures,
                save_gifs=save_gifs,
                animate=animate,
            )
        else:
            explain_steps(result, False)
        return result


def explain_steps(result: DividingRectanglesResult, draw: bool) -> Figure | None:
    """Trace the decisions and check the recorded result."""
    centers, sizes, values, selected = _selection(result, DividingRectanglesOptions().epsilon)
    for k, i in enumerate(selected):
        print(
            f"Rectangle {k + 1} at {centers[i]} has f = {values[i]:.3f} "
            f"and d = {sizes[i]:.3f}. It minimizes f - K d for K = {_SLOPES[k]:g}."
        )
    print(f"Best distance after three updates {result.history[2].objective_value:.4f}.")
    target = np.array([0.54, 0.48])
    cost = _distance(result.point[None, :])[0]
    if not (result.feasible and np.isclose(cost, result.objective_value, rtol=1e-12, atol=1e-14)):
        raise ArithmeticError("The returned design must be feasible and reproduce its cost.")
    print(f"Best observed design {result.point}, cost {cost:.6g}.")
    print(f"Known minimizer {target}, distance {np.linalg.norm(target - result.point):.4g}.")
    print("Known minimum 0. The search gives no global certificate.")
    print(
        f"{result.status.value}, {result.n_iterations} iterations, "
        f"{result.counts.objective} objective evaluations."
    )
    if draw:
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(10.5, 7), layout="none")
            _draw(figure, centers, sizes, values, selected)
            return figure
    return None


def plot_run(
    result: DividingRectanglesResult,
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
        decision = explain_steps(result, True)
        assert decision is not None
        record("dividing_rectangles", decision)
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
                result, algorithm="Dividing rectangles", animate=animate
            ),
        )
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)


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
