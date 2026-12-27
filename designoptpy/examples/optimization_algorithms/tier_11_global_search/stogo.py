# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See a random local start change which box StoGO splits next.

Stochastic global optimization (StoGO) first samples the supplied point at zero.
It divides the interval [-1, 1] there. Each half gets a midpoint sample and
a local search from one uniform random start.

The midpoint m lies half a unit from either end of its box. If the slope
magnitude never exceeds M, the merit cannot fall below f(m) - 0.5 M.
StoGO uses the largest slope magnitude sampled at m and at the starts of
local steps. StoGO splits the box with the lower heuristic estimate first.
Here the right start changes the order. The first two child searches miss a steep drop
near the left endpoint. The example checks the estimates against the recorded
steps and evaluates the missed endpoint separately.
The left endpoint is the true minimum. For x <= -0.75 the slope is positive, since
the drop term adds at least 3 and the other terms sum to at least -2.2.
For larger x the drop costs at most 0.25 and x²(1 - 0.2x) + 0.4x >= -0.3.
See :mod:`designoptpy.point.methods.stogo` for the method.

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip the run folder.

Which visit first finds the better endpoint? Compare the recorded costs.

Inspect the two boxes and the next split from ``designoptpy``::

    from examples.optimization_algorithms.tier_11_global_search import (
        stogo as lesson,
    )
    result = lesson.run(results_folder=None, keep_figures=True)
    for box in result.history[1:3]:
        print(box.iteration, box.starts, box.gradient_limits, box.estimated_lower_bound)
    print(result.history[3].parent_iteration)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.style import ITEM_COLORS
from designoptpy.point import (
    OptimizationProblem,
    StogoIteration,
    StogoOptions,
    StogoResult,
    stogo,
)
from designoptpy.point.results import GradientIteration


def _merit(x: FloatArray) -> FloatArray:
    """Add a smooth drop to the left of the first child midpoint."""
    merit: FloatArray = x**2 + 0.4 * x - 0.2 * x**3 - 2 * np.maximum(-2 * x - 1, 0) ** 3
    return merit


def _slope(x: FloatArray) -> FloatArray:
    """Evaluate the analytic slope without calling the objective."""
    slope: FloatArray = 2 * x + 0.4 - 0.6 * x**2 + 12 * np.maximum(-2 * x - 1, 0) ** 2
    return slope


def _check_box(result: StogoResult, box: StogoIteration) -> float:
    """Rebuild the estimate from local steps and return the midpoint-only estimate."""
    midpoint = (box.bounds.lower + box.bounds.upper) / 2
    value = float(_merit(midpoint)[0])
    slope = float(abs(_slope(midpoint)[0]))
    local = result.local_runs[box.local_run_indices[0]]
    slopes: list[float] = []
    for step in local.result.history:
        assert isinstance(step, GradientIteration)
        slopes.append(abs(float(_slope(step.starting_point)[0])))
    if not (
        np.array_equal(box.sample, midpoint)
        and np.isclose(box.sample_value, value)
        and np.isclose(abs(box.sample_gradient[0]), slope)
        and np.array_equal(box.starts[0], local.start)
        and slopes
        and np.isclose(slopes[0], abs(_slope(local.start)[0]))
        and max(slopes) == slopes[0]
    ):
        raise ArithmeticError("Each local search must see its steepest slope at its start.")
    limit = max(slope, *slopes)
    if not (
        np.isclose(box.gradient_limits[0], limit)
        and box.estimated_lower_bound is not None
        and np.isclose(box.estimated_lower_bound, value - 0.5 * limit)
    ):
        raise ArithmeticError("The sampled slopes must reproduce the recorded estimate.")
    return value - 0.5 * slope


def _draw(
    figure: Figure,
    left: StogoIteration,
    right: StogoIteration,
    midpoint_estimates: tuple[float, float],
    endpoint: float,
) -> None:
    """Compare the two rankings and mark the missed endpoint on the merit curve."""
    ink, gray = "#12283d", "#42566e"
    blue, gold, purple = ITEM_COLORS[0], "#956300", "#733d80"
    figure.suptitle("Why does StoGO split the right box next?", y=0.967, fontsize=23, color=ink)
    figure.text(
        0.5,
        0.88,
        "Each midpoint $m$ is 0.5 from both ends of its box. "
        "Let $M$ be the largest sampled slope magnitude in that box.",
        ha="center",
        fontsize=16,
        color=gray,
    )
    figure.text(
        0.5,
        0.833,
        "Estimated lower bound (heuristic) $= f(m) - 0.5 M$.",
        ha="center",
        fontsize=16,
        color=ink,
    )
    curve = figure.add_axes((0.08, 0.29, 0.40, 0.45))
    curve.set(xlim=(-1.05, 1.05), ylim=(-1.43, 1.50), xlabel="Design $x$", ylabel="Merit $f(x)$")
    curve.xaxis.label.set_color(ink)
    curve.yaxis.label.set_color(ink)
    curve.set_xticks([-1, -0.5, 0, 0.5, 1])
    curve.set_yticks([-1, -0.5, 0, 0.5, 1])
    curve.spines[:].set_visible(False)
    curve.tick_params(length=0, colors=gray)
    curve.grid(False)
    curve.grid(axis="y", color="#e1e9f0", linewidth=1)
    for split, estimate, label, color in (
        (left.bounds.upper[0], left.estimated_lower_bound, "First split", gray),
        (right.sample[0], right.estimated_lower_bound, "Next split", purple),
    ):
        assert estimate is not None
        curve.vlines(split, estimate, 1.18, color=color, linestyles=":", lw=1.8)
        curve.text(split, 1.34, label, color=color, ha="center", va="center")
    grid = np.linspace(-1, 1, 501)
    curve.plot(grid, _merit(grid), color=ink, lw=2.5)
    curve.plot(-1, endpoint, "o", ms=9, mfc="white", mec=ink, mew=2)
    curve.text(
        -0.93, endpoint, f"Missed endpoint   $f(-1) = {endpoint:.2f}$", va="center", color=ink
    )
    table = figure.add_axes((0.52, 0.28, 0.46, 0.53))
    table.set_axis_off()
    table.set(xlim=(0, 1), ylim=(-0.5, 7.5))
    for row in (0, 4):
        table.axhspan(row - 0.45, row + 0.45, color="#f4ecf7")
    table.axhline(3.5, color="#c6d3de", lw=1.2)
    for row, label in enumerate(
        (
            "Bound estimate with start",
            r"$M$ = largest sampled $|f'|$",
            r"Start slope $|f'(s)|$",
            "Random start $s$",
            "Midpoint-only bound estimate",
            r"Midpoint slope $|f'(m)|$",
            "Midpoint merit $f(m)$",
        )
    ):
        table.text(0.02, row, label, va="center", color=purple if row in (0, 4) else ink)
    for column, name, box, baseline in zip(
        (0.61, 0.86), ("Left", "Right"), (left, right), midpoint_estimates, strict=True
    ):
        start = box.starts[0]
        score = box.estimated_lower_bound
        assert score is not None
        curve.plot(
            box.sample,
            box.sample_value,
            "o",
            color=blue,
            ms=13,
            mec="white",
            mew=1.5,
            label="Midpoint" if box is left else None,
        )
        curve.plot(
            start,
            _merit(start),
            "D",
            color=gold,
            ms=11,
            mec="white",
            mew=1.4,
            label="Random start" if box is left else None,
        )
        if box is right:
            curve.hlines(baseline, 0, 1, color=gray, lw=1.2)
            curve.text(
                0.765,
                baseline + 0.075,
                f"Midpoint only\n${baseline:.3f}$",
                color=gray,
                ha="center",
                va="bottom",
                fontsize=14,
                linespacing=1.35,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
            )
        curve.hlines(
            score,
            box.bounds.lower,
            box.bounds.upper,
            color=purple,
            lw=2,
            linestyles="--",
            label="Bound estimate" if box is left else "",
        )
        curve.text(
            box.sample[0],
            score - 0.11,
            f"{name}   ${score:.3f}$",
            color=purple,
            ha="center",
            va="top",
        )
        interval = f"$[{box.bounds.lower[0]:g}, {box.bounds.upper[0]:g}]$"
        table.text(column, 7, f"{name} {interval}", ha="center", va="center", color=ink)
        for row, value in enumerate(
            (
                score,
                box.gradient_limits[0],
                abs(_slope(start)[0]),
                start[0],
                baseline,
                abs(box.sample_gradient[0]),
                box.sample_value,
            )
        ):
            color = (purple, ink, gold, gold, purple, blue, blue)[row]
            lower = (row == 4 and box is left) or (row == 0 and box is right)
            label = f"${value:.3f}$"
            if lower:
                table.text(
                    column,
                    row,
                    label,
                    ha="center",
                    va="center",
                    color="white",
                    bbox={"facecolor": purple, "edgecolor": "none", "pad": 3},
                )
            else:
                table.text(column, row, label, ha="center", va="center", color=color)
    table.hlines(1.7, 0.80, 0.92, color=gold, lw=1.5)
    curve.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        frameon=False,
        ncol=3,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=0.75,
        labelcolor=ink,
    )
    for y, line in (
        (
            0.14,
            "The midpoint-only estimates favor the left box. The right start raises $M$ "
            f"from {abs(right.sample_gradient[0]):.3f} to {right.gradient_limits[0]:.3f}.",
        ),
        (
            0.088,
            "Each dark cell marks the lower estimate. StoGO splits the right box at $x = 0.5$.",
        ),
        (
            0.035,
            "The endpoint lies below the left estimate. Sampled slopes cannot certify a minimum.",
        ),
    ):
        figure.text(0.5, y, line, ha="center", color=purple if y == 0.035 else ink, fontsize=15)


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> StogoResult:
    """Compare two box estimates and verify the split against the next visits.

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
    StogoResult
        Complete run with the recorded search history.

    Raises
    ------
    ArithmeticError
        A recorded decision or the returned cost disagrees with the calculation.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("stogo", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(lambda p: _merit(p[:, 0]), [0], [-1], [1])
        options = StogoOptions(max_iterations=25, starts_per_box=1, rng=799)
        result = stogo(problem, options=options, gradient_function=lambda _, x: _slope(x))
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


def explain_steps(result: StogoResult, draw: bool) -> Figure | None:
    """Trace the decisions and check the recorded result."""
    _, left, right, child_a, child_b = result.history[:5]
    midpoint_estimates = _check_box(result, left), _check_box(result, right)
    endpoint = float(_merit(np.array([-1.0]))[0])
    if not (
        left.sample[0] == -0.5
        and right.sample[0] == 0.5
        and midpoint_estimates[0] < midpoint_estimates[1]
        and left.estimated_lower_bound is not None
        and right.estimated_lower_bound is not None
        and right.estimated_lower_bound < left.estimated_lower_bound
        and child_a.parent_iteration == child_b.parent_iteration == right.iteration
        and child_a.bounds.upper[0] == child_b.bounds.lower[0] == 0.5
        and endpoint < min(left.estimated_lower_bound, child_b.objective_value)
    ):
        raise ArithmeticError(
            "The right box must split while the better left endpoint goes unseen."
        )
    for name, box, baseline in zip(
        ("Left", "Right"), (left, right), midpoint_estimates, strict=True
    ):
        print(
            f"{name} midpoint alone gives {baseline:.3f}. With a start at "
            f"{box.starts[0, 0]:.3f}, the estimate is {box.sample_value:.3f} "
            f"- 0.5 x {box.gradient_limits[0]:.3f} = {box.estimated_lower_bound:.3f}."
        )
    print("The right estimate is lower. Visits four and five split that box at x = 0.5.")
    print(
        f"Best merit after five visits is {child_b.objective_value:.4f} "
        f"at x = {child_b.point[0]:.4f}. The endpoint check gives f(-1) = {endpoint:.2f}."
    )
    target = np.array([-1.0])
    cost = _merit(result.point)[0]
    if not (result.feasible and np.isclose(cost, result.objective_value, rtol=1e-12, atol=1e-14)):
        raise ArithmeticError("The returned design must be feasible and reproduce its cost.")
    print(f"Best observed design {result.point}, cost {cost:.6g}.")
    print(f"Known minimizer {target}, distance {np.linalg.norm(target - result.point):.4g}.")
    print(f"Known minimum {endpoint:.6g}. The search gives no global certificate.")
    print(
        f"{result.status.value}, {result.n_iterations} iterations, "
        f"{result.counts.objective} objective evaluations."
    )
    if draw:
        with plt.rc_context(figure_style(font_size=15)):
            figure = plt.figure(figsize=(13.2, 7.6), layout="none")
            _draw(figure, left, right, midpoint_estimates, endpoint)
            return figure
    return None


def plot_run(
    result: StogoResult,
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
        record("stogo", decision)
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm="StoGO", animate=animate),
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
