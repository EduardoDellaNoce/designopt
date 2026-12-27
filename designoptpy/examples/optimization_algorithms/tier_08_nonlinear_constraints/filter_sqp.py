# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how a stored filter entry can block a cheaper trial.

Filter sequential quadratic programming (SQP) minimizes the cost
``f = x^2 / 2`` on [0, 2] subject to ``(1 - x)^2 (1 + x) <= 0``.
Only x = 1 is feasible. The left side is always nonnegative on this
interval, so it equals the violation h.

At x = 0 the linearized constraint requires a step of at least one.
The first step reaches x = 1 and raises the cost from 0 to 0.5.
The filter stores the starting pair (h, f) = (1, 0). At x = 1 the
constraint derivative vanishes. The next linearization permits a step
back to x = 0.5, where the cost is 0.125 and the violation is 0.375.

The cost decrease passes the objective test at x = 1. But the trial
cannot beat the stored cost of zero. It must therefore reduce violation
enough relative to the stored value of one. A required decrease of 75%
rejects this trial. A requirement of 50% accepts it. These deliberately
large margins make the difference visible. Both runs stop after two
trials, before a convergence claim. See :mod:`designoptpy.point.methods.filter_sqp`.

The full search minimizes half the squared distance to (2, 0) on
the unit disk. The closest point (1, 0) has cost 0.5. At (0.5, 0.5)
the linearized constraint is x + y <= 1.5. Check the first trial
of run().history against this line and the circle. Can the filter
accept an infeasible trial? See decision.png for the two short runs.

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
from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, darker_color
from designoptpy.point import (
    FilterSqpIteration,
    FilterSqpOptions,
    FilterSqpResult,
    NonlinearConstraints,
    OptimizationProblem,
    filter_sqp,
)


def _cost(points: FloatArray) -> FloatArray:
    """Return half the squared distance to (2, 0) per row."""
    return ((points[:, 0] - 2.0) ** 2 + points[:, 1] ** 2) / 2


def _circle(points: FloatArray) -> FloatArray:
    """Return one signed residual per row. Positive values are outside the disk."""
    return points[:, 0] ** 2 + points[:, 1] ** 2 - 1


def _compare() -> tuple[FilterSqpResult, FilterSqpResult]:
    """Apply two filter margins to the same pair of trial designs."""
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2 / 2,
        [0],
        [0],
        [2],
        constraints=NonlinearConstraints(
            inequality=lambda points: (1 - points[:, 0]) ** 2 * (1 + points[:, 0])
        ),
    )
    results: list[FilterSqpResult] = []
    for reduction in (0.75, 0.5):
        result = filter_sqp(
            problem,
            options=FilterSqpOptions(max_iterations=2, violation_reduction=reduction),
            gradient_function=lambda _, x: x,
            jacobian_function=lambda _, x: (np.array([(x - 1) * (3 * x + 1)]), np.empty((0, 1))),
        )
        trial = result.history[1]
        assert isinstance(trial, FilterSqpIteration)
        x = trial.trial_point[0]
        violation = (1 - x) ** 2 * (1 + x)
        limit = (1 - reduction) * result.filter_entries[0][0]
        print(
            "Violation",
            violation,
            "Allowed",
            limit,
            "Accepted",
            trial.accepted,
            result.status.value,
        )
        results.append(result)
    return results[0], results[1]


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> FilterSqpResult:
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
    FilterSqpResult
        Full run on the disk, including all trial decisions.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("filter_sqp", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(
            _cost,
            [0.5, 0.5],
            [-2.0, -2.0],
            [3.0, 2.0],
            constraints=NonlinearConstraints(inequality=_circle),
        )
        result = filter_sqp(problem)
        explain_steps(result)
        comparison = check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                comparison,
                folder,
                show_figures,
                keep_figures,
                animate=animate,
                save_gifs=save_gifs,
            )
        return result


def explain_steps(result: FilterSqpResult) -> None:
    """Trace the decisions and check the recorded result."""
    first = result.history[0]
    assert isinstance(first, FilterSqpIteration)
    trial = first.trial_point
    print("Linear residual", trial.sum() - 1.5, "Actual", _circle(trial[None, :])[0])
    print("First trial", trial, "Accepted", first.accepted)
    point = result.point[None, :]
    print("Circle residual", _circle(point)[0], "Cost minus 0.5", _cost(point)[0] - 0.5)
    print("Distance to (1, 0)", np.linalg.norm(result.point - [1.0, 0.0]))


def check_solution(result: FilterSqpResult) -> tuple[FilterSqpResult, FilterSqpResult]:
    """Check the full run and return the data for the decision figure."""
    comparison = _compare()
    print(result.status.value, result.point, "Cost", result.objective_value)
    print("Iterations", result.n_iterations, "Objective evaluations", result.counts.objective)
    return comparison


def plot_run(
    result: FilterSqpResult,
    comparison: tuple[FilterSqpResult, FilterSqpResult],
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

    method = "Filter sequential quadratic programming"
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
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        with plt.rc_context(figure_style(font_size=14)):
            figure = plt.figure(figsize=(12, 7.5), layout="none")
            _draw(figure, comparison, (0.75, 0.5))
        record("decision", figure)


def _draw(
    figure: Figure,
    results: tuple[FilterSqpResult, FilterSqpResult],
    reductions: tuple[float, float],
) -> None:
    """Compare the second trial with the stored pair in two filter diagrams."""
    ink, gray, blue = "#12283d", "#42566e", "#205d94"
    figure.suptitle("Why the filter can reject a cheaper trial", fontsize=23, color=ink, y=0.965)
    figure.text(
        0.5,
        0.821,
        r"Minimize $f=x^2/2$ with $h=(1-x)^2(1+x) \leq 0$ on $[0,2]$."
        "\nNo trial can beat the stored cost of zero. Only trials in the shaded strip can pass.",
        linespacing=1.35,
        ha="center",
        color=gray,
        fontsize=15,
    )
    for left, result, reduction in zip((0.095, 0.59), results, reductions, strict=True):
        first, trial = result.history
        assert isinstance(first, FilterSqpIteration) and isinstance(trial, FilterSqpIteration)
        start = result.filter_entries[0]
        feasible = (first.trial_violation, first.trial_objective)
        candidate = (trial.trial_violation, trial.trial_objective)
        limit = (1 - reduction) * start[0]
        color = darker_color(GOOD_COLOR if trial.accepted else BAD_COLOR)
        axes = figure.add_axes((left, 0.275, 0.37, 0.43))
        axes.set_title(f"Require {reduction:.0%} less violation", fontsize=17, pad=15, color=ink)
        axes.set(
            xlim=(0, 1.04),
            ylim=(0, 0.575),
            xticks=[0, 0.25, 0.5, 0.75, 1],
            yticks=[0, 0.125, 0.25, 0.375, 0.5],
            xlabel="Constraint violation $h$",
            ylabel="Cost $f$",
        )
        axes.spines[:].set_visible(False)
        axes.xaxis.label.set_color(ink)
        axes.yaxis.label.set_color(ink)
        axes.tick_params(length=0, colors=gray, pad=12)
        axes.grid(False)
        axes.axvspan(0, limit, color="#e1f1eb", lw=0)
        axes.axvline(limit, color="#27654b", lw=1.6, ls="--")
        axes.axhline(0, color=gray, lw=1.5)
        axes.axvline(0, color=gray, lw=1.5)
        axes.text(limit + 0.025, 0.43, f"Limit {limit:.2f}", color="#205a42", va="center")
        for a, b, stroke, style in (
            (start, feasible, blue, "-"),
            (feasible, candidate, color, "-" if trial.accepted else "--"),
        ):
            tail = a
            if style == "--":
                # Keep the tip solid so that the rejection arrow has a complete outline.
                shaft = (0.92 * a[0] + 0.08 * b[0], 0.92 * a[1] + 0.08 * b[1])
                tail = (0.17 * a[0] + 0.83 * b[0], 0.17 * a[1] + 0.83 * b[1])
                axes.plot([shaft[0], tail[0]], [shaft[1], tail[1]], "--", color=stroke, lw=2.5)
            axes.annotate(
                "",
                xy=b,
                xytext=tail,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": stroke,
                    "lw": 2.5,
                    "shrinkA": 8 if style == "-" else 0,
                    "shrinkB": 10,
                    "mutation_scale": 18,
                    "path_effects": [withStroke(linewidth=5, foreground="white")],
                },
            )
        for (h, f), label, marker, stroke, offset, align in (
            (start, "Stored start  $x=0$", "o", ink, (-30, 8), "right"),
            (feasible, "$x=1$", "D", blue, (10, 4), "left"),
            (
                candidate,
                "Trial  $x=0.5$",
                "D" if trial.accepted else "X",
                color,
                (-15 if trial.accepted else 15, -23),
                "center",
            ),
        ):
            axes.plot(
                h, f, marker, color=stroke, mec="white", mew=1.5, ms=14, clip_on=False, zorder=5
            )
            axes.annotate(
                label,
                xy=(h, f),
                xytext=offset,
                textcoords="offset points",
                color=stroke,
                ha=align,
                path_effects=[withStroke(linewidth=3, foreground="white")],
            )
        decision = "Accepted" if trial.accepted else "Rejected"
        comparison = r"\leq" if trial.accepted else ">"
        figure.text(
            left + 0.185,
            0.11,
            f"{decision}   ${candidate[0]:g} {comparison} {limit:.2f}$",
            ha="center",
            fontsize=17,
            color=color,
        )
    figure.text(
        0.5,
        0.038,
        "The trial cuts cost from 0.5 to 0.125. Its violation falls 62.5% from the start.",
        fontsize=14,
        ha="center",
        color=ink,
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
