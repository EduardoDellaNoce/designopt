# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how a stored filter entry can block a cheaper trial.

Run ``python examples/simple_examples/filter_sqp.py`` from ``designoptpy``.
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

The script saves console output and a figure in ``RESULTS/filter_sqp/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the same trial under both settings from ``designoptpy``::

    from examples.simple_examples.filter_sqp import run
    strict, relaxed = run(results_folder=None, keep_figures=True)
    for result in (strict, relaxed):
        trial = result.history[1]
        print(result.filter_entries, trial.trial_violation, trial.accepted)
        print(trial.trial_point, result.point)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke

from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, darker_color
from designoptpy.point import (
    FilterSqpIteration,
    FilterSqpOptions,
    FilterSqpResult,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
    filter_sqp,
)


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


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> tuple[FilterSqpResult, FilterSqpResult]:
    """Compare two filter decisions for the same cost and constraint.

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
    tuple[FilterSqpResult, FilterSqpResult]
        Two-trial runs with required violation decreases of 75% and 50%, respectively.

    Raises
    ------
    ArithmeticError
        The trials, stored pair or decisions differ from the illustration.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2 / 2,
        [0],
        [0],
        [2],
        constraints=NonlinearConstraints(
            inequality=lambda points: (1 - points[:, 0]) ** 2 * (1 + points[:, 0])
        ),
    )
    reductions = (0.75, 0.5)

    def solve(reduction: float) -> FilterSqpResult:
        """Use exact derivatives so the gradient of the constraint vanishes at one."""
        result = filter_sqp(
            problem,
            options=FilterSqpOptions(max_iterations=2, violation_reduction=reduction),
            gradient_function=lambda _, x: x,
            jacobian_function=lambda _, x: (np.array([(x - 1) * (3 * x + 1)]), np.empty((0, 1))),
        )
        if result.status is not OptimizationStatus.MAX_ITERATIONS or len(result.history) != 2:
            raise ArithmeticError("Each run must reach its two-trial limit.")
        first, trial = result.history
        if not (
            isinstance(first, FilterSqpIteration)
            and isinstance(trial, FilterSqpIteration)
            and first.accepted
            and first.step_type == "h"
            and np.allclose(first.point, [1])
            and np.isclose(first.trial_violation, 0)
            and np.isclose(first.trial_objective, 0.5)
            and result.filter_entries == ((1.0, 0.0),)
            and trial.step_type == "f"
            and trial.reduction_ratio is not None
            and trial.reduction_ratio > 1
            and np.allclose(trial.trial_point, [0.5])
            and np.isclose(trial.trial_violation, 0.375)
            and np.isclose(trial.trial_objective, 0.125)
            and trial.accepted == (reduction <= 0.625)
        ):
            raise ArithmeticError("Only the 50% requirement must admit the cheaper trial.")
        return result

    results = (solve(reductions[0]), solve(reductions[1]))
    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("filter_sqp", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print("The first step reaches x = 1 and stores the start (violation 1, cost 0).")
            for result, reduction in zip(results, reductions, strict=True):
                trial = result.history[1]
                assert isinstance(trial, FilterSqpIteration)
                limit = (1 - reduction) * result.filter_entries[0][0]
                decision = "accepted" if trial.accepted else "rejected"
                print(
                    f"Required decrease {reduction:.0%} gives a violation limit of {limit:g}. "
                    f"Trial x = {trial.trial_point[0]:g} has cost {trial.trial_objective:g} "
                    f"and violation {trial.trial_violation:g}. The filter {decision} it."
                )
            print("Both runs stop at the two-trial limit without a convergence claim.")
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=14)):
                    figure = plt.figure(figsize=(12, 7.5), layout="none")
                    _draw(figure, results, reductions)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "filter_sqp.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two filter decisions.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)
