# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how trust-region sequential quadratic programming (SQP) splits a step.

Minimize ``f(x, y) = (x - 6)^2 + y^2`` subject to ``y = 3``. The start
(0, 0) violates the equality. The first trust radius is 5.

The normal step (0, 3) removes the violation. This step alone would raise
the cost from 36 to 45. The tangential step keeps y fixed and reduces the
cost. These steps are perpendicular. The remaining length along the line
is ``sqrt(5^2 - 3^2) = 4``. The solver tests their sum as one trial.
It accepts (4, 3) with cost 13. The next trial reaches (6, 3) with cost 9.
For nonlinear constraints the tangent preserves only linearized feasibility.
See :mod:`designoptpy.point.methods.trust_region_sqp` for the method.

In run().history[0], compare the length of normal_step with radius.
Why can tangential_step use more than the difference? See decision.png.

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

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.point import (
    LinearConstraints,
    OptimizationProblem,
    TrustRegionSqpIteration,
    TrustRegionSqpOptions,
    TrustRegionSqpResult,
    trust_region_sqp,
)


def _cost(points: FloatArray) -> FloatArray:
    """Return the squared distance to (6, 0) for each row."""
    values: FloatArray = (points[:, 0] - 6) ** 2 + points[:, 1] ** 2
    return values


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> TrustRegionSqpResult:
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
    TrustRegionSqpResult
        Complete run with normal and tangential step components.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("trust_region_sqp", results_folder=Path(results_folder))
    ) as archive:
        equality = np.array([[0.0, 1.0]])
        problem = OptimizationProblem.from_bounds(
            _cost,
            [0, 0],
            [-np.inf, -np.inf],
            [np.inf, np.inf],
            linear_constraints=LinearConstraints(
                2, equality_matrix=equality, equality_rhs=np.array([3.0])
            ),
        )
        result = trust_region_sqp(
            problem,
            options=TrustRegionSqpOptions(initial_radius=5),
            gradient_function=lambda scalar, x: 2 * (x - [6, 0]),
            jacobian_function=lambda problem, x: (np.empty((0, 2)), equality),
            hessian_function=lambda x, inequality, equality: 2 * np.eye(2),
        )
        explain_steps(result)
        check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(result: TrustRegionSqpResult) -> None:
    """Trace the decisions and check the recorded result."""
    first = result.history[0]
    assert isinstance(first, TrustRegionSqpIteration)
    remaining = np.sqrt(first.radius**2 - 3**2)
    print("Predicted horizontal step", remaining, "Recorded", first.tangential_step)
    print("Normal step", first.normal_step, "Trial", first.point)
    point = result.point[None, :]
    print("Equality residual", result.point[1] - 3, "Cost minus 9", _cost(point)[0] - 9)
    print("Distance to (6, 3)", np.linalg.norm(result.point - [6.0, 3.0]))


def check_solution(result: TrustRegionSqpResult) -> None:
    """Compare the full run with the reference solution."""
    print(result.status.value, result.point, "Cost", result.objective_value)
    print("Iterations", result.n_iterations, "Objective evaluations", result.counts.objective)


def plot_run(
    result: TrustRegionSqpResult,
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

    method = "Trust-region sequential quadratic programming"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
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
            figure = plt.figure(figsize=(12, 7), layout="none")
            first = result.history[0]
            assert isinstance(first, TrustRegionSqpIteration)
            _draw(figure, first, result)
        record("decision", figure)


def _draw(figure: Figure, first: TrustRegionSqpIteration, result: TrustRegionSqpResult) -> None:
    """Show the two perpendicular components and the single accepted trial."""
    assert first.linearization is not None
    start = first.linearization.point
    turn = start + first.normal_step
    trial = first.point
    ink, gray = "#12283d", "#42566e"
    blue, purple, green = "#185896", "#813780", "#00634c"
    figure.suptitle(
        "Two perpendicular steps share one trust radius", y=0.965, fontsize=23, color=ink
    )
    figure.text(
        0.5,
        0.852,
        r"Minimize $f(x,y)=(x-6)^2+y^2$ subject to $y=3$.  The shaded disk has trust radius 5.",
        ha="center",
        color=gray,
        fontsize=16,
    )

    axes = figure.add_axes((0.07, 0.14, 0.53, 0.645))
    axes.set(
        xlim=(-2, 7.15),
        ylim=(-1.05, 5.7),
        aspect="equal",
        xlabel="$x$",
        ylabel="$y$",
        xticks=[0, 2, 4, 6],
        yticks=[0, 1, 2, 3, 4, 5],
    )
    axes.grid(False)
    axes.spines[:].set_visible(False)
    axes.xaxis.label.set_color(ink)
    axes.yaxis.label.set_color(ink)
    axes.tick_params(length=0, colors=gray)
    axes.add_patch(Circle((start[0], start[1]), first.radius, fc="#eaf2f8", ec="#6b849c", lw=1.6))
    axes.axhline(turn[1], color=ink, lw=1.7)
    axes.text(-1.85, 3.27, "$y=3$", color=ink)
    axes.plot([0.29, 0.29, 0], [3, 2.71, 2.71], color=gray, lw=1.4)
    for origin, end, color in ((start, turn, blue), (turn, trial, purple), (start, trial, green)):
        axes.annotate(
            "",
            xy=(end[0], end[1]),
            xytext=(origin[0], origin[1]),
            arrowprops={
                "arrowstyle": "-|>",
                "lw": 3.4,
                "color": color,
                "shrinkA": 6,
                "shrinkB": 15,
                "mutation_scale": 16,
            },
            zorder=4,
        )
    axes.text(-0.25, 1.5, "Normal\n3 units", color=blue, ha="right", va="center", linespacing=1.3)
    axes.text(2, 3.3, "Tangent  4 units", color=purple, ha="center")
    axes.text(
        2.2,
        1.15,
        "Trial  5 units",
        color=green,
        ha="center",
        va="center",
        rotation=np.degrees(np.arctan2(trial[1] - start[1], trial[0] - start[0])),
    )
    axes.plot(*start, "o", ms=12, mec="white", mew=1.6, color=ink, zorder=5)
    axes.plot(*turn, "o", ms=11, mec=blue, mew=2, mfc="white", zorder=5)
    axes.plot(*trial, "D", ms=12, mec="white", mew=1.6, color=green, zorder=5)
    axes.plot(*result.point, "*", ms=22, mec="white", mew=1.2, color=ink, zorder=5)
    axes.text(0, -0.6, "Start  (0, 0)", ha="center", color=ink)
    axes.annotate(
        "First trial\n(4, 3)",
        xy=(trial[0], trial[1]),
        xytext=(4.45, 4.35),
        arrowprops={"arrowstyle": "-", "color": green, "shrinkB": 11},
        ha="center",
        color=green,
        linespacing=1.3,
    )
    axes.text(6, 2.52, "Minimum\n(6, 3)", ha="center", va="top", linespacing=1.3, color=ink)

    for y, color, heading, explanation in (
        (
            0.735,
            blue,
            "1   Reach the line",
            "The normal step raises $y$ from 0 to 3.\nAlone, it would raise the cost to 45.",
        ),
        (
            0.515,
            purple,
            "2   Move along the line",
            "Moving right reduces cost at $y=3$.\n"
            r"The radius leaves $\sqrt{5^2-3^2}=4$ units.",
        ),
        (
            0.295,
            green,
            "3   Test the sum",
            "The solver tests only the sum, at $(4,3)$.\n"
            "The cost falls from 36 to 13. The next\ntrial reaches the minimum cost of 9.",
        ),
    ):
        figure.text(0.653, y, heading, color=color, fontsize=17)
        figure.text(
            0.653, y - 0.032, explanation, color=ink, va="top", linespacing=1.45, fontsize=14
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
