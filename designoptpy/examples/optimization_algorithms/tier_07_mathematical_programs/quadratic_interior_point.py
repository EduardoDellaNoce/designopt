# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See the product term that Mehrotra's corrector adds to the first step.

The cost ``(x - 2)^2`` decreases up to the bound x = 1. The minimum cost is 1.
The slack s = 1 - x measures the remaining distance to that bound.
The multiplier z balances the slope of the cost. The solver divides the
variable part of the cost by 4, so stationarity gives z = 1 - x/2.
At the solution the product sz must vanish. This is complementary slackness.

Here the start x = 0 already satisfies feasibility and stationarity with s = z = 1.
The homogeneous scale tau stays at 1 on this step. The affine predictor sets
the tangent 1 - 3x/2 to zero. This gives x = 2/3. The true product is still
2/9 because the tangent omits the product of the changes in s and z.

The embedding adds a second product, tau times kappa. It starts at 1 and
the predictor reduces it to zero. The mean product therefore falls from
1 to 1/9. Its cubed ratio sets the centering weight sigma. The corrector
solves 1 - 3x/2 + 2/9 = sigma. The solver takes 99.6% of this step to keep a
margin from kappa = 0. See :mod:`designoptpy.point.methods.quadratic_interior_point`.

Read decision.png from left to right. In run().history[0], compare
centering with the value obtained by omitting the product term.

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

from designoptpy.core.io import RunArchive
from designoptpy.core.plotting.style import GOOD_COLOR, darker_color
from designoptpy.point import (
    Bounds,
    QuadraticInteriorPointIteration,
    QuadraticProgram,
    QuadraticProgrammingResult,
    solve_quadratic_program,
)


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> QuadraticProgrammingResult:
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
    QuadraticProgrammingResult
        Complete predictor-corrector run with the optimality certificate.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("quadratic_interior_point", results_folder=Path(results_folder))
    ) as archive:
        program = QuadraticProgram(
            np.eye(1), np.array([-4.0]), 4.0, Bounds(np.array([-np.inf]), np.ones(1))
        )
        result = solve_quadratic_program(program, [0], method="interior-point")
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


def explain_steps(result: QuadraticProgrammingResult) -> None:
    """Trace the decisions and check the recorded result."""
    first = result.history[0]
    assert isinstance(first, QuadraticInteriorPointIteration)
    predictor = 1 / 1.5
    missing = (-predictor) * (-predictor / 2)
    centering = (missing / 2) ** 3
    corrected = (1 + missing - centering) / 1.5
    print("Affine predictor", predictor, "Omitted product", missing)
    print("Predicted centering", centering, "Recorded", first.centering)
    print(
        "Corrected step",
        corrected,
        "After limiting",
        corrected * first.step_length,
        "Recorded",
        first.point,
    )
    x = result.point[0]
    print("Bound residual", x - 1, "Cost above 1", (x - 2) ** 2 - 1)
    if result.optimality_certificate is not None:
        print("Certified", result.optimality_certificate.certified)


def check_solution(result: QuadraticProgrammingResult) -> None:
    """Compare the full run with the reference solution."""
    print(result.status.value, result.point, "Cost", result.objective_value)
    print("Iterations", result.n_iterations)


def plot_run(
    result: QuadraticProgrammingResult,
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

    method = "Quadratic interior point"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        with plt.rc_context(figure_style(font_size=14)):
            figure = plt.figure(figsize=(12, 7.5), layout="none")
            first = result.history[0]
            assert isinstance(first, QuadraticInteriorPointIteration)
            _draw(figure, 1 / 1.5, first)
        record("decision", figure)


def _draw(figure: Figure, predictor: float, first: QuadraticInteriorPointIteration) -> None:
    """Compare the tangent prediction and the accepted step on the same product curve."""
    accepted = float(first.point[0])
    before = (1 - predictor) * (1 - predictor / 2)
    after = (1 - accepted) * (1 - accepted / 2)
    ink, gray = "#12283d", "#42566e"
    blue, purple, green = "#205d94", "#7d3776", darker_color(GOOD_COLOR)
    halo = [withStroke(linewidth=3, foreground="white")]

    figure.suptitle(
        "Why the interior-point method corrects its prediction",
        y=0.97,
        fontsize=22,
        color=ink,
    )
    figure.text(
        0.5,
        0.84,
        "Minimize $(x-2)^2$ for $x \\leq 1$.  At the minimum, the product $sz$ must vanish.\n"
        "Slack $s=1-x$ measures room to move. "
        "The multiplier $z=1-x/2$ balances the scaled cost slope.",
        ha="center",
        color=gray,
        fontsize=15,
        linespacing=1.35,
    )
    prediction = figure.add_axes((0.08, 0.235, 0.385, 0.51))
    correction = figure.add_axes((0.575, 0.235, 0.385, 0.51))
    for axes, title, left, right, top, ticks in (
        (prediction, "The tangent predicts zero", -0.035, 1.05, 1.13, [0, 0.5, 1]),
        (correction, "Closer view of the corrected step", 0.59, 1.04, 0.3, [0, 0.1, 0.2, 0.3]),
    ):
        axes.set_title(title, fontsize=17, pad=13, color=ink)
        axes.set(
            xlim=(left, right),
            ylim=(-0.05 * top, top),
            yticks=ticks,
            xlabel="$x$",
            ylabel="Product $sz$",
        )
        axes.spines[:].set_visible(False)
        axes.xaxis.label.set_color(ink)
        axes.yaxis.label.set_color(ink)
        axes.tick_params(length=0, colors=gray)
        axes.grid(False)
        axes.axhline(0, color=gray, lw=1.2)
        x = np.linspace(max(0, left), 1, 200)
        axes.plot(x, (1 - x) * (1 - x / 2), color=blue, lw=3)
        axes.plot(predictor, before, "o", ms=12, mfc="white", mec=blue, mew=2.5, zorder=5)

    prediction.set_xticks([0, predictor, 1], ["0", "$2/3$", "1"])
    x = np.linspace(0, predictor, 100)
    prediction.fill_between(x, 1 - 1.5 * x, (1 - x) * (1 - x / 2), color="#e9eefa", zorder=0)
    prediction.plot(x, 1 - 1.5 * x, "--", lw=2.4, color=purple)
    prediction.plot([predictor, predictor], [0, before], ":", color=ink, lw=2)
    prediction.plot(0, 1, "o", ms=12, color=ink, mec="white", mew=1.5)
    prediction.plot(predictor, 0, "X", ms=14, color=purple, mec="white", mew=1.4)
    prediction.text(0.055, 1.0, "Start", color=ink, va="center")
    prediction.annotate(
        r"Product $(1-x)(1-x/2)$",
        xy=(0.42, 0.58 * 0.79),
        xytext=(0.35, 0.81),
        color=blue,
        arrowprops={"arrowstyle": "-", "color": blue, "shrinkB": 4},
    )
    prediction.annotate(
        "Tangent\n$1-3x/2$",
        xy=(0.415, 1 - 1.5 * 0.415),
        xytext=(0.07, 0.15),
        linespacing=1.35,
        color=purple,
        arrowprops={"arrowstyle": "-", "color": purple, "shrinkB": 4},
    )
    prediction.text(
        0.715, before + 0.06, "Predictor\n$sz=2/9$", color=blue, linespacing=1.35, path_effects=halo
    )

    correction.set_xticks([predictor, accepted, 1], ["$2/3$", f"{accepted:.3f}", "1"])
    # Centering sets a positive target on the shifted line.
    corrected = (1 + before - first.centering) / 1.5
    zero = (1 + before) / 1.5
    correction.plot([0, zero], [1 + before, 0], "--", lw=2.4, color=purple)
    correction.plot(zero, 0, "o", ms=8, mfc="white", mec=purple, mew=1.8, zorder=4)
    correction.text(zero + 0.012, 0.009, f"Zero at {zero:.3f}", color=purple, fontsize=13)
    correction.annotate(
        "Tangent $+\\,2/9$",
        xy=(0.72, 1 + before - 1.5 * 0.72),
        xytext=(0.605, 0.066),
        color=purple,
        path_effects=halo,
        arrowprops={"arrowstyle": "-", "color": purple, "shrinkB": 4},
    )
    correction.plot([accepted, accepted], [0, after], ":", color=green, lw=1.8)
    correction.plot(accepted, after, "D", color=green, ms=13, mec="white", mew=1.5, zorder=5)
    correction.plot(1, 0, "*", ms=19, color=ink, mec="white", mew=1, zorder=5)
    correction.annotate(
        "Predictor\n$sz=2/9$",
        xy=(predictor, before),
        xytext=(14, 6),
        textcoords="offset points",
        linespacing=1.35,
        color=blue,
    )
    correction.annotate(
        f"Accepted step 1\n$sz={after:.3f}$",
        xy=(accepted, after),
        xytext=(12, 8),
        textcoords="offset points",
        linespacing=1.35,
        color=green,
    )
    correction.text(
        0.982,
        0.045,
        "Least cost\n$x=1$",
        linespacing=1.35,
        ha="center",
        color=ink,
        path_effects=halo,
    )
    figure.text(
        0.27,
        0.055,
        "The tangent omits the product of the changes.\n"
        r"$\Delta s\,\Delta z=(-2/3)(-1/3)=2/9$",
        ha="center",
        color=ink,
        fontsize=14,
        linespacing=1.5,
    )
    figure.text(
        0.765,
        0.055,
        r"Adding $2/9$ shifts the zero from $2/3$ to $22/27 \approx 0.815$."
        "\n"
        f"Centering gives $x={corrected:.3f}$. "
        f"A {first.step_length:.1%} step reaches $x={accepted:.3f}$.",
        ha="center",
        color=ink,
        fontsize=14,
        linespacing=1.5,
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
