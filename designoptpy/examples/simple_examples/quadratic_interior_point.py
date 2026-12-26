# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See the product term that Mehrotra's corrector adds to the first step.

Run ``python examples/simple_examples/quadratic_interior_point.py`` from ``designoptpy``.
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

The script saves console output and a figure in ``RESULTS/quadratic_interior_point/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the first step in Python from ``designoptpy``::

    from examples.simple_examples.quadratic_interior_point import run
    result = run(results_folder=None, keep_figures=True)
    first = result.history[0]
    print(first.centering, first.step_length, first.point)
    print(first.complementarity, result.optimality_certificate)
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
from designoptpy.core.plotting.style import GOOD_COLOR, darker_color
from designoptpy.point import (
    Bounds,
    QuadraticInteriorPointIteration,
    QuadraticProgram,
    QuadraticProgrammingResult,
    solve_quadratic_program,
)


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


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> QuadraticProgrammingResult:
    """Solve the bounded quadratic and explain the first predictor-corrector pair.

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
    QuadraticProgrammingResult
        Certified solution and recorded predictor-corrector steps.

    Raises
    ------
    ArithmeticError
        The first step differs from the calculation or the minimum is uncertified.
    """
    program = QuadraticProgram(
        np.eye(1), np.array([-4.0]), 4.0, Bounds(np.array([-np.inf]), np.ones(1))
    )
    result = solve_quadratic_program(program, [0], method="interior-point")
    if not (
        result.history
        and result.success
        and result.optimality_certificate is not None
        and result.optimality_certificate.certified
        and np.allclose(result.point, [1])
        and np.isclose(result.objective_value, 1)
    ):
        raise ArithmeticError("The method must certify x = 1 with cost 1.")

    first = result.history[0]
    assert isinstance(first, QuadraticInteriorPointIteration)
    predictor = 1 / 1.5
    missing = (-predictor) * (-predictor / 2)
    centering = (missing / 2) ** 3
    corrected = (1 + missing - centering) / 1.5
    accepted = float(first.point[0])
    product = (1 - accepted) * (1 - accepted / 2)
    if not (
        np.isclose(first.tau, 1)
        and np.isclose(first.centering, centering)
        and np.isclose(accepted, corrected * first.step_length)
        and np.isclose(2 * first.complementarity, product + first.tau * first.kappa)
    ):
        raise ArithmeticError("The first step must include the predictor's product term.")

    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("quadratic_interior_point", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(f"The affine predictor gives x = {predictor:.3f} and leaves sz = {missing:.3f}.")
            print(
                f"The cubed mean product ratio sets the centering weight to {first.centering:.6f}."
            )
            print(f"The corrector gives x = {corrected:.6f} before step limiting.")
            print(f"The solver takes {first.step_length:.3%} of that step.")
            print(f"Step 1 reaches x = {accepted:.6f} with sz = {product:.6f}.")
            print(f"Certified x = {result.point[0]:.6f} with cost {result.objective_value:.6f}.")
            if archive is not None or show_figures or keep_figures:
                style = figure_style(font_size=14)
                # The two panels have fixed positions, including on redraw after export.
                style["figure.constrained_layout.use"] = False
                with plt.ioff(), plt.rc_context(style):
                    figure = plt.figure(figsize=(12, 7.5))
                    _draw(figure, predictor, first)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "quadratic_interior_point.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect one interior-point correction.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)
