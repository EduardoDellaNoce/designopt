# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how a quadratic constraint model corrects a step along a tangent.

Run ``python examples/simple_examples/cobyqa.py`` from ``designoptpy``.
Constrained optimization by quadratic approximations (COBYQA) minimizes
``f = 2y - x`` subject to ``g = x² - 4y <= 0``. Five initial samples give
the slopes and curvature along the axes. Along x, the second difference
divided by the squared spacing is ``(4 - 2(0) + 4) / 2² = 2``. Along y,
the slope is -4 and the curvature is zero. The first model sets the
unknown mixed derivative to zero. This reproduces g exactly here.

At the origin, the linearized constraint requires y >= 0. The multiplier
in the Lagrangian ``L = f + λg`` balances the slopes in y. Solving
``2 - 4λ = 0`` gives λ = 1/2. Along the tangent y = 0, the slope at the
origin is -1 and the curvature is ``2λ = 1``. The model ``-x + x²/2``
therefore has its minimum at x = 1, inside the trust radius of 2.

Before testing a trial, the quadratic model predicts g = 1 at (1, 0).
The slope in y is -4. The second-order correction solves ``1 - 4Δy = 0``.
The solver evaluates and accepts (1, 1/4) at cost -1/2.
Every feasible point satisfies ``2y - x >= x²/2 - x = (x - 1)²/2 - 1/2``.
The accepted trial attains this lower bound.
See :mod:`designoptpy.point.methods.cobyqa` for the method.

The script saves console output and a figure in ``RESULTS/cobyqa/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the constraint model and corrected trial from ``designoptpy``::

    from examples.simple_examples.cobyqa import run
    result = run(results_folder=None, keep_figures=True)
    first = result.history[0]
    print(first.interpolation_points)
    print(first.model_gradients[1], first.model_hessians[1])
    print(first.tangential_step, first.trial_point)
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
from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, darker_color
from designoptpy.point import (
    CobyqaIteration,
    CobyqaOptions,
    ConstrainedOptimizationResult,
    NonlinearConstraints,
    OptimizationProblem,
    cobyqa,
)


def _constraint(points: FloatArray) -> FloatArray:
    """Return one signed residual per design. Positive values violate the limit."""
    return points[:, 0] ** 2 - 4 * points[:, 1]


def _draw(figure: Figure, first: CobyqaIteration) -> None:
    """Show the interpolation samples and enlarge the first corrected step."""
    points = first.interpolation_points
    center, trial = first.model_center, first.trial_point
    assert points is not None and first.tangential_step is not None and trial is not None
    tangent = center + first.tangential_step
    ink, gray = "#12283d", "#42566e"
    blue, red, green = "#205d94", darker_color(BAD_COLOR), darker_color(GOOD_COLOR)
    shade = "#e1f1eb"
    halo = [withStroke(linewidth=4, foreground="white")]
    figure.suptitle(
        "COBYQA corrects the tangent step before testing it", y=0.97, fontsize=22, color=ink
    )
    figure.text(
        0.5,
        0.875,
        r"Minimize $f = 2y - x$ subject to $g = x^2 - 4y \leq 0$.  The shaded region is feasible.",
        ha="center",
        color=gray,
        fontsize=16,
    )
    samples = figure.add_axes((0.07, 0.26, 0.39, 0.50))
    step = figure.add_axes((0.56, 0.26, 0.405, 0.50))
    for axes, title, left, right, bottom, top, xticks, yticks in (
        (
            samples,
            "Five samples reveal the curvature",
            -2.6,
            2.6,
            -2.6,
            2.6,
            [-2, 0, 2],
            [-2, 0, 2],
        ),
        (
            step,
            "The model supplies a second-order correction",
            -0.3,
            1.6,
            -0.48,
            1.1,
            [0, 0.5, 1, 1.5],
            [0, 0.25, 0.5, 0.75, 1],
        ),
    ):
        axes.set_title(title, fontsize=16, pad=12, color=ink)
        axes.set(
            xlim=(left, right),
            ylim=(bottom, top),
            xlabel="$x$",
            ylabel="$y$",
            xticks=xticks,
            yticks=yticks,
        )
        axes.spines[:].set_visible(False)
        axes.xaxis.label.set_color(ink)
        axes.yaxis.label.set_color(ink)
        axes.tick_params(length=0, colors=gray)
        axes.grid(False)
        x = np.linspace(left, right, 301)
        axes.fill_between(x, x**2 / 4, top, color=shade)
        axes.plot(x, x**2 / 4, color=ink, lw=2)

    samples.plot([-2, 2], [0, 0], "--", color="#708196", lw=1.5)
    samples.plot([0, 0], [-2, 2], "--", color="#708196", lw=1.5)
    for (x, y), value in zip(points, _constraint(points), strict=True):
        color = red if value > 0 else blue
        samples.plot(
            x, y, "X" if value > 0 else "o", ms=13, color=color, mec="white", mew=1.4, zorder=4
        )
        samples.annotate(
            f"$g = {value:g}$",
            xy=(x, y),
            xytext=(12 if x == 0 else 0, 0 if y else -20),
            textcoords="offset points",
            ha="left" if x == 0 else "center",
            va="center",
            color=color,
            path_effects=halo if y <= 0 else None,
        )
    samples.annotate(
        "Boundary\n$y=x^2/4$",
        xy=(-1.5, 1.5**2 / 4),
        xytext=(-1.5, 1.45),
        color=ink,
        ha="center",
        arrowprops={"arrowstyle": "-", "color": ink, "shrinkB": 4},
    )
    for start, end, color in ((center, tangent, blue), (tangent, trial, green)):
        step.annotate(
            "",
            xy=(end[0], end[1]),
            xytext=(start[0], start[1]),
            arrowprops={
                "arrowstyle": "-|>",
                "lw": 3.2,
                "color": color,
                "shrinkA": 7,
                "shrinkB": 7,
                "mutation_scale": 16,
                "path_effects": halo,
            },
            zorder=3,
        )
    for point, marker, color in ((center, "o", blue), (tangent, "X", red), (trial, "D", green)):
        step.plot(*point, marker, ms=13, color=color, mec="white", mew=1.4, zorder=4)
    step.text(0.5, -0.12, "Tangent step", color=blue, ha="center")
    step.text(0, -0.14, "Start\n$(0, 0)$", color=blue, ha="center", va="top")
    step.text(1, -0.23, "Before correction\n$(1, 0)$", color=red, ha="center", va="top")
    step.text(1.09, 0.125, f"Add {trial[1] - tangent[1]:.2f}\nto $y$", va="center", color=green)
    step.annotate(
        "Accepted minimum\n$(1, 0.25)$, cost $-0.5$",
        xy=(trial[0], trial[1]),
        xytext=(0.60, 0.64),
        ha="center",
        va="center",
        color=green,
        linespacing=1.4,
        arrowprops={"arrowstyle": "-", "color": green, "shrinkB": 9},
    )
    figure.text(
        0.265,
        0.055,
        "Along $x$, the curvature of $g$ is $(4-2(0)+4)/2^2=2$.\n"
        r"Balancing $y$ slopes gives $2-4\lambda=0$, so the multiplier is $\lambda=1/2$."
        "\n"
        r"On $y=0$, $f+\lambda g=-x+x^2/2$ is lowest at $x=1$.",
        ha="center",
        color=ink,
        fontsize=14,
        linespacing=1.4,
    )
    figure.text(
        0.76,
        0.055,
        "At $(1,0)$ the model predicts $g=1$.\n"
        r"The slope $\partial g/\partial y=-4$ gives $1-4\Delta y=0$."
        "\n"
        "Raising $y$ by $1/4$ restores feasibility.",
        ha="center",
        color=ink,
        fontsize=14,
        linespacing=1.4,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ConstrainedOptimizationResult:
    """Solve the constrained problem and illustrate the first correction.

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
    ConstrainedOptimizationResult
        The constrained minimum and recorded models of the solve.

    Raises
    ------
    ArithmeticError
        The initial model, first step or result differs from the illustration.
    """
    problem = OptimizationProblem.from_bounds(
        lambda p: 2 * p[:, 1] - p[:, 0],
        [0, 0],
        [-4, -4],
        [4, 4],
        constraints=NonlinearConstraints(inequality=_constraint),
    )
    result = cobyqa(problem, options=CobyqaOptions(initial_radius=2.0, retain_model=True))
    if not result.success or not result.history or not np.allclose(result.point, [1, 0.25]):
        raise ArithmeticError("The solve must reach the minimum at (1, 0.25).")
    first = result.history[0]
    assert isinstance(first, CobyqaIteration)
    points, gradients, hessians = (
        first.interpolation_points,
        first.model_gradients,
        first.model_hessians,
    )
    assert points is not None and gradients is not None and hessians is not None
    if not (
        np.allclose(first.model_center, [0, 0])
        and np.allclose(np.sort(_constraint(points)), [-8, 0, 4, 4, 8])
        and np.allclose(gradients[0], [-1, 2])
        and np.allclose(hessians[0], 0)
        and np.allclose(gradients[1], [0, -4])
        and np.allclose(hessians[1], [[2, 0], [0, 0]])
    ):
        raise ArithmeticError("The first models must reproduce the cost and constraint.")
    # Balance the vertical slopes. Along y = 0 only the horizontal curvature matters.
    multiplier = -gradients[0, 1] / gradients[1, 1]
    curvature = hessians[0, 0, 0] + multiplier * hessians[1, 0, 0]
    distance = -gradients[0, 0] / curvature
    assert first.tangential_step is not None and first.normal_step is not None
    tangent = first.tangential_step
    predicted = tangent @ (gradients[1] + 0.5 * (hessians[1] @ tangent))
    correction = -predicted / gradients[1, 1]
    if not (
        np.allclose(first.normal_step, 0)
        and np.isclose(distance, 1)
        and distance <= first.trust_radius
        and np.allclose(tangent, [distance, 0])
        and first.accepted
        and first.trial_point is not None
        and np.allclose(first.trial_point - tangent, [0, correction])
        and np.isclose(first.objective_value, -0.5)
    ):
        raise ArithmeticError("The first correction must reach the minimum on the parabola.")

    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("cobyqa", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(f"The five samples give constraint curvature {hessians[1, 0, 0]:g} along x.")
            print(f"Balancing the y slopes gives a multiplier of {multiplier:g}.")
            print(f"The tangent model has slope {gradients[0, 0]:g} and curvature {curvature:g}.")
            print(f"Its minimum lies at x = {distance:g} inside radius {first.trust_radius:g}.")
            print(f"The tangent reaches {tangent}. The model predicts g = {predicted:g}.")
            print(f"The slope {gradients[1, 1]:g} in y gives a correction of {correction:g}.")
            print(f"Accepted trial {first.trial_point}, cost {first.objective_value:g}.")
            print(f"Feasible minimum at {result.point}, cost {result.objective_value:g}.")
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=14)):
                    figure = plt.figure(figsize=(12, 8.3), layout="none")
                    _draw(figure, first)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "cobyqa.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect a COBYQA correction on a parabola.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)
