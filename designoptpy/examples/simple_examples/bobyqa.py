# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how BOBYQA continues along a bound within one trust-region step.

Run ``python examples/simple_examples/bobyqa.py`` from ``designoptpy``.
Bound optimization by quadratic approximation (BOBYQA) fits a model
to objective values. Here six samples determine the full quadratic
``q(x, y) = (x - 2)^2 + (x + y - 2)^2``. It matches the cost exactly.

The figure enlarges the first step from the best sample at (1, 1).
The model gradient there is (-2, 0), so the first direction increases x.
The line minimum at x = 1.5 lies beyond the upper bound of 1.4.
The box trust-region solver (TRSBOX) fixes x at 1.4 and restarts in y.
Both moves fit inside the trust region. The solver evaluates the cost
only at the endpoint of this step. The intermediate contact in the figure
comes from the recorded model. See :mod:`designoptpy.point.methods.bobyqa`.

The script saves console output and a figure in ``RESULTS/bobyqa/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the samples and the first trial in Python from ``designoptpy``::

    from examples.simple_examples.bobyqa import run
    result = run(results_folder=None, keep_figures=True)
    first = result.history[0]
    print(first.interpolation_points, first.interpolation_values)
    print(first.model_center, first.model_gradient, first.trial_point)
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
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import GOOD_COLOR, darker_color
from designoptpy.point import (
    BobyqaIteration,
    BobyqaOptions,
    ConstrainedOptimizationResult,
    OptimizationProblem,
    bobyqa,
)


def _cost(points: FloatArray) -> FloatArray:
    """Couple the two coordinates so changing x shifts the best y."""
    x, y = points.T
    cost: FloatArray = (x - 2) ** 2 + (x + y - 2) ** 2
    return cost


def _model(first: BobyqaIteration, points: FloatArray) -> FloatArray:
    """Evaluate the recorded quadratic without calling the objective."""
    assert first.interpolation_values is not None
    assert first.model_gradient is not None and first.model_hessian is not None
    steps = points - first.model_center
    slopes = first.model_gradient + 0.5 * (steps @ first.model_hessian)
    return first.interpolation_values.min() + np.sum(steps * slopes, axis=1)


def _draw(figure: Figure, first: BobyqaIteration, contact: FloatArray) -> None:
    """Trace two model moves and distinguish the only new observation."""
    assert first.trial_point is not None and first.trial_objective_value is not None
    center, trial = first.model_center, first.trial_point
    initial, predicted = _model(first, np.vstack((center, contact)))
    bound = contact[0]
    ink, gray = "#12283d", "#465a70"
    blue, purple, green = "#205d94", "#922965", darker_color(GOOD_COLOR)

    figure.suptitle("BOBYQA keeps searching along the bound", fontsize=21, color=ink, y=0.97)
    figure.text(
        0.5,
        0.87,
        "Curves show the model $q=(x-2)^2+(x+y-2)^2$, which equals the cost here.",
        color=gray,
        ha="center",
        fontsize=14,
    )
    axes = figure.add_axes((0.08, 0.25, 0.9, 0.565))
    axes.set(
        xlim=(0.5, 2.08),
        ylim=(0.31, 1.31),
        aspect="equal",
        xticks=[0.6, 0.8, 1, 1.2, 1.4],
        yticks=[0.4, 0.6, 0.8, 1, 1.2],
        xlabel="$x$",
        ylabel="$y$",
    )
    axes.xaxis.set_label_coords(0.28, -0.095)
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0, colors=gray)
    axes.grid(False)

    x, y = np.meshgrid(np.linspace(0.5, bound, 200), np.linspace(0.31, 1.31, 200))
    q = _model(first, np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
    levels = [0.48, 0.75, 1, 1.5, 2]
    axes.contour(x, y, q, levels, colors="#708196", linewidths=1.4)
    # Align labels on one horizontal slice, where cost decreases from left to right.
    row = 28
    for level in levels:
        location = np.interp(level, q[row, ::-1], x[row, ::-1])
        axes.text(
            location,
            y[row, 0],
            f"{level:g}",
            ha="center",
            va="center",
            color=gray,
            fontsize=13,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
        )
    axes.axvspan(bound, 2.08, color="#f0f3f7", lw=0)
    axes.axvline(bound, color=ink, lw=2, linestyle=(0, (5, 4)))
    axes.text(1.47, 1.21, rf"Beyond the bound  $x > {bound:g}$", color=ink, fontsize=15)
    for start, end, color in ((center, contact, purple), (contact, trial, green)):
        axes.annotate(
            "",
            xy=(end[0], end[1]),
            xytext=(start[0], start[1]),
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": 3.2,
                "mutation_scale": 22,
                "shrinkA": 7,
                "shrinkB": 9,
            },
        )

    axes.plot(*center, "o", ms=13, color=blue, mec="white", mew=1.5, zorder=5)
    axes.plot(*contact, "D", ms=11, mfc="white", mec=purple, mew=2.3, zorder=5)
    axes.plot(*trial, "D", ms=13, color=green, mec="white", mew=1.5, zorder=5)
    axes.text(
        center[0] - 0.02,
        center[1] + 0.065,
        f"Start\nCost {initial:g}",
        ha="right",
        va="bottom",
        color=blue,
        linespacing=1.25,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
    )
    axes.text(
        1.47,
        contact[1],
        f"1. Steepest descent to $x={bound:g}$\n$q({bound:g},{contact[1]:g})={predicted:.2f}$",
        va="center",
        color=purple,
        linespacing=1.5,
    )
    axes.text(
        1.47,
        trial[1],
        f"2. Hold $x$. Lower $y$ to {trial[1]:g}\nObserved cost {first.trial_objective_value:.2f}",
        va="center",
        color=green,
        linespacing=1.4,
    )
    figure.text(
        0.5,
        0.028,
        "At $(1,1)$, the negative gradient $(2,0)$ points right.\n"
        "On the bound, $q(1.4,y)=0.36+(y-0.6)^2$ is smallest at $y=0.6$.\n"
        "Only the endpoint needs a new evaluation.",
        linespacing=1.35,
        ha="center",
        fontsize=14,
        color=ink,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ConstrainedOptimizationResult:
    """Follow the first BOBYQA step to the minimum on a box face.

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
        The bounded minimum and the recorded models.

    Raises
    ------
    ArithmeticError
        The model, first trial or returned design differs from the illustration.
    """
    problem = OptimizationProblem.from_bounds(_cost, [0, 0], [-2, -2], [1.4, 2])
    options = BobyqaOptions(n_interpolation_points=6, retain_model=True)
    result = bobyqa(problem, options=options)
    if not result.success or not result.history or not np.allclose(result.point, [1.4, 0.6]):
        raise ArithmeticError("The solve must reach the bounded minimum at (1.4, 0.6).")
    first = result.history[0]
    assert isinstance(first, BobyqaIteration)
    center = first.model_center
    contact = np.array([problem.bounds.upper[0], center[1]])
    predicted = _model(first, contact[None, :])[0]
    if not (
        first.step_kind == "trust-region"
        and first.model_gradient is not None
        and first.model_hessian is not None
        and np.allclose(center, [1, 1])
        and np.allclose(first.model_gradient, [-2, 0])
        and np.allclose(first.model_hessian, [[4, 2], [2, 2]])
        and first.trial_point is not None
        and np.allclose(first.trial_point, result.point)
        and np.linalg.norm(first.trial_point - center) < first.trust_radius
        and first.trial_objective_value is not None
        and np.allclose([predicted, first.trial_objective_value], [0.52, 0.36])
    ):
        raise ArithmeticError("The first trial must reduce cost along the upper bound of x.")

    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("bobyqa", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(f"First model center {center}, gradient {first.model_gradient}.")
            print(f"Contact at {contact}, predicted cost {predicted:.2f}.")
            print(f"Trial at {first.trial_point}, observed cost {first.trial_objective_value:.2f}.")
            print(f"Bounded minimum at {result.point}, cost {result.objective_value:.2f}.")
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=14)):
                    figure = plt.figure(figsize=(10.5, 7.7), layout="none")
                    _draw(figure, first, contact)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "bobyqa.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Follow a BOBYQA step along a box face.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)
