# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why a reflected least-squares step can beat stopping at a bound.

Run ``python examples/simple_examples/trust_region_reflective.py`` from ``designoptpy``.
The first residual couples both variables. Reducing the second residual pushes
the second variable up. Keeping the first residual small then pushes the first
variable down, past its lower bound.

At the origin, the negative gradient points away from the only bound.
The reflective scaling is therefore the identity. The residuals are affine,
so the first model gives the exact cost. Its minimum fits the trust radius
but violates the bound. The solver reverses the horizontal direction at the
first contact and minimizes the model along that reflected ray. Here this
wins over both shortening the proposal and following the negative gradient.
Only the chosen endpoint goes to the residual callback as a trial.

The script saves the console output and figure in ``RESULTS/trust_region_reflective/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the next trial in a Python session started in ``designoptpy``::

    from examples.simple_examples.trust_region_reflective import run
    fit = run(results_folder=None, keep_figures=True)
    for trial in fit.history[:2]:
        print(trial.step_kind, trial.trial_point, trial.trial_objective)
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
from designoptpy.core.plotting.style import GOOD_COLOR, TOL_BRIGHT
from designoptpy.point import (
    Bounds,
    LeastSquaresProblem,
    LeastSquaresResult,
    TrustRegionReflectiveIteration,
    TrustRegionReflectiveOptions,
    trust_region_reflective,
)


def _draw(
    figure: Figure, trial: TrustRegionReflectiveIteration, proposal: FloatArray, face: FloatArray
) -> None:
    """Extend the recorded model outside the box to show where its minimum lies."""
    start = trial.starting_point

    def cost(points: FloatArray) -> FloatArray:
        residuals = trial.residuals + (points - start) @ trial.jacobian.T
        return np.sum(residuals**2, axis=1) / 2

    axes = figure.subplots()
    axes.set_title("The bound reverses only the horizontal direction", fontsize=18, pad=40)
    axes.text(
        0.5,
        1.035,
        r"Cost contours for $F(x) = [(x_1 + x_2 - 1)^2 + (x_2 - 2)^2] / 2$",
        transform=axes.transAxes,
        ha="center",
        fontsize=13,
        color="#354861",
    )
    axes.set_aspect("equal")
    axes.set_xlabel(r"First variable $x_1$")
    axes.set_ylabel(r"Second variable $x_2$")
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)

    blue = "#245888"
    purple = TOL_BRIGHT["purple"]
    ink = "#12283d"
    gray = "#526174"
    halo = [withStroke(linewidth=4, foreground="white")]
    x, y = np.meshgrid(np.linspace(-2, 2, 401), np.linspace(-0.4, 2.45, 286))
    axes.axvspan(x.min(), face[0], color="#f0f2f5", zorder=0)
    values = cost(np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
    axes.contour(
        x, y, values, levels=[0.1, 0.25, 0.5, 1, 1.5, 2, 2.5, 3], colors="#b5bfcc", linewidths=1
    )
    axes.set(xlim=(x.min(), x.max()), ylim=(y.min(), y.max()))
    axes.axvline(face[0], color=blue, linewidth=2)
    axes.text(
        face[0] + 0.08,
        2.25,
        rf"Lower bound $x_1 = {face[0]:g}$",
        color=blue,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
    )
    axes.text(
        -1.85,
        1.05,
        "Below the lower bound",
        color=gray,
        bbox={"facecolor": "#f0f2f5", "edgecolor": "none", "pad": 1},
    )
    axes.plot(*np.column_stack((face, proposal)), "--", color=gray, linewidth=2)
    for origin, endpoint in ((start, face), (face, trial.trial_point)):
        axes.annotate(
            "",
            xy=(endpoint[0], endpoint[1]),
            xytext=(origin[0], origin[1]),
            arrowprops={
                "arrowstyle": "-" if endpoint is face else "-|>",
                "color": purple,
                "lw": 3,
                "shrinkB": 4,
            },
        )

    for point, label, marker, color, offset, align in (
        (start, "Start", "o", ink, (13, -6), "left"),
        (proposal, "Unconstrained proposal", "X", gray, (0, 13), "center"),
        (face, "Stopping here would give", "o", blue, (-16, -5), "right"),
        (trial.trial_point, "Accepted reflection", "D", GOOD_COLOR, (14, 8), "left"),
    ):
        axes.plot(
            *point,
            marker=marker,
            markersize=10,
            color=color,
            markerfacecolor="white" if point is face else color,
            markeredgecolor=color if point is face else "white",
            markeredgewidth=1.6,
            zorder=4,
        )
        axes.annotate(
            f"{label}\n$F = {cost(point[None, :])[0]:.3f}$",
            xy=(point[0], point[1]),
            xytext=offset,
            textcoords="offset points",
            ha=align,
            va="bottom" if point is proposal else "center",
            color=color,
            linespacing=1.4,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1} if point is start else None,
            path_effects=halo,
        )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> LeastSquaresResult:
    """Fit two coupled residuals and illustrate the first reflective step.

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
    LeastSquaresResult
        Full fit with all trials.

    Raises
    ------
    ArithmeticError
        The first trial misses the reflection or the solver misses the bounded minimum.
    """
    matrix = np.array([[1.0, 1.0], [0.0, 1.0]])
    bounds = Bounds(np.array([-0.1, -np.inf]), np.full(2, np.inf))
    problem = LeastSquaresProblem(
        lambda x: x @ matrix.T - np.array([1.0, 2.0]),
        np.zeros(2),
        jacobian=lambda x: matrix,
        bounds=bounds,
    )
    fit = trust_region_reflective(problem, options=TrustRegionReflectiveOptions(initial_radius=3.0))
    trial = fit.history[0]
    assert isinstance(trial, TrustRegionReflectiveIteration)
    # The first model has unit scaling. Its free step solves J p = -r.
    step = np.linalg.solve(trial.jacobian, -trial.residuals)
    proposal = trial.starting_point + step
    fraction = bounds.maximum_step(trial.starting_point, step)[0]
    face = trial.starting_point + fraction * step
    if not (
        trial.step_accepted
        and trial.step_kind == "reflected"
        and 0 < fraction < 1
        and np.linalg.norm(step) < trial.trust_radius
    ):
        raise ArithmeticError("The first trial must reflect at the lower bound.")
    # At x₁ = -0.1 the best x₂ is the mean of the two targets 1.1 and 2.
    if not fit.success or not np.allclose(fit.point, [-0.1, 1.55]):
        raise ArithmeticError("The solver missed the bounded minimum.")

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("trust_region_reflective", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(f"The path to {proposal} meets the lower bound at {face}.")
        print(f"Reflection changes the direction from {step} to {step * [-1, 1]}.")
        print(f"The solver accepts {trial.trial_point} with cost {trial.trial_objective:.4f}.")
        print(f"The final cost is {fit.objective_value:.4f} at {fit.point}.")
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(9.5, 7.6))
                try:
                    _draw(figure, trial, proposal, face)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "trust_region_reflective.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return fit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect a reflected least-squares step.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
