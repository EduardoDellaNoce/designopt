# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare a Lanczos step with both minima of the same trust-region model.

Run ``python examples/simple_examples/trust_region_lanczos.py`` from ``designoptpy``.
Both methods start at the origin and use a unit trust radius for one trial.
The quadratic objective is its own model. Its gradient there is g = (1, 0)
and its Hessian is B = diag(1, -2).

The generalized Lanczos trust-region (GLTR) method builds a subspace from
g, B g, B² g, and so on. Here B g = g. No second direction appears.
This is Lanczos breakdown. Along the horizontal axis the minimum is at
(-1, 0). The gradient vanishes there. Moving vertically would leave the ball.
Can we shorten the horizontal step and use the negative vertical curvature?

The dense Moré-Sorensen method sees both directions. The shift λ = 2 makes
B + λI positive semidefinite and singular. The shifted equation fixes
p₁ = -1/3 and leaves p₂ free. In this hard case, either choice p₂ = ±√8/3
completes a unit step. On the circle the model equals 3(p₁ + 1/3)²/2 - 7/6.
Both steps therefore reach the same minimum.
The solver evaluates one of them. The figure also marks the other by symmetry.
See :mod:`designoptpy.point.methods.trust_region` for the outer stationarity test.

The script saves output and a figure in ``RESULTS/trust_region_lanczos/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the two kinds of evidence in a Python session started in ``designoptpy``::

    from examples.simple_examples.trust_region_lanczos import run
    gltr, dense = run(results_folder=None, keep_figures=True)
    print(gltr.history[0].subspace_converged, gltr.history[0].ball_optimal)
    print(dense.history[0].hard_case, dense.history[0].ball_optimal)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    OptimizationProblem,
    TrustRegionIteration,
    TrustRegionOptions,
    TrustRegionResult,
    trust_region,
)


def _objective(points: FloatArray) -> FloatArray:
    """Return one quadratic value per row."""
    return points[:, 0] + points[:, 0] ** 2 / 2 - points[:, 1] ** 2


def _draw(
    figure: Figure, gltr: TrustRegionIteration, dense: TrustRegionIteration, mirror: FloatArray
) -> None:
    """Show both recorded steps and the reflected minimum on the same unit ball."""
    axes = figure.subplots()
    ink, blue, purple = "#12283d", TOL_BRIGHT["blue"], TOL_BRIGHT["purple"]
    axes.set_title(r"Here Lanczos misses negative curvature along $p_2$", fontsize=19, pad=39)
    axes.text(
        0.5,
        1.035,
        r"Gray contours show the model $m(p)=p_1 + p_1^2/2 - p_2^2$",
        transform=axes.transAxes,
        ha="center",
        fontsize=14,
        color=ink,
    )
    axes.set_aspect("equal")
    axes.set(xlim=(-1.85, 1.7), ylim=(-1.14, 1.14))
    axes.set_xlabel(r"Step component $p_1$")
    axes.set_ylabel(r"Step component $p_2$")
    axes.set_xticks([-1, -0.5, 0, 0.5, 1])
    axes.set_yticks([-1, -0.5, 0, 0.5, 1])
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)
    radius = gltr.trust_radius
    ticks = axes.get_yticks()
    axes.hlines(
        ticks,
        axes.get_xlim()[0],
        np.where(np.abs(ticks) == radius, -1.5, -np.sqrt(radius**2 - ticks**2)),
        color="#b3bfce",
        linewidth=0.9,
        zorder=0,
    )
    background = {"facecolor": "white", "edgecolor": "none", "pad": 2}
    axes.add_patch(Circle((0, 0), radius, facecolor="#edf5fb", edgecolor="none", zorder=0))
    grid = np.linspace(-radius, radius, 401)
    x, y = np.meshgrid(grid, grid)
    values = _objective(np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
    values[x**2 + y**2 > radius**2] = np.nan
    contours = axes.contour(
        x, y, values, levels=[-1, -0.5, 0, 0.5, 1], colors="#a8b7c8", linewidths=1.2
    )
    axes.clabel(
        contours,
        manual=[(-0.45, 0.81), (-0.45, 0.39), (0.28, 0.56), (0.52, 0.4), (0.8, 0.35)],
        fmt=lambda level: f"${level:g}$",
        fontsize=11,
        colors="#526174",
    )
    axes.add_patch(Circle((0, 0), radius, fill=False, edgecolor=ink, linewidth=1.8))
    axes.annotate(
        rf"Trust boundary" "\n" rf"$\|p\|={radius:g}$",
        xy=(0.8, 0.6),
        xytext=(1.03, 0.76),
        linespacing=1.45,
        va="center",
        color=ink,
        arrowprops={"arrowstyle": "-", "color": ink, "shrinkB": 4},
    )

    origin = gltr.starting_point
    step = gltr.search_direction
    axes.plot([-radius, radius], [0, 0], "--", color=purple, linewidth=2)
    axes.annotate(
        "",
        xy=(step[0], step[1]),
        xytext=(origin[0], origin[1]),
        arrowprops={"arrowstyle": "-|>", "color": purple, "lw": 3, "shrinkB": 6},
    )
    axes.annotate(
        "",
        xy=tuple(dense.search_direction),
        xytext=tuple(origin),
        arrowprops={"arrowstyle": "-|>", "color": blue, "lw": 2, "shrinkB": 8},
    )
    axes.plot(*origin, "o", markersize=9, color=ink, markeredgecolor="white", zorder=4)
    halo = [withStroke(linewidth=4, foreground="white")]
    axes.text(
        0, -0.08, r"Start, $\nabla m=(1,0)$", ha="center", va="top", color=ink, path_effects=halo
    )
    axes.text(0.18, 0.075, r"Lanczos subspace $p_2=0$", color=purple, path_effects=halo)
    axes.plot(*step, "s", markersize=11, color=purple, markeredgecolor="white", zorder=4)
    axes.text(
        -1.1,
        0,
        f"Lanczos step\n$m={gltr.trial_objective_value:.3f}$",
        ha="right",
        va="center",
        linespacing=1.45,
        fontsize=13,
        bbox=background,
        color=purple,
    )

    for point, label, fill in (
        (dense.search_direction, r"$\mathrm{Mor\acute{e}}$-Sorensen step", blue),
        (mirror, "Other ball minimum", "white"),
    ):
        axes.plot(
            *point,
            "D",
            markersize=10,
            markerfacecolor=fill,
            markeredgecolor=blue,
            markeredgewidth=2,
            zorder=4,
        )
        axes.annotate(
            f"{label}\n$m={dense.trial_objective_value:.3f}$",
            xy=(point[0], point[1]),
            xytext=(-0.77, point[1]),
            ha="right",
            va="center",
            linespacing=1.45,
            fontsize=13,
            bbox=background,
            color=blue,
            arrowprops={"arrowstyle": "-", "color": blue, "shrinkB": 10},
        )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> tuple[TrustRegionResult, TrustRegionResult]:
    """Compare one GLTR trial with one dense Moré-Sorensen trial.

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
    tuple[TrustRegionResult, TrustRegionResult]
        GLTR and Moré-Sorensen results, in that order.

    Raises
    ------
    ArithmeticError
        The recorded trials do not recover the subspace and ball minima.
    """
    problem = OptimizationProblem.from_bounds(_objective, [0, 0], [-2, -2], [2, 2])
    diagonal = np.array([1.0, -2.0])
    linear = np.array([1.0, 0.0])
    gltr = trust_region(
        problem,
        options=TrustRegionOptions(subproblem="gltr", initial_radius=1, max_iterations=1),
        gradient_function=lambda scalar, x: linear + diagonal * x,
        hessian_vector_function=lambda x, v: diagonal * v,
    )
    dense = trust_region(
        problem,
        options=TrustRegionOptions(subproblem="more-sorensen", initial_radius=1, max_iterations=1),
        gradient_function=lambda scalar, x: linear + diagonal * x,
        hessian_function=lambda scalar, x: np.diag(diagonal),
    )
    first, second = gltr.history[0], dense.history[0]
    assert isinstance(first, TrustRegionIteration) and isinstance(second, TrustRegionIteration)
    if not (
        first.gltr_stop_reason == "breakdown"
        and first.subspace_converged
        and first.ball_optimal is None
        and np.allclose(first.search_direction, [-1, 0])
    ):
        raise ArithmeticError("Lanczos must stop at the minimum on the horizontal axis.")
    if not (
        second.hard_case
        and second.ball_optimal
        and second.lambda_ == 2
        and np.isclose(second.search_direction[0], -1 / 3)
        and np.isclose(abs(second.search_direction[1]), np.sqrt(8) / 3)
    ):
        raise ArithmeticError("Moré-Sorensen must recover one of the two ball minima.")
    mirror = second.search_direction * [1, -1]

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("trust_region_lanczos", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(f"GLTR stops after {first.gltr_iterations} Lanczos vector.")
        print(
            f"The subspace minimum at {first.search_direction} "
            f"gives m = {first.trial_objective_value:g}."
        )
        print(f"Moré-Sorensen uses the hard case with shift {second.lambda_:g}.")
        print(f"The step {second.search_direction} gives m = {second.trial_objective_value:.6f}.")
        print(f"The reflected step {mirror} gives the same minimum on the ball.")
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(10, 7.5))
                try:
                    _draw(figure, first, second, mirror)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "trust_region_lanczos.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return gltr, dense


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare Lanczos and dense trust-region steps.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
