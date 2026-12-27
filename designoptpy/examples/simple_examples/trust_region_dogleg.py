# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Follow the first dogleg step from the origin to the trust boundary.

Run ``python examples/simple_examples/trust_region_dogleg.py`` from ``designoptpy``.
The quadratic objective is its own trust-region model. Its Newton point minimizes
the model but lies outside the first trust region. How far can the solver go?

The dogleg path first follows the negative gradient. The Cauchy point minimizes
the model along that ray inside the trust region. Here it lies strictly inside.
The path turns toward the Newton point and stops at the circle of radius 1.5.
The solver evaluates the endpoint. The bend is part of the model calculation.
See :mod:`designoptpy.point.methods.trust_region` for the acceptance and radius rules.

The script saves the console output and figure in ``RESULTS/trust_region_dogleg/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the next trial in a Python session started in ``designoptpy``::

    from examples.simple_examples.trust_region_dogleg import run
    result = run(results_folder=None, keep_figures=True)
    first, second = result.history
    print(first.reduction_ratio, second.trust_radius, second.trial_point)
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
from designoptpy.core.plotting.style import GOOD_COLOR, TOL_BRIGHT
from designoptpy.point import (
    OptimizationProblem,
    TrustRegionIteration,
    TrustRegionOptions,
    TrustRegionResult,
    trust_region,
)


def _objective(points: FloatArray) -> FloatArray:
    """Return one quadratic value per row."""
    return (points[:, 0] - 2) ** 2 / 2 + 2 * (points[:, 1] - 0.5) ** 2


def _draw(
    figure: Figure, trial: TrustRegionIteration, cauchy: FloatArray, newton: FloatArray
) -> None:
    """Draw the first trial in step coordinates with equal scales on both axes."""
    axes = figure.subplots()
    axes.set_title(
        "The trust radius cuts the dogleg path before the Newton point", fontsize=18, pad=40
    )
    axes.text(
        0.5,
        1.035,
        r"Gray contours show the model $m(p) = (p_1 - 2)^2 / 2 + 2 (p_2 - 0.5)^2$",
        fontsize=13,
        color="#354861",
        transform=axes.transAxes,
        ha="center",
    )
    axes.set_aspect("equal")
    axes.set_xlabel(r"Step component $p_1$")
    axes.set_ylabel(r"Step component $p_2$")
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)
    axes.axhline(0, color="#a6b1c0", linewidth=1)
    axes.axvline(0, color="#a6b1c0", linewidth=1)
    radius = trial.trust_radius
    blue = TOL_BRIGHT["blue"]
    purple = TOL_BRIGHT["purple"]
    ink = "#12283d"
    axes.add_patch(Circle((0, 0), radius, facecolor="#edf5fb", edgecolor="none", zorder=0))
    x, y = np.meshgrid(np.linspace(-0.4, 2.6, 301), np.linspace(-0.4, 1.7, 211))
    values = _objective(np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
    contours = axes.contour(
        x, y, values, levels=[0.1, 0.5, 1, 1.5, 2, 2.5, 3], colors="#b5bfcc", linewidths=1
    )
    axes.clabel(
        contours,
        manual=[(2.4, 1.44), (2.4, 1.15), (2.4, 0.89), (0.15, 1.15), (2.32, 0.66)],
        fmt="%g",
        colors="#526174",
        fontsize=11,
    )
    axes.add_patch(Circle((0, 0), radius, fill=False, edgecolor=blue, linewidth=2.2, zorder=2))
    axes.set(xlim=(-0.4, 2.6), ylim=(-0.4, 1.7))
    halo = [withStroke(linewidth=4, foreground="white")]
    axes.text(0.05, 1.58, rf"Trust boundary $\|p\| = {radius:g}$", color=blue, path_effects=halo)

    origin = np.zeros(2)
    step = trial.search_direction
    axes.plot(*np.column_stack((step, newton)), "--", color="#526174", linewidth=2)
    axes.text(
        1.75,
        0.655,
        "Unused segment",
        rotation=-14,
        ha="center",
        va="center",
        color="#526174",
        path_effects=halo,
    )
    for start, end in ((origin, cauchy), (cauchy, step)):
        axes.annotate(
            "",
            xy=(end[0], end[1]),
            xytext=(start[0], start[1]),
            arrowprops={"arrowstyle": "-|>", "color": purple, "lw": 3, "shrinkB": 4},
        )
    axes.text(
        0.39,
        0.39,
        "Negative gradient",
        color=purple,
        rotation=45,
        ha="center",
        path_effects=halo,
    )
    axes.text(
        1.03,
        0.63,
        "Toward Newton point",
        color=purple,
        rotation=-14,
        ha="center",
        va="center",
        path_effects=halo,
    )
    for point, label, marker, color, offset in (
        (origin, "Start", "o", ink, (26, -12)),
        (cauchy, "Cauchy point", "o", purple, (0, 13)),
        (step, "Dogleg step", "D", GOOD_COLOR, (45, 25)),
        (newton, "Newton point", "X", ink, (0, -11)),
    ):
        axes.plot(
            *point, marker=marker, markersize=10, color=color, markeredgecolor="white", zorder=4
        )
        axes.annotate(
            f"{label}\n$m = {_objective(point[None, :])[0]:.2f}$",
            xy=(point[0], point[1]),
            xytext=offset,
            linespacing=1.45,
            textcoords="offset points",
            ha="center",
            va="bottom" if offset[1] > 0 else "top",
            color=color,
            path_effects=halo,
        )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> TrustRegionResult:
    """Solve a quadratic and illustrate the first dogleg trial.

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
    TrustRegionResult
        Complete solver result with both trials.

    Raises
    ------
    ArithmeticError
        The first trial misses the second segment or the solve misses the minimum.
    """
    problem = OptimizationProblem.from_bounds(_objective, [0, 0], [-5, -5], [5, 5])
    result = trust_region(
        problem,
        options=TrustRegionOptions(subproblem="dogleg", initial_radius=1.5),
        gradient_function=lambda scalar, x: x * [1, 4] - 2,
        hessian_function=lambda scalar, x: np.diag([1.0, 4.0]),
    )
    trial = result.history[0]
    assert isinstance(trial, TrustRegionIteration)
    gradient, hessian = trial.gradient, trial.hessian
    # Minimize m(-t g) over t to find the bend. The Newton point solves H p = -g.
    cauchy = -(gradient @ gradient) / (gradient @ hessian @ gradient) * gradient
    newton = np.linalg.solve(hessian, -gradient)
    step = trial.search_direction
    fraction = (step[0] - cauchy[0]) / (newton[0] - cauchy[0])
    if not (
        trial.step_accepted
        and 0 < fraction < 1
        and np.allclose(step, cauchy + fraction * (newton - cauchy))
        and np.isclose(np.linalg.norm(step), trial.trust_radius)
    ):
        raise ArithmeticError("The first trial must reach the boundary on the second segment.")
    if not result.success or not np.allclose(result.point, newton):
        raise ArithmeticError("The solver did not reach the quadratic minimum.")

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("trust_region_dogleg", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(f"Cauchy point {cauchy} lies inside the trust radius of {trial.trust_radius:g}.")
        print(f"The solver takes {fraction:.1%} of the segment toward {newton}.")
        print(f"The accepted step {step} reduces the objective by {trial.actual_reduction:.4f}.")
        print(f"The solver reaches {result.point} in {result.n_iterations} trials.")
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(9.5, 7.3))
                try:
                    _draw(figure, trial, cauchy, newton)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "trust_region_dogleg.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect a dogleg step on a quadratic.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
