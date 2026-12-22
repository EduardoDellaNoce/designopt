# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why the first bound need not end a dogbox step.

Run ``python examples/simple_examples/dogbox.py`` from ``designoptpy``.
The residuals are x_1 - 2 and 2 x_1 + 4 x_2 - 4. Their half sum of squares is a
coupled quadratic. Its linearized residual model is exact.

From the origin the negative gradient points up and right. The upper bound
on x_2 cuts this ray before its minimum, the Cauchy point. The path can still
turn toward the Gauss-Newton point (2, 0). That leg moves back inside the
feasible box until the trust radius limits x_1. Only the endpoint needs a
residual evaluation. The bend comes from the model in the first record.

The script saves the figure and console output in ``RESULTS/dogbox/<timestamp>``.
Use ``--no-save`` to skip recording and ``--no-show`` to suppress the window.

Inspect the accepted step in a Python session started in ``designoptpy``::

    from examples.simple_examples.dogbox import run
    result = run(results_folder=None, keep_figures=True)
    first = result.history[0]
    print(first.trial_point, first.agreement_ratio, first.next_trust_radius)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import GOOD_COLOR, TOL_BRIGHT
from designoptpy.point import (
    Bounds,
    DogboxIteration,
    DogboxOptions,
    LeastSquaresProblem,
    LeastSquaresResult,
    dogbox,
)


def _coordinates(point: FloatArray) -> str:
    """Round away floating-point noise in the displayed coordinates."""
    return f"({point[0]:z.2f}, {point[1]:z.2f})"


def _draw(
    figure: Figure, trial: DogboxIteration, bounds: Bounds, bend: FloatArray, target: FloatArray
) -> None:
    """Show the two boxes, their intersection and the first trial on equal scales."""
    axes = figure.subplots()
    axes.set_title("Dogbox can turn at a bound and keep going", fontsize=18, pad=36)
    axes.text(
        0.5,
        1.035,
        "Gray contours show the cost. Dogbox tests only the endpoint of the two legs.",
        transform=axes.transAxes,
        ha="center",
        color="#354861",
    )
    axes.set_aspect("equal")
    axes.set(xlim=(-1.6, 2.65), ylim=(-1.55, 1.7), xlabel=r"$x_1$", ylabel=r"$x_2$")
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)

    start, end = trial.starting_point, trial.trial_point
    radius = trial.trust_radius
    lower = np.maximum(bounds.lower, start - radius)
    upper = np.minimum(bounds.upper, start + radius)
    blue, purple, ink = TOL_BRIGHT["blue"], TOL_BRIGHT["purple"], "#12283d"
    axes.add_patch(Rectangle((lower[0], lower[1]), *(upper - lower), facecolor="#dcecf8", zorder=0))
    # The affine residual model gives the cost contours everywhere in the plot.
    x, y = np.meshgrid(np.linspace(*axes.get_xlim(), 300), np.linspace(*axes.get_ylim(), 250))
    points = np.column_stack((x.ravel(), y.ravel()))
    residuals = trial.residuals + (points - start) @ trial.jacobian.T
    cost = 0.5 * np.sum(residuals**2, axis=1).reshape(x.shape)
    axes.contour(
        x, y, cost, levels=[0.1, 0.5, 1.5, 4, 10, 20, 35, 55], colors="#abbacd", linewidths=1
    )
    for corner, size, color, style in (
        (start - radius, np.full(2, 2 * radius), blue, "-"),
        (bounds.lower, bounds.width, GOOD_COLOR, "--"),
    ):
        axes.add_patch(
            Rectangle(
                (corner[0], corner[1]),
                size[0],
                size[1],
                fill=False,
                edgecolor=color,
                linestyle=style,
                linewidth=2.3,
                zorder=2,
            )
        )
    halo = [withStroke(linewidth=4, foreground="white")]
    axes.text(
        0,
        1.48,
        f"Trust box (radius {radius:g})",
        ha="center",
        color=blue,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
    )
    axes.text(1.95, -1.04, "Feasible box", ha="center", color=GOOD_COLOR, path_effects=halo)
    axes.text(0.35, -0.62, "Allowed steps", ha="center", color=ink, path_effects=halo)
    axes.text(
        0.10,
        0.32,
        "Negative gradient\ndirection",
        ha="right",
        color=purple,
        linespacing=1.3,
        path_effects=halo,
    )

    axes.plot(*np.column_stack((end, target)), "--", color="#526174", linewidth=2)
    for a, b in ((start, bend), (bend, end)):
        axes.annotate(
            "",
            xy=(b[0], b[1]),
            xytext=(a[0], a[1]),
            arrowprops={
                "arrowstyle": "-" if b is bend else "-|>",
                "color": purple,
                "lw": 3,
                "shrinkB": 4,
            },
        )
    for point, label, marker, color, offset in (
        (start, "Start", "o", ink, (0, -12)),
        (bend, "Turn at the upper bound", "o", purple, (0, 12)),
        (end, "Accepted at trust limit", "D", "#146338", (-75, -16)),
        (target, "Gauss-Newton point", "X", ink, (-12, -22)),
    ):
        axes.plot(
            *point,
            marker=marker,
            markersize=10,
            color=color,
            markerfacecolor="white" if point is bend else color,
            markeredgecolor=color if point is bend else "white",
            markeredgewidth=1.6,
            zorder=4,
        )
        model = trial.residuals + trial.jacobian @ (point - start)
        axes.annotate(
            f"{label}\nCost {0.5 * (model @ model):.2f}",
            xy=(point[0], point[1]),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="bottom" if offset[1] > 0 else "top",
            color=color,
            linespacing=1.3,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0}
            if point is bend or point is target
            else None,
            path_effects=halo,
        )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> LeastSquaresResult:
    """Solve a bounded least-squares problem and illustrate its first dogbox step.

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
        Full solver result with the accepted trials.

    Raises
    ------
    ArithmeticError
        The first step misses the expected faces or the solver misses the minimum.
    """
    matrix = np.array([[1.0, 0.0], [2.0, 4.0]])
    bounds = Bounds(np.array([-0.7, -0.85]), np.array([2.4, 0.64]))
    problem = LeastSquaresProblem(
        lambda points: points @ matrix.T - np.array([2.0, 4.0]),
        np.zeros(2),
        jacobian=lambda point: matrix,
        bounds=bounds,
    )
    result = dogbox(problem, options=DogboxOptions(initial_radius=1.4))
    trial = result.history[0]
    assert isinstance(trial, DogboxIteration)
    # From the origin, the first leg follows d until the first face or the ray minimum.
    direction = -trial.gradient
    change = trial.jacobian @ direction
    minimum = (direction @ direction) / (change @ change)
    face = bounds.upper[1] / direction[1]
    bend = face * direction
    target = np.linalg.solve(trial.jacobian, -trial.residuals)
    # On the second leg the trust limit for x_1 gives an independent endpoint check.
    fraction = (trial.trust_radius - bend[0]) / (target[0] - bend[0])
    if not (
        trial.step_accepted
        and face < minimum
        and 0 < fraction < 1
        and np.allclose(trial.trial_point, bend + fraction * (target - bend))
    ):
        raise ArithmeticError("The first step must turn at the x_2 bound and end at the x_1 limit.")
    if not result.success or not np.allclose(result.point, target):
        raise ArithmeticError("Dogbox did not reach the quadratic minimum.")

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("dogbox", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(f"The upper bound on x_2 cuts the first leg at {_coordinates(bend)}.")
        print(f"The next leg covers {fraction:.1%} of the way to {_coordinates(target)}.")
        print(
            f"Dogbox accepts {_coordinates(trial.trial_point)}. "
            f"The cost falls by {trial.actual_reduction:.4f}."
        )
        print(f"The solver reaches {_coordinates(result.point)} in {result.n_iterations} trials.")
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(10, 8))
                try:
                    _draw(figure, trial, bounds, bend, target)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "dogbox.png")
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
    parser = argparse.ArgumentParser(description="Follow a dogbox step between two box faces.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
