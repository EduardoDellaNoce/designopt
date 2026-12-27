# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why an upper bound on one coefficient changes the fit of another.

Run ``python examples/simple_examples/linear_least_squares.py`` from ``designoptpy``.
Two measurements suggest that the sum of two coefficients is 5 and the first is 4.
Nonnegative least squares (NNLS) fits both exactly. Now limit the first coefficient
to 2. What happens to the second?

Clipping the NNLS fit leaves a shortfall in both measurements. The second coefficient
can still restore the sum. Bounded-variable least squares (BVLS) first reaches the
upper bound on the first coefficient. It then fits the second along that boundary.
The hollow square compares clipping with the refit. It is not a recorded iterate.

The negative gradient ``w = A.T @ (b - A @ x)`` points toward the steepest decrease.
At the bounded fit it points straight out of the box. Increasing the first coefficient
is forbidden. Changing the second gives no first-order decrease. These signs certify
a minimum for this convex cost. See :mod:`designoptpy.point.methods.linear_least_squares`.

The script saves console output and a figure in ``RESULTS/linear_least_squares/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect both paths in a Python session started in ``designoptpy``::

    from examples.simple_examples.linear_least_squares import run
    nnls, bvls = run(results_folder=None, keep_figures=True)
    print(nnls.point_history, bvls.point_history)
    print(bvls.final_residuals, bvls.kkt_violation)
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
from designoptpy.core.plotting.style import TOL_BRIGHT, darker_color
from designoptpy.point import (
    LinearLeastSquaresResult,
    bounded_least_squares,
    nonnegative_least_squares,
)


def _draw(
    figure: Figure,
    nnls: LinearLeastSquaresResult,
    bvls: LinearLeastSquaresResult,
    clipped: FloatArray,
    clipped_cost: float,
    w: FloatArray,
) -> None:
    """Compare the two fits and draw the negative gradient at the bounded fit."""
    axes = figure.subplots()
    blue, purple = TOL_BRIGHT["blue"], TOL_BRIGHT["purple"]
    ink, gray = "#12283d", "#526174"
    halo = [withStroke(linewidth=4, foreground="white")]
    axes.set_title(
        rf"Limiting $x_1$ moves the best $x_2$ from {nnls.point[1]:g} to {bvls.point[1]:g}",
        fontsize=19,
        pad=40,
    )
    axes.text(
        0.5,
        1.035,
        r"Gray contours show the cost $[(x_1 + x_2 - 5)^2 + (x_1 - 4)^2] / 2$",
        transform=axes.transAxes,
        ha="center",
        fontsize=14,
        color=ink,
    )
    axes.set_aspect("equal")
    axes.set(xlim=(0, 6), ylim=(0, 4))
    axes.set_xlabel(r"First coefficient $x_1$")
    axes.set_ylabel(r"Second coefficient $x_2$")
    axes.set_yticks(range(5))
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.tick_params(axis="x", pad=10)
    axes.grid(False)

    limit = bvls.model.bounds.upper[0]
    axes.axvspan(0, limit, color="#eaf3fb", zorder=0)
    axes.axvline(limit, color="#8094a6", linewidth=4.8, zorder=2.5)
    axes.text(
        limit - 0.15,
        3.75,
        rf"New limit  $x_1 \leq {limit:g}$",
        color=darker_color(blue),
        ha="right",
        path_effects=halo,
    )
    x, y = np.meshgrid(np.linspace(0, 6, 361), np.linspace(0, 4, 241))
    costs = bvls.model.objective(np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
    axes.contour(
        x, y, costs, levels=[0.1, 0.5, 1, 2, 4, 6, 9, 13, 17], colors="#b5bfcc", linewidths=1
    )

    # The dashed comparison projects the old solution onto the new box.
    axes.plot(*np.column_stack((nnls.point, clipped)), "--", color=gray, linewidth=1.7)
    axes.text(3, 1.12, r"Clip $x_1$", ha="center", color=gray, path_effects=halo)
    first = bvls.history[0].point
    axes.plot(*first, "o", color=ink, markersize=9, clip_on=False, zorder=4)
    axes.text(
        2.12,
        0.08,
        f"First bounded step, cost {bvls.history[0].objective_value:.2f}",
        color=ink,
        path_effects=halo,
    )
    axes.text(0.95, 1.95, "Allowed region", color=ink, ha="center", path_effects=halo)
    axes.annotate(
        "",
        xy=tuple(bvls.point),
        xytext=tuple(first),
        arrowprops={
            "arrowstyle": "-|>",
            "color": blue,
            "lw": 2.5,
            "mutation_scale": 17,
            "shrinkB": 6,
        },
    )
    axes.text(2.12, 1.95, r"Refit $x_2$", color=darker_color(blue), path_effects=halo)
    for point, label, cost, marker, color, offset in (
        (nnls.point, "Fit before the limit", nnls.objective_value, "o", ink, 12),
        (clipped, "Clipping alone", clipped_cost, "s", gray, -12),
        (bvls.point, "Bounded fit", bvls.objective_value, "D", darker_color(blue), -12),
    ):
        axes.plot(
            *point,
            marker=marker,
            ms=10,
            mfc="white" if marker == "s" else color,
            mec=color if marker == "s" else "white",
            mew=2,
            zorder=5,
        )
        axes.annotate(
            f"{label}\n$({point[0]:g}, {point[1]:g})$   cost {cost:.2f}",
            xy=(point[0], point[1]),
            xytext=(offset, 0),
            textcoords="offset points",
            ha="left" if offset > 0 else "right",
            va="center",
            linespacing=1.5,
            color=color,
            path_effects=halo,
        )

    tip = bvls.point + w
    axes.annotate(
        "",
        xy=tuple(tip),
        xytext=tuple(bvls.point),
        arrowprops={"arrowstyle": "-|>", "color": purple, "lw": 3, "shrinkA": 6},
    )
    axes.text(3, 3.16, r"Negative gradient $w$", color=purple, ha="center", path_effects=halo)
    axes.text(
        tip[0] + 0.08,
        tip[1],
        rf"$w_1 = {w[0]:+g}$ points out of the allowed region"
        "\n"
        rf"$w_2 = {w[1]:zg}$ on the free axis",
        va="center",
        linespacing=1.6,
        color=darker_color(purple),
        path_effects=halo,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> tuple[LinearLeastSquaresResult, LinearLeastSquaresResult]:
    """Fit the same measurements with and without the upper bound.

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
    tuple[LinearLeastSquaresResult, LinearLeastSquaresResult]
        Nonnegative fit followed by the fit with the added upper bound.

    Raises
    ------
    ArithmeticError
        A fit fails the optimality test or misses the expected bound and gradient signs.
    """
    matrix = np.array([[1.0, 1.0], [1.0, 0.0]])
    targets = np.array([5.0, 4.0])
    nnls = nonnegative_least_squares(matrix, targets)
    bvls = bounded_least_squares(matrix, targets, [0.0, 0.0], [2.0, np.inf])
    if not (nnls.success and bvls.success):
        raise ArithmeticError("Both fits must pass their optimality checks.")

    clipped = bvls.model.bounds.clip(nnls.point)[0]
    clipped_cost = float(bvls.model.objective(clipped)[0])
    w = -(matrix.T @ bvls.final_residuals)
    if not (
        np.allclose(nnls.point, [4.0, 1.0])
        and np.allclose(bvls.history[0].point, [2.0, 0.0])
        and np.allclose(bvls.point, [2.0, 3.0])
        and bvls.objective_value < clipped_cost
        and w[0] > 0
        and np.isclose(w[1], 0)
    ):
        raise ArithmeticError("Expected the bounded fit to improve on clipping along the limit.")

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("linear_least_squares", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(f"The nonnegative fit {nnls.point} has cost {nnls.objective_value:g}.")
        print(f"Clipping alone gives {clipped} with cost {clipped_cost:g}.")
        print(f"Refitting gives {bvls.point} with cost {bvls.objective_value:g}.")
        print(f"The upper bound blocks the decrease along x1 (w1 = {w[0]:+g}).")
        print(f"The free coefficient x2 has zero slope (w2 = {w[1]:zg}).")
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(10.5, 8.2))
                try:
                    _draw(figure, nnls, bvls, clipped, clipped_cost, w)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "linear_least_squares.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return nnls, bvls


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare clipping with a bounded refit.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
