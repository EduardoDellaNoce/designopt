# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why an upper bound on one coefficient changes the fit of another.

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

Compare the hollow square in decision.png with run().history[0].point.
Which point did the solver visit on its way to (2, 3)?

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

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting.style import TOL_BRIGHT, darker_color
from designoptpy.point import (
    LinearLeastSquaresResult,
    bounded_least_squares,
)


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> LinearLeastSquaresResult:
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
    LinearLeastSquaresResult
        Fit with the upper limit on the first coefficient.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("bounded_least_squares", results_folder=Path(results_folder))
    ) as archive:
        matrix = np.array([[1.0, 1.0], [1.0, 0.0]])
        targets = np.array([5.0, 4.0])
        upper = np.array([2.0, np.inf])
        result = bounded_least_squares(matrix, targets, [0.0, 0.0], upper)
        explain_steps(matrix, targets, upper, result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(
    matrix: FloatArray, targets: FloatArray, upper: FloatArray, result: LinearLeastSquaresResult
) -> None:
    """Trace the decisions and check the recorded result."""
    unconstrained = np.linalg.solve(matrix, targets)
    clipped = np.minimum(unconstrained, upper)
    error = matrix @ clipped - targets
    print("Exact fit", unconstrained, "After clipping", clipped, "Cost", error @ error / 2)
    first = result.history[0]
    print("First bounded step", first.point)
    # Only the sum depends on the free coefficient.
    target = np.array([upper[0], targets[0] - upper[0]])
    residual = matrix @ result.point - targets
    print(result.status.value, result.point, "Residuals", residual, "Cost", residual @ residual / 2)
    print("Final negative gradient", -matrix.T @ residual)
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print(f"{result.counts.subproblems} free-set solves")


def plot_run(
    result: LinearLeastSquaresResult,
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

    method = "Bounded least squares"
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
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(10.5, 8.2))
            _draw(figure, result)
        record("decision", figure)


def _draw(figure: Figure, bvls: LinearLeastSquaresResult) -> None:
    """Compare clipping with refitting on the active face."""
    exact = np.linalg.solve(bvls.model.matrix, bvls.model.rhs)
    clipped = bvls.model.bounds.clip(exact)[0]
    clipped_cost = float(bvls.model.objective(clipped)[0])
    w = -(bvls.model.matrix.T @ bvls.final_residuals)
    axes = figure.subplots()
    blue, purple = TOL_BRIGHT["blue"], TOL_BRIGHT["purple"]
    ink, gray = "#12283d", "#526174"
    halo = [withStroke(linewidth=4, foreground="white")]
    axes.set_title(
        rf"Limiting $x_1$ moves the best $x_2$ from {exact[1]:g} to {bvls.point[1]:g}",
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
    axes.plot(*np.column_stack((exact, clipped)), "--", color=gray, linewidth=1.7)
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
        (exact, "Fit before the limit", 0.0, "o", ink, 12),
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
