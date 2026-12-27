# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why the first bound need not end a dogbox step.

The residuals are x_1 - 2 and 2 x_1 + 4 x_2 - 4. Their half sum of squares is a
coupled quadratic. Its linearized residual model is exact.

From the origin the negative gradient points up and right. The upper bound
on x_2 cuts this ray before its minimum, the Cauchy point. The path can still
turn toward the Gauss-Newton point (2, 0). That leg moves back inside the
feasible box until the trust radius limits x_1. Only the endpoint needs a
residual evaluation. The bend comes from the model in the first record.

Compare decision.png with run().history[0].trial_point.
Which coordinate stops the first leg? Which stops the second?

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
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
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


def _turn(trial: DogboxIteration, bounds: Bounds) -> tuple[FloatArray, FloatArray]:
    """Find the bend and the free model minimum for the first step from zero."""
    direction = -trial.gradient
    change = trial.jacobian @ direction
    minimum = (direction @ direction) / (change @ change)
    face = bounds.upper[1] / direction[1]
    bend = min(face, minimum) * direction
    target = np.linalg.solve(trial.jacobian, -trial.residuals)
    return bend, target


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> LeastSquaresResult:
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
    LeastSquaresResult
        Full bounded fit with its rectangular trust-region trials.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("dogbox", results_folder=Path(results_folder))
    ) as archive:
        matrix = np.array([[1.0, 0.0], [2.0, 4.0]])
        bounds = Bounds(np.array([-0.7, -0.85]), np.array([2.4, 0.64]))
        problem = LeastSquaresProblem(
            lambda points: points @ matrix.T - np.array([2.0, 4.0]),
            np.zeros(2),
            jacobian=lambda point: matrix,
            bounds=bounds,
        )
        result = dogbox(problem, options=DogboxOptions(initial_radius=1.4))
        explain_steps(result, bounds, matrix)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(result: LeastSquaresResult, bounds: Bounds, matrix: FloatArray) -> None:
    """Trace the decisions and check the recorded result."""
    trial = result.history[0]
    assert isinstance(trial, DogboxIteration)
    bend, target = _turn(trial, bounds)
    fraction = (trial.trust_radius - bend[0]) / (target[0] - bend[0])
    prediction = bend + fraction * (target - bend)
    print("Bend at the upper bound", bend, "Gauss-Newton point", target)
    print("Predicted endpoint", prediction, "Recorded trial", trial.trial_point)
    error = matrix @ result.point - [2.0, 4.0]
    print(result.status.value, result.point, "Residuals", error, "Minimum cost 0")
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print(f"{result.n_iterations} trials, {result.counts.objective} residual evaluations")


def plot_run(
    result: LeastSquaresResult,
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

    method = "Dogbox"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record(
            "contour",
            plots.plot_point_optimization_contour_2d(
                result.problem.objective, result.problem.bounds
            ),
        )
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        record("gradient_norm", plots.plot_gradients(result, optimization_method=method))
        record(
            "directions",
            plots.plot_point_gradient_progress(result, optimization_method=method, animate=animate),
        )
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(10, 8))
            trial = result.history[0]
            assert isinstance(trial, DogboxIteration)
            bounds = result.problem.bounds
            bend, target = _turn(trial, bounds)
            _draw(figure, trial, bounds, bend, target)
        record("decision", figure)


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
