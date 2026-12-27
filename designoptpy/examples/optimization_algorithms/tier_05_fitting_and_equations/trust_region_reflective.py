# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why a reflected least-squares step can beat stopping at a bound.

The residuals are x + y - 1 and y - 2, with x at least -0.1.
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

Compare decision.png with the first two trials in run().history.
Check step_kind and trial_objective. Does the reflection repeat?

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
from designoptpy.core.plotting.style import GOOD_COLOR, TOL_BRIGHT
from designoptpy.point import (
    Bounds,
    LeastSquaresProblem,
    LeastSquaresResult,
    TrustRegionReflectiveIteration,
    TrustRegionReflectiveOptions,
    trust_region_reflective,
)


def _contact(
    trial: TrustRegionReflectiveIteration, bounds: Bounds
) -> tuple[FloatArray, FloatArray]:
    """Find the free model minimum and where the first ray meets the lower bound."""
    step = np.linalg.solve(trial.jacobian, -trial.residuals)
    fraction = (bounds.lower[0] - trial.starting_point[0]) / step[0]
    return trial.starting_point + step, trial.starting_point + fraction * step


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
        Full bounded fit with the type of step at each trial.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("trust_region_reflective", results_folder=Path(results_folder))
    ) as archive:
        matrix = np.array([[1.0, 1.0], [0.0, 1.0]])
        bounds = Bounds(np.array([-0.1, -np.inf]), np.full(2, np.inf))
        problem = LeastSquaresProblem(
            lambda x: x @ matrix.T - np.array([1.0, 2.0]),
            np.zeros(2),
            jacobian=lambda x: matrix,
            bounds=bounds,
        )
        fit = trust_region_reflective(
            problem, options=TrustRegionReflectiveOptions(initial_radius=3.0)
        )
        result = fit
        explain_steps(fit, bounds, problem, matrix)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(
    fit: LeastSquaresResult, bounds: Bounds, problem: LeastSquaresProblem, matrix: FloatArray
) -> None:
    """Trace the decisions and check the recorded result."""
    trial = fit.history[0]
    assert isinstance(trial, TrustRegionReflectiveIteration)
    proposal, face = _contact(trial, bounds)
    print("Free solution", proposal, "First contact", face)
    print("Cost at contact", problem.objective(face[None, :])[0])
    print("Selected", trial.step_kind, trial.trial_point, "Cost", trial.trial_objective)
    # At x = -0.1 the best y is the mean of the targets 1.1 and 2.
    target = np.array([-0.1, 1.55])
    error = matrix @ fit.point - [1.0, 2.0]
    print(fit.status.value, fit.point, "Residuals", error, "Gradient", matrix.T @ error)
    print(f"Distance to {target} = {np.linalg.norm(fit.point - target):.3g}")
    print(f"{fit.n_iterations} trials, {fit.counts.objective} residual evaluations")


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

    method = "Trust region reflective"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        record("gradient_norm", plots.plot_gradients(result, optimization_method=method))
        directions = plots.plot_point_gradient_progress(
            result, optimization_method=method, animate=animate
        )
        # Keep the y-axis offset clear of the legend at the scale of the final step.
        local = directions.figure.axes[0]
        local.ticklabel_format(axis="y", style="plain", useOffset=False)
        record("directions", directions)
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(9.5, 7.6))
            trial = result.history[0]
            assert isinstance(trial, TrustRegionReflectiveIteration)
            proposal, face = _contact(trial, result.problem.bounds)
            _draw(figure, trial, proposal, face)
        record("decision", figure)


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
