# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why implicit filtering halves the spacing between samples.

With z = x - 0.5, the cost is z^2 + 0.04 sin(10 pi z). Each stencil samples
one point a distance h to each side of the center on this unit interval.
The line through the samples gives the central difference slope.
The solver compares each sample with the center.

The wide stencil spans three full waves. Its samples have equal heights, both
above the center. This stencil failure makes the solver halve the step.
The narrower stencil estimates a negative slope. Its right sample gives a
lower value than either line search trial and becomes the new center.

On [0.6, 0.65], the derivative changes from negative to positive.
The second derivative is positive there, so bisection locates the unique local minimum.
The curve in decision.png shows values between samples. The first two stencils miss
the deeper trough just left of the center. Even a failure at the minimum scale
cannot certify a global minimum. See :mod:`designoptpy.point.methods.implicit_filtering`.

Compare the first three gradients in run().history. Why does halving
the spacing change the sign information available to the solver?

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

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting.style import GOOD_COLOR, TOL_BRIGHT
from designoptpy.point import (
    ConstrainedOptimizationResult,
    ImplicitFilteringIteration,
    ImplicitFilteringOptions,
    OptimizationProblem,
    implicit_filtering,
)


def _objective(points: FloatArray) -> FloatArray:
    """Return one rippled quadratic value per design row."""
    offset = points[:, 0] - 0.5
    return offset**2 + 0.04 * np.sin(10 * np.pi * offset)


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> ConstrainedOptimizationResult:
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
    ConstrainedOptimizationResult
        Full run with the recorded decisions.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("implicit_filtering", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(_objective, [0.5], [0.0], [1.0])
        options = ImplicitFilteringOptions(initial_scale=0.3, retain_stencil=True)
        result = implicit_filtering(problem, options=options)
        explain_steps(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(result: ConstrainedOptimizationResult) -> None:
    """Trace the decisions and check the recorded result."""
    wide, narrow = result.history[:2]
    assert isinstance(wide, ImplicitFilteringIteration)
    assert isinstance(narrow, ImplicitFilteringIteration)
    for step in (wide, narrow):
        assert step.stencil_objectives is not None
        left_value, right_value = step.stencil_objectives
        slope = (right_value - left_value) / (2 * step.scale)
        print("Spacing", step.scale, "Difference slope", slope, "Recorded", step.gradient)
        print("Sample costs", step.stencil_objectives, "New center", step.point)
    # Bisect the analytic derivative only to check the selected trough.
    left, right = 0.6, 0.65
    for _ in range(32):
        midpoint = (left + right) / 2
        offset = midpoint - 0.5
        if 2 * offset + 0.4 * np.pi * np.cos(10 * np.pi * offset) < 0:
            left = midpoint
        else:
            right = midpoint
    print(result.status.value, result.point, "Cost", result.objective_value)
    print("Local minimum near", midpoint, "Distance", abs(result.point[0] - midpoint))
    print("A lower cost at x = 0.45", _objective(np.array([[0.45]]))[0])
    print("Iterations", result.n_iterations, "Objective evaluations", result.counts.objective)


def plot_run(
    result: ConstrainedOptimizationResult,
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

    method = "Implicit filtering"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        for number, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{number}", view)
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(10.2, 6.4))
            wide, narrow = result.history[:2]
            assert isinstance(wide, ImplicitFilteringIteration)
            assert isinstance(narrow, ImplicitFilteringIteration)
            _draw(figure, wide, narrow)
        record("decision", figure)


def _draw(
    figure: Figure, wide: ImplicitFilteringIteration, narrow: ImplicitFilteringIteration
) -> None:
    """Connect the two observed samples of each stencil to show its estimated slope."""
    axes = figure.subplots()
    axes.set_title("Halving the stencil step reveals a lower point", fontsize=18, pad=40)
    axes.text(
        0.5,
        1.035,
        r"Lines show slopes from samples at the center $\pm h$. "
        "Only the narrow stencil finds a lower value.",
        transform=axes.transAxes,
        ha="center",
        color="#354861",
    )
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)
    axes.set_xlabel(r"Design variable $x$")
    axes.set_ylabel(r"Objective $f(x)$")
    axes.set(xlim=(0.17, 0.89), ylim=(-0.055, 0.145))
    axes.set_xticks([0.2, 0.35, 0.5, 0.65, 0.8])
    axes.set_yticks([-0.03, 0, 0.03, 0.06, 0.09, 0.12])
    ink = "#12283d"
    blue, purple = TOL_BRIGHT["blue"], TOL_BRIGHT["purple"]
    x = np.linspace(*axes.get_xlim(), 901)
    curve = _objective(x[:, None])
    axes.plot(x, curve, color="#53677b", linewidth=2)
    trough = np.argmin(curve)
    axes.annotate(
        "Missed by both stencils",
        xy=(x[trough], curve[trough]),
        xytext=(0.21, -0.03),
        color="#53677b",
        arrowprops={"arrowstyle": "-", "color": "#53677b", "shrinkB": 5},
    )
    axes.axhline(wide.objective_value, color="#95a3b2", linestyle="--", linewidth=1.2)
    axes.text(0.21, wide.objective_value + 0.003, "Center value", color="#435870")
    for record, marker, color in ((wide, "o", blue), (narrow, "s", purple)):
        assert record.stencil_points is not None and record.stencil_objectives is not None
        axes.plot(
            record.stencil_points[:, 0],
            record.stencil_objectives,
            marker=marker,
            markevery=[0, 1] if record is wide else [0],
            markersize=11,
            markeredgecolor="white",
            markeredgewidth=1.5,
            linewidth=2.5,
            color=color,
            zorder=3,
        )
    axes.text(
        0.5,
        0.097,
        rf"Wide stencil   $h = {wide.scale:.2f}$",
        color=blue,
        ha="center",
        fontsize=13,
    )
    assert narrow.stencil_objectives is not None
    axes.annotate(
        rf"Narrow stencil   $h = {narrow.scale:.2f}$",
        xy=(0.45, float(np.average(narrow.stencil_objectives, weights=[2, 1]))),
        xytext=(0.40, 0.062),
        color=purple,
        fontsize=13,
        arrowprops={"arrowstyle": "-", "color": purple, "lw": 1.4},
    )
    for record, label, color, offset in (
        (wide, "Center", ink, (8, -24)),
        (narrow, "Accepted", GOOD_COLOR, (50, -9)),
    ):
        point = record.point[0], record.objective_value
        if record is narrow:
            axes.plot(
                *point,
                marker="s",
                markersize=14,
                markerfacecolor="white",
                markeredgecolor=purple,
                markeredgewidth=1.8,
                zorder=4,
            )
        axes.plot(*point, marker="D", markersize=10, color=color, markeredgecolor="white", zorder=5)
        axes.annotate(
            f"{label}\n$f = {record.objective_value:g}$",
            xy=point,
            xytext=offset,
            textcoords="offset points",
            ha="left",
            va="top",
            linespacing=1.4,
            color=color,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 1.3, "shrinkB": 8},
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
