# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why spectral projected gradient can accept a higher objective.

Both runs minimize ``f(x) = x_1**2 / 2 + 3 x_2**2``. Their first step reduces the
objective from 53 to 24.5. How much of the second step can each run take?

The first Barzilai-Borwein formula uses the last displacement s and gradient
change y to estimate an inverse curvature ``sigma = (s @ s) / (s @ y)``.
This scale sends the second coordinate past its upper bound. Projection clips it.
The plot follows the resulting segment from the current point to the full trial.

The Armijo test accepts a value at or below its line. Each line starts at the
largest value in its window. The one-value window starts at 24.5. The two-value
window still includes 53, so it allows a temporary rise. Both runs use a decrease
fraction of 0.1 to make the slopes visible. See
:mod:`designoptpy.point.methods.spectral_projected_gradient` for the method.

Compare decision.png with the two-value run in progress.png.
Use trial_order.png to check which fraction the solver tried first on step two.
After runs = run(), inspect the first three objective values in each
history. How long does the increase last?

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
from designoptpy.point import (
    GradientOptimizationResult,
    OptimizationProblem,
    SpectralProjectedGradientIteration,
    SpectralProjectedGradientOptions,
    spectral_projected_gradient,
)

_DECREASE_FRACTION = 0.1


def _objective(points: FloatArray) -> FloatArray:
    """Return one quadratic value per design row."""
    return 0.5 * points[:, 0] ** 2 + 3.0 * points[:, 1] ** 2


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> dict[int, GradientOptimizationResult]:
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
    dict[int, GradientOptimizationResult]
        Full runs keyed by reference window length.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("spectral_projected_gradient", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(
            objective=_objective, initial_design=[10, 1], lower=[-10, -5], upper=[10, 3]
        )
        results: dict[int, GradientOptimizationResult] = {}
        for memory in (1, 2):
            results[memory] = spectral_projected_gradient(
                problem,
                options=SpectralProjectedGradientOptions(
                    memory=memory,
                    sufficient_decrease_fraction=_DECREASE_FRACTION,
                    gradient_tolerance=1e-8,
                ),
                gradient_function=lambda scalar, x: x * [1.0, 6.0],
            )
        result = results
        explain_steps(results, problem)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(
    results: dict[int, GradientOptimizationResult], problem: OptimizationProblem
) -> None:
    """Trace the decisions and check the recorded result."""
    first, second = results[2].history[:2]
    assert isinstance(first, SpectralProjectedGradientIteration)
    assert isinstance(second, SpectralProjectedGradientIteration)
    step = first.point - first.starting_point
    change = second.gradient - first.gradient
    scale = (step @ step) / (step @ change)
    trial = first.point - scale * second.gradient
    projected = problem.bounds.clip(trial)[0]
    print("Computed scale", scale, "Recorded", second.spectral_step)
    print("Free trial", trial, "Projected", projected, "Cost", _objective(projected[None, :])[0])
    for memory, result in results.items():
        record = result.history[1]
        assert isinstance(record, SpectralProjectedGradientIteration)
        slope = second.gradient @ (projected - first.point)
        limit = record.reference_value + _DECREASE_FRACTION * slope
        print("Window", memory, "Full-step limit", limit, "Accepted fraction", record.step_size)
        print(result.status.value, result.point, "Distance to zero", np.linalg.norm(result.point))
        print("Entire path feasible", np.all(problem.bounds.contains(result.point_history)))
        print(f"{result.n_iterations} iterations, {result.counts.objective} objective evaluations")


def plot_run(
    results: dict[int, GradientOptimizationResult],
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

    method = "Spectral projected gradient, two values"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        result = results[2]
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
        directions = plots.plot_point_gradient_progress(
            result, optimization_method=method, animate=animate
        )
        record("line_search", plots.plot_point_line_search_progress(result, 1, animate=animate))
        record("trial_order", plots.plot_line_search(result, 1, optimization_method=method))
        # Keep the y-axis offset clear of the legend at the scale of the final step.
        local = directions.figure.axes[0]
        local.ticklabel_format(axis="y", style="plain", useOffset=False)
        record("directions", directions)
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(10.0, 6.2))
            half, full = results[1].history[1], result.history[1]
            assert isinstance(half, SpectralProjectedGradientIteration)
            assert isinstance(full, SpectralProjectedGradientIteration)
            _draw(figure, half, full)
        record("decision", figure)


def _draw(
    figure: Figure,
    half: SpectralProjectedGradientIteration,
    full: SpectralProjectedGradientIteration,
) -> None:
    """Compare the two Armijo limits along the same projected direction."""
    axes = figure.subplots()
    ink = "#12283d"
    blue = "#265c90"
    purple = "#992063"
    x = full.starting_point
    g = full.gradient
    direction = full.search_direction
    unbounded = x - full.spectral_step * g
    axes.set_title(
        "A two-value window accepts the full step despite a rise", fontsize=18, pad=40, color=ink
    )
    axes.text(
        0.5,
        1.035,
        rf"At step 2, the spectral scale $\sigma = {full.spectral_step:.3f}$ sends "
        rf"$x_2$ to {unbounded[1]:.2f}. Projection clips it to {full.point[1]:g}.",
        transform=axes.transAxes,
        ha="center",
        color="#354861",
        fontsize=13,
    )
    axes.set(xlim=(-0.035, 1.035), ylim=(0, 60), ylabel="Objective value")
    axes.set_xlabel(r"Fraction $t$ of the projected step")
    axes.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)
    axes.grid(axis="y", color="#dce3eb", linewidth=0.8)

    # These samples illustrate the curve. The markers come from the solver records.
    t = np.linspace(0.0, 1.0, 301)
    curve = _objective(x + t[:, None] * direction)
    change = _DECREASE_FRACTION * t * (g @ direction)
    lower = half.reference_value + change
    upper = full.reference_value + change
    axes.fill_between(t, lower, upper, color="#eaf2fc", zorder=0)
    axes.text(
        0.5, 44, "Accepted only by the two-value test", fontsize=13, ha="center", color="#354861"
    )
    axes.annotate(
        f"Previous value, $f={full.reference_value:.2f}$",
        xy=(0, full.reference_value),
        xytext=(0, 10),
        textcoords="offset points",
        fontsize=13,
        color=blue,
    )
    axes.plot(t, upper, "--", color=blue, linewidth=2)
    axes.plot(t, lower, "-.", color=purple, linewidth=2)
    axes.plot(t, curve, color=ink, linewidth=3)
    for limit, label, color in (
        (upper, "Armijo limit with two values", blue),
        (lower, "Armijo limit with one value", purple),
    ):
        axes.annotate(
            label,
            xy=(0.5, limit[len(t) // 2]),
            xytext=(0, 15),
            textcoords="offset points",
            ha="center",
            color=color,
            fontsize=13,
        )

    for fraction, value, label, marker, color, offset, align in (
        (0.0, curve[0], "Start", "o", ink, (8, 12), "left"),
        (
            half.step_size,
            half.objective_value,
            "Half step accepted with one value",
            "s",
            purple,
            (0, -21),
            "center",
        ),
        (
            full.step_size,
            full.objective_value,
            "Full step accepted with two values",
            "D",
            blue,
            (-8, 12),
            "right",
        ),
    ):
        axes.plot(
            fraction,
            value,
            marker=marker,
            markersize=11,
            color=color,
            markeredgecolor="white",
            markeredgewidth=1.5,
            zorder=4,
        )
        axes.annotate(
            f"{label}, $f={value:.2f}$",
            xy=(fraction, value),
            xytext=offset,
            textcoords="offset points",
            ha=align,
            color=color,
            fontsize=13,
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
