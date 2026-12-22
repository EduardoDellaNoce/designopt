# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why spectral projected gradient can accept a higher objective.

Run ``python examples/simple_examples/spectral_projected_gradient.py`` from ``designoptpy``.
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

The script saves the console output and figure in
``RESULTS/spectral_projected_gradient/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the accepted values in a Python session started in ``designoptpy``::

    from examples.simple_examples.spectral_projected_gradient import run
    results = run(results_folder=None, keep_figures=True)
    for memory, result in results.items():
        print(memory, [step.objective_value for step in result.history[:3]])
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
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


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> dict[int, GradientOptimizationResult]:
    """Compare one-value and two-value windows on a bounded quadratic.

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
    dict[int, GradientOptimizationResult]
        Complete solver results keyed by window length.

    Raises
    ------
    ArithmeticError
        A run misses the minimum or the comparison fails to show the temporary rise.
    """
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
        result = results[memory]
        if not result.success or not np.allclose(result.point, 0.0) or len(result.history) < 3:
            raise ArithmeticError("Both runs must reach the minimum after at least three steps.")

    half = results[1].history[1]
    first, full, following = results[2].history[:3]
    assert isinstance(half, SpectralProjectedGradientIteration)
    assert isinstance(full, SpectralProjectedGradientIteration)
    if not (
        np.array_equal(half.starting_point, full.starting_point)
        and np.array_equal(half.search_direction, full.search_direction)
        and full.point[1] == problem.bounds.upper[1]
        and half.step_size == 0.5
        and full.step_size == 1.0
        and half.objective_value < first.objective_value < full.objective_value
        and following.objective_value < first.objective_value
    ):
        raise ArithmeticError("The second steps do not show the expected temporary rise.")

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("spectral_projected_gradient", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(
            f"Step 1 reduces the objective from {results[2].initial_objective_value:g} "
            f"to {first.objective_value:g}."
        )
        print(
            f"Step 2 uses spectral scale {full.spectral_step:.4f} "
            f"and projected direction {full.search_direction}."
        )
        for memory, step in ((1, half), (2, full)):
            slope = float(step.gradient @ step.search_direction)
            limit = step.reference_value + _DECREASE_FRACTION * slope
            print(
                f"Window {memory} gives a full-step limit of {limit:.2f}. "
                f"The solver accepts t = {step.step_size:g} with value {step.objective_value:.2f}."
            )
        print(f"With two values, the objective falls to {following.objective_value:.2f} on step 3.")
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(10.0, 6.2))
                try:
                    _draw(figure, half, full)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "spectral_projected_gradient.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare spectral projected gradient windows.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
