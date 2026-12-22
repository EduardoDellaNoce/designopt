# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why implicit filtering halves the spacing between samples.

Run ``python examples/simple_examples/implicit_filtering.py`` from ``designoptpy``.
The objective combines a quadratic trend with a sine wave. Each stencil samples
one point a distance h to each side of the center on this unit interval.
The line through the samples gives the central difference slope.
The solver compares each sample with the center.

The wide stencil spans three full waves. Its samples have equal heights, both
above the center. This stencil failure makes the solver halve the step.
The narrower stencil estimates a negative slope. Its right sample gives a
lower value than either line search trial and becomes the new center.

The curve shows values between samples for context. The first two stencils miss
the deeper trough just left of the center. Even a failure at the minimum scale
cannot certify a global minimum. See :mod:`designoptpy.point.methods.implicit_filtering`.

The script saves the console output and figure in ``RESULTS/implicit_filtering/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Compare the slopes and the next stencil in a Python session started in ``designoptpy``::

    from examples.simple_examples.implicit_filtering import run
    result = run(results_folder=None, keep_figures=True)
    wide, narrow, following = result.history[:3]
    print(wide.gradient, narrow.gradient)
    print(following.starting_point, following.scale, following.stencil_failure)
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


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ConstrainedOptimizationResult:
    """Solve the rippled quadratic and compare the first two stencils.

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
    ConstrainedOptimizationResult
        Complete solver history with the samples of each stencil.

    Raises
    ------
    ArithmeticError
        The run misses the illustrated scale change or the final stencil failure.
    """
    problem = OptimizationProblem.from_bounds(_objective, [0.5], [0.0], [1.0])
    options = ImplicitFilteringOptions(initial_scale=0.3, retain_stencil=True)
    result = implicit_filtering(problem, options=options)
    if not result.success or len(result.history) < 2:
        raise ArithmeticError("The solve did not reach a stencil failure at the minimum scale.")
    wide, narrow = result.history[:2]
    assert isinstance(wide, ImplicitFilteringIteration)
    assert isinstance(narrow, ImplicitFilteringIteration)
    assert wide.stencil_objectives is not None and narrow.stencil_points is not None
    if not (
        wide.stencil_failure
        and np.all(wide.stencil_objectives > wide.objective_value)
        and narrow.scale == wide.scale / 2
        and np.array_equal(narrow.starting_point, wide.point)
        and np.array_equal(narrow.point, narrow.stencil_points[1])
        and narrow.objective_value < wide.objective_value
    ):
        raise ArithmeticError("The narrower stencil must improve the center at its right sample.")

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("implicit_filtering", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(f"The center at x = {wide.point[0]:g} has value {wide.objective_value:g}.")
        print(f"Both samples at h = {wide.scale:g} are higher. The solver halves the step.")
        print(
            f"At h = {narrow.scale:g}, the solver accepts x = {narrow.point[0]:g} "
            f"with value {narrow.objective_value:.4f}."
        )
        print(
            f"At h = {options.minimum_scale:g}, neither sample improves x = {result.point[0]:.6f}."
        )
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(10.2, 6.4))
                try:
                    _draw(figure, wide, narrow)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "implicit_filtering.png")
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
    parser = argparse.ArgumentParser(description="Compare two implicit filtering stencils.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
