# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how a restart changes the next step after an overshoot.

Run ``python examples/simple_examples/proximal_gradient.py`` from ``designoptpy``.
Both runs minimize ``F(x) = (x - 2)**2 / 2 + abs(x)`` from zero. The squared
term pulls x toward 2. Soft thresholding for the absolute value pulls x
toward zero. The convex objective has derivative x - 1 for positive x,
so its minimum occurs at x = 1.

The fast iterative shrinkage-thresholding algorithm (FISTA) uses momentum.
It extrapolates along the last displacement before taking a proximal step.
Here the model curvature is 12. This gives a short step of size 1/12 and
makes the effect of momentum visible. A unit step would solve this example
in one iteration.

The figure focuses on the first overshoot. Both runs accept step 13 even
though it raises F. The function restart rule then drops momentum. The next
model starts at the accepted point. Without a restart, momentum carries
the next model farther past the minimum. The paths cross again, so the
restart does not give a smaller error at every step. See
:mod:`designoptpy.point.methods.proximal_gradient` for the stopping test.

The script saves the console output and figure in ``RESULTS/proximal_gradient/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the next model in a Python session started in ``designoptpy``::

    from examples.simple_examples.proximal_gradient import run
    results = run(results_folder=None, keep_figures=True)
    for rule, result in results.items():
        step = result.history[13]
        print(rule, step.starting_point, step.model_point, step.point)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    CompositeProblem,
    ProximalGradientOptions,
    ProximalGradientResult,
    prox_l1,
    proximal_gradient,
)


def _draw(
    figure: Figure, ordinary: ProximalGradientResult, restarted: ProximalGradientResult
) -> None:
    """Compare the accepted coordinates around the first restart."""
    axes = figure.subplots()
    ink = "#21364d"
    purple = TOL_BRIGHT["purple"]
    blue = TOL_BRIGHT["blue"]
    axes.set_title("After the restart, step 14 moves back toward the minimum", fontsize=18, pad=40)
    axes.text(
        0.5,
        1.035,
        r"Both accelerated proximal gradient runs minimize "
        r"$F(x) = (x-2)^2 / 2 + |x|$ from $x=0$ with step size $1/12$.",
        transform=axes.transAxes,
        ha="center",
        color="#354861",
        fontsize=13,
    )
    axes.set(
        xlabel="Step",
        ylabel=r"Accepted coordinate $x$",
        xlim=(10.6, 25.4),
        xticks=np.arange(11, 26),
        ylim=(0.944, 1.087),
        yticks=np.arange(0.96, 1.09, 0.02),
    )
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)
    axes.grid(axis="y", color="#e0e5eb", linewidth=0.8, alpha=1.0)
    axes.axhline(1.0, color="#708194", linewidth=1.5)
    axes.text(14.5, 0.997, r"Exact minimum at $x = 1$", color=ink, va="top")

    steps = np.arange(13, 26)
    axes.plot(
        steps,
        ordinary.point_history[steps, 0],
        "s--",
        markevery=(1, 1),
        color=purple,
        linewidth=2.2,
        markerfacecolor="white",
        markersize=6,
        markeredgewidth=1.7,
    )
    axes.plot(
        steps,
        restarted.point_history[steps, 0],
        "o-",
        markevery=(1, 1),
        color=blue,
        linewidth=2.5,
        markersize=7,
        markeredgecolor="white",
    )
    axes.text(16, 1.074, "Momentum continues", color=purple, fontsize=14, ha="center")
    axes.text(17, 1.029, "Restart drops momentum", color=blue, fontsize=14, ha="center")
    axes.plot(
        [11, 12, 13],
        ordinary.point_history[11:14, 0],
        "o-",
        color=ink,
        linewidth=2.5,
        markersize=8,
        markeredgecolor="white",
    )
    axes.annotate(
        "Step 13 raises $F$\nBoth runs keep it",
        xy=(13, ordinary.point_history[13, 0]),
        xytext=(12.2, 1.063),
        ha="center",
        color=ink,
        linespacing=1.35,
        arrowprops={"arrowstyle": "->", "color": ink, "lw": 1.5, "shrinkB": 6},
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> dict[str, ProximalGradientResult]:
    """Compare FISTA with and without a restart after an objective rise.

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
    dict[str, ProximalGradientResult]
        Complete solver results for the restart rules ``"none"`` and ``"function"``.

    Raises
    ------
    ArithmeticError
        A run misses the minimum or the paths do not show the expected restart.
    """
    problem = CompositeProblem(
        smooth=lambda x: 0.5 * (x[:, 0] - 2.0) ** 2,
        smooth_gradient=lambda x: x - 2.0,
        prox=prox_l1,
        nonsmooth_value=lambda x: np.abs(x[:, 0]),
        initial_design=np.zeros(1),
    )
    ordinary = proximal_gradient(
        problem, options=ProximalGradientOptions(initial_lipschitz=12.0, restart="none")
    )
    restarted = proximal_gradient(
        problem, options=ProximalGradientOptions(initial_lipschitz=12.0, restart="function")
    )
    results = {"none": ordinary, "function": restarted}
    for result in results.values():
        if not result.success or not np.isclose(result.point[0], 1.0):
            raise ArithmeticError("FISTA did not reach the analytic minimum at x = 1.")
        if len(result.history) < 25:
            raise ArithmeticError("The comparison needs 25 accepted steps.")

    before, overshoot, after = restarted.history[11:14]
    continued = ordinary.history[13]
    if not (
        np.array_equal(ordinary.point_history[:14], restarted.point_history[:14])
        and before.point[0] < 1.0 < after.point[0] < overshoot.point[0] < continued.point[0]
        and before.objective_value < overshoot.objective_value
        and overshoot.restarted
        and np.array_equal(after.model_point, overshoot.point)
        and continued.model_point[0] > overshoot.point[0]
        and ordinary.point_history[25, 0] < 1.0 < restarted.point_history[25, 0]
    ):
        raise ArithmeticError("The recorded paths do not show the expected overshoot and restart.")

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("proximal_gradient", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(f"Both runs accept x = {overshoot.point[0]:.5f} at step {overshoot.iteration}.")
        print(f"F rises from {before.objective_value:.6f} to {overshoot.objective_value:.6f}.")
        for rule, result in results.items():
            step = result.history[13]
            print(
                f"Step {step.iteration} with restart={rule!r} starts its model at "
                f"{step.model_point[0]:.5f} and accepts x = {step.point[0]:.5f}."
            )
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(10.3, 5.9))
                try:
                    _draw(figure, ordinary, restarted)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "proximal_gradient.png")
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
    parser = argparse.ArgumentParser(description="Inspect a FISTA restart after an overshoot.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
