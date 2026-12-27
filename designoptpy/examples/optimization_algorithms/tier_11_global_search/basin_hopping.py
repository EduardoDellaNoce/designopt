# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how basin hopping can accept a higher minimum and keep the lower one.

The cost function has two wells. Its minima lie at x = -4 and x = 4.
A local descent on either side of the peak at zero leads to that side's
minimum. The dashed stairs show these ideal minimum values. The peak itself
is stationary and belongs to neither stair.

One random step moves the start of the local solve into the right well.
The Metropolis test compares the two minima. For an increase d and positive
temperature T, it accepts when a uniform draw falls below exp(-d / T).
The figure follows the first hop. It uses the recorded probability and replays the seeded draw.
The accepted endpoint becomes the current design. The solver returns the
best endpoint seen before its hop limit. It gives no global certificate.
See :mod:`designoptpy.point.methods.basin_hopping` for the algorithm.

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip the run folder.

Follow the remaining hops. When does the current point return to the left well?

Inspect the local path and the returned design in Python from ``designoptpy``::

    from examples.optimization_algorithms.tier_11_global_search import (
        basin_hopping as lesson,
    )
    result = lesson.run(results_folder=None, keep_figures=True)
    print(result.local_runs[1].result.point_history)
    print(result.history[0].point, result.point)
"""

from __future__ import annotations

import argparse
import math
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path as Curve
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.style import GOOD_COLOR, darker_color
from designoptpy.point import (
    BasinHoppingOptions,
    BasinHoppingResult,
    OptimizationProblem,
    basin_hopping,
)


def _objective(points: FloatArray) -> FloatArray:
    """Join two quartic wells with different depths at the same peak."""
    x = points[:, 0]
    floor = np.where(x < 0, 0.0, 1.0)
    return floor + (3 - floor) * ((x / 4) ** 2 - 1) ** 2


def _draw(figure: Figure, result: BasinHoppingResult, draw: float) -> None:
    """Trace the perturbation, local solve and comparison of the two minima."""
    hop = result.history[0]
    local = result.local_runs[1].result
    left, right = result.point[0], hop.point[0]
    low, high = result.objective_value, hop.objective_value
    trial, value = local.initial_point[0], local.initial_objective_value
    blue, purple, ink = "#23588b", "#91245f", "#12283d"
    green = darker_color(GOOD_COLOR)
    halo = [withStroke(linewidth=4, foreground="white")]

    axes = figure.subplots()
    axes.set_title("Basin hopping can accept a higher minimum", fontsize=19, pad=40, color=ink)
    axes.text(
        0.5,
        1.035,
        "The dashed stairs show the cost after local minimization on each side of the peak.",
        transform=axes.transAxes,
        ha="center",
        fontsize=13,
        color="#354861",
    )
    axes.set(
        xlim=(-5.8, 5.8),
        ylim=(-0.6, 4.25),
        xlabel="Design $x$",
        ylabel="Cost",
        xticks=range(-5, 6),
        yticks=range(4),
    )
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)

    x = np.linspace(-5.5, 5.5, 551)
    axes.plot(x, _objective(x[:, None]), color="#74849a", linewidth=2.5)
    axes.annotate(
        "Cost $f(x)$",
        xy=(-5.45, _objective(np.array([[-5.45]]))[0]),
        xytext=(-5.6, 2.9),
        arrowprops={"arrowstyle": "-", "color": "#74849a"},
        color="#435770",
        va="center",
    )
    axes.plot([-5.5, 0, 0, 5.5], [low, low, high, high], "--", color=blue, lw=2.4)
    axes.plot([0, 0], [low, high], "o", ms=7, mfc="white", mec=blue, mew=1.6)

    # The arrow connects the two observations. Its arc is only a guide.
    path = Curve(
        [(left, low), (-3.7, 4.6), (0.25, 4.6), (trial - 0.06, value + 0.11)],
        [Curve.MOVETO, Curve.CURVE4, Curve.CURVE4, Curve.CURVE4],
    )
    axes.add_patch(
        FancyArrowPatch(
            path=path,
            arrowstyle="-|>",
            color=purple,
            mutation_scale=21,
            linestyle=(0, (6, 4)),
            linewidth=1.8,
            alpha=0.8,
        )
    )
    axes.text(-0.9, 3.97, "Random step", ha="center", color=purple, path_effects=halo)
    axes.plot(trial, value, "s", ms=10, mfc="white", mec=purple, mew=2, zorder=5)
    axes.annotate(
        f"Trial before minimization\n$x={trial:.2f}$,  $f={value:.2f}$",
        xy=(trial, value),
        xytext=(2.25, 3.27),
        arrowprops={"arrowstyle": "-", "color": purple, "shrinkB": 7},
        color=purple,
        linespacing=1.4,
        va="center",
    )
    # Keep the whole path. Near the minimum the last few markers would overlap.
    steps = local.point_history[:, 0]
    costs = local.objective_history
    axes.plot(steps, costs, "o-", markevery=[1, 2], color=green, lw=2, ms=5)
    axes.plot(steps[3], costs[3], "o", ms=6, color=green, mec="white", mew=1, zorder=5)
    axes.annotate(
        "",
        xy=(0.4 * steps[1] + 0.6 * steps[2], 0.4 * costs[1] + 0.6 * costs[2]),
        xytext=(steps[1], costs[1]),
        arrowprops={
            "arrowstyle": "-|>",
            "color": green,
            "lw": 2,
            "mutation_scale": 18,
            "shrinkB": 0,
        },
    )
    axes.annotate(
        "Local solve",
        xy=(steps[1], costs[1]),
        xytext=(3.0, 2.15),
        arrowprops={"arrowstyle": "-", "color": green, "shrinkB": 4},
        va="center",
        color=green,
    )
    axes.plot(left, low, "D", color=blue, ms=12, mec="white", mew=1.5, zorder=6)
    axes.plot(right, high, "o", color=green, ms=11, mec="white", mew=1.5, zorder=6)
    axes.text(
        left,
        low - 0.22,
        f"Start and best at $x={left:.0f}$,  $f={low:.0f}$",
        color=blue,
        ha="center",
        va="top",
    )
    axes.text(
        right,
        high - 0.22,
        f"Accepted at $x={right:.0f}$,  $f={high:.0f}$",
        color=green,
        ha="center",
        va="top",
    )
    axes.text(-0.22, 0.5, rf"$\Delta f = {high - low:.0f}$", color=blue, ha="right", va="center")
    axes.text(
        0.5,
        -0.16,
        rf"At $T=1$, the draw ${draw:.3f}$ is below the acceptance probability "
        rf"$e^{{-\Delta f/T}}={hop.acceptance_probability:.3f}$.",
        ha="center",
        transform=axes.transAxes,
        fontsize=14,
        color=ink,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> BasinHoppingResult:
    """Follow an uphill hop and compare the current and best minima.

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
    BasinHoppingResult
        Complete run with the recorded search history.

    Raises
    ------
    ArithmeticError
        A recorded decision or the returned cost disagrees with the calculation.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("basin_hopping", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(_objective, [-4.0], [-5.5], [5.5])
        options = BasinHoppingOptions(max_iterations=12, step_size=8.0, temperature=1.0, rng=17)
        result = basin_hopping(problem, options=options)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                folder,
                show_figures=show_figures,
                keep_figures=keep_figures,
                save_gifs=save_gifs,
                animate=animate,
            )
        else:
            explain_steps(result, make_figure=False)
        return result


def explain_steps(result: BasinHoppingResult, *, make_figure: bool) -> Figure | None:
    """Trace the decisions and check the recorded result."""
    first, second = result.local_runs[:2]
    hop = result.history[0]
    if not (
        first.result.converged
        and second.result.converged
        and len(second.result.history) >= 3
        and second.result.point_history[2, 0] < hop.point[0] < second.result.point_history[3, 0]
        and np.allclose([first.result.point[0], second.result.point[0]], [-4, 4])
        and np.allclose([result.initial_objective_value, hop.trial_objective_value], [0, 1])
        and np.allclose(hop.point, second.result.point)
        and result.best_run is first
        and np.allclose(result.point, first.result.point)
    ):
        raise ArithmeticError("The hop must end on the right and keep the left minimum as best.")

    # Replay the perturbation first to check the position of the acceptance draw.
    replay = np.random.default_rng(17)
    trial = result.initial_point + 8.0 * replay.uniform(-1.0, 1.0, 1)
    draw = replay.random()
    increase = hop.trial_objective_value - result.initial_objective_value
    if not (
        np.allclose(trial, second.start)
        and 0 < second.start[0] < hop.point[0]
        and math.isclose(hop.acceptance_probability, math.exp(-increase / 1.0))
        and draw < hop.acceptance_probability
        and hop.accepted
    ):
        raise ArithmeticError("The replayed trial and draw must explain the accepted hop.")
    print(f"Trial at x = {trial[0]:.2f}, cost {second.result.initial_objective_value:.2f}.")
    print(f"Local minimum at x = {hop.point[0]:.2f}, cost {hop.objective_value:.2f}.")
    print(f"Draw {draw:.3f} < acceptance probability {hop.acceptance_probability:.3f}.")
    print(f"Best remains at x = {result.point[0]:.2f}, cost {result.objective_value:.2f}.")
    target = np.array([-4.0])
    cost = _objective(result.point[None, :])[0]
    if not (result.feasible and np.isclose(cost, result.objective_value, rtol=1e-12, atol=1e-14)):
        raise ArithmeticError("The returned design must be feasible and reproduce its cost.")
    print(f"Best observed design {result.point}, cost {cost:.6g}.")
    print(f"Known minimizer {target}, distance {np.linalg.norm(target - result.point):.4g}.")
    print("Known minimum 0. The search gives no global certificate.")
    print(
        f"{result.status.value}, {result.n_iterations} iterations, "
        f"{result.counts.objective} objective evaluations."
    )
    if make_figure:
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(10.5, 7.0))
            _draw(figure, result, draw)
            return figure
    return None


def plot_run(
    result: BasinHoppingResult,
    folder: Path | None,
    *,
    show_figures: bool,
    keep_figures: bool,
    save_gifs: bool,
    animate: bool,
) -> None:
    """Draw the recorded run and its decision figures."""
    from designoptpy.point import plotting as plots

    with plots.plot_session(
        folder, show=show_figures, keep=keep_figures, save_gifs=save_gifs
    ) as record:
        decision = explain_steps(result, make_figure=True)
        assert decision is not None
        record("basin_hopping", decision)
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(
                result, algorithm="Basin hopping", animate=animate
            ),
        )
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)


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
