# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how reannealing changes the chance of accepting an uphill move.

The merit ``f(x) = (x**2 - 1)**2 + (x + 1)**2 / 4`` has two valleys.
The search starts at 1.3, in the valley on the right. The deeper valley has
its minimum at -1, where both terms vanish.

Each temperature block holds one trial. Cooling multiplies the temperature
by 0.8 after each trial. When the next temperature would fall below 0.08,
the solver starts a new cycle from the best design at the initial temperature.
This restart is reannealing. The schedule allows one restart.

Trial 13 moves uphill. The figure compares its Metropolis acceptance probability
with the probability for the same increase at the preceding temperature.
Only trial 13 tested this move. The next two trials find the deeper valley.
The solver returns the best design it saw, even when later moves raise the merit.
See :mod:`designoptpy.point.methods.simulated_annealing` for the acceptance law.

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip the run folder.

Compare trials 12 and 13. Which temperature makes the same uphill move more likely?

Inspect the transition in a Python session started in ``designoptpy``::

    from examples.optimization_algorithms.tier_11_global_search import (
        simulated_annealing as lesson,
    )
    result = lesson.run(results_folder=None, keep_figures=True)
    for trial in result.history[11:15]:
        print(trial.iteration, trial.temperature, trial.acceptance_rate)
        print(trial.current_point, trial.current_objective, trial.objective_value)
"""

from __future__ import annotations

import argparse
import math
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.style import TOL_BRIGHT, darker_color
from designoptpy.point import (
    OptimizationProblem,
    OptimizationStatus,
    SimulatedAnnealingIteration,
    SimulatedAnnealingOptions,
    SimulatedAnnealingResult,
    simulated_annealing,
)


def _objective(points: FloatArray) -> FloatArray:
    """Return one merit per design in the two valleys."""
    x = points[:, 0]
    return (x**2 - 1) ** 2 + (x + 1) ** 2 / 4


def _draw(
    figure: Figure,
    trials: list[SimulatedAnnealingIteration],
    increase: float,
    cold_probability: float,
    warm_probability: float,
) -> None:
    """Align the temperature reset with the accepted move and subsequent improvement."""
    heat, merit = figure.subplots(2, 1, sharex=True, height_ratios=(1, 1.65))
    ink, gray = "#12283d", "#354861"
    blue, purple = TOL_BRIGHT["blue"], TOL_BRIGHT["purple"]
    heat.set_title("Reannealing makes an uphill move more likely", fontsize=19, pad=41, color=ink)
    heat.text(
        0.5,
        1.09,
        r"For a merit increase $\Delta f$, the Metropolis rule accepts the move "
        r"with probability $e^{-\Delta f/T}$.",
        transform=heat.transAxes,
        ha="center",
        fontsize=13,
        color=gray,
    )
    numbers = [trial.iteration for trial in trials]
    temperatures = [trial.temperature for trial in trials]
    current = [trial.current_objective for trial in trials]
    best = [trial.objective_value for trial in trials]
    before, reset = trials[11:13]
    for axes in (heat, merit):
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0)
        axes.grid(False)
        axes.axvline(reset.iteration, color="#8998a9", ls=":", lw=1.6, zorder=0)
    heat.set(xlim=(0.7, 24.3), ylim=(0, 1.15), yticks=[0, 0.5, 1], ylabel="Temperature $T$")
    heat.hlines([0, 0.5, 1], 1, 24, color="#e0e5eb", lw=0.8, zorder=0)
    heat.plot(numbers[11:13], temperatures[11:13], "--", color=ink, lw=2)
    for cycle in (slice(0, 12), slice(12, 24)):
        heat.plot(numbers[cycle], temperatures[cycle], "o-", color=ink, mec="white", ms=7, lw=2)
    heat.plot(reset.iteration, reset.temperature, "D", color=ink, ms=10, mec="white")
    heat.annotate(
        rf"If trial 13 used trial 12's $T={before.temperature:.3f}$"
        "\n"
        f"Chance of acceptance {cold_probability:.1%}",
        xy=(before.iteration, before.temperature),
        xytext=(8.5, 0.79),
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "-", "color": gray, "shrinkB": 5},
        color=gray,
        multialignment="left",
        linespacing=1.45,
        fontsize=13,
    )
    heat.annotate(
        rf"Trial 13 after the reset to $T={reset.temperature:g}$"
        "\n"
        f"Chance of acceptance {warm_probability:.1%}",
        xy=(reset.iteration, reset.temperature),
        xytext=(19.8, 0.79),
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "-", "color": ink, "shrinkB": 6},
        color=ink,
        multialignment="left",
        linespacing=1.45,
        fontsize=13,
    )
    merit.set(
        xlabel="Trial number",
        ylabel="Merit $f(x)$",
        xticks=[1, 4, 8, 12, 13, 16, 20, 24],
        ylim=(-0.13, 1.97),
        yticks=[0, 0.5, 1, 1.5],
    )
    merit.hlines([0, 0.5, 1, 1.5], 1, 24, color="#e0e5eb", lw=0.8, zorder=0)
    merit.plot(numbers, current, "o--", color=purple, mfc="white", ms=8, mew=1.7, lw=2)
    merit.plot(numbers, best, "o-", color=blue, ms=5, lw=2.4)
    merit.plot(reset.iteration, reset.current_objective, "D", color=purple, ms=10, mec="white")
    merit.annotate(
        "Accepted uphill move at trial 13"
        "\n"
        rf"$\Delta f = {increase:+.3f}$",
        xy=(reset.iteration, reset.current_objective),
        xytext=(9, 1.72),
        arrowprops={"arrowstyle": "-", "color": purple, "shrinkB": 7},
        color=darker_color(purple),
        fontsize=13,
        ha="center",
        va="center",
        linespacing=1.4,
    )
    merit.annotate(
        "Current merit",
        xy=(6, current[5]),
        xytext=(6, 1.28),
        arrowprops={"arrowstyle": "-", "color": purple, "shrinkB": 6},
        color=darker_color(purple),
        ha="center",
        fontsize=13,
    )
    merit.annotate(
        "Best merit so far",
        xy=(6, best[5]),
        xytext=(6, 0.61),
        arrowprops={"arrowstyle": "-", "color": blue, "shrinkB": 4},
        color=darker_color(blue),
        ha="center",
        fontsize=13,
    )
    merit.annotate(
        f"Best stays at {reset.objective_value:.3f}",
        xy=(reset.iteration, reset.objective_value),
        xytext=(10.7, 0.61),
        arrowprops={"arrowstyle": "-", "color": blue, "shrinkB": 4},
        color=darker_color(blue),
        ha="center",
        fontsize=13,
    )
    merit.annotate(
        f"Current merit ends at {current[-1]:.3f}",
        xy=(24, current[-1]),
        xytext=(20.2, 1.15),
        arrowprops={"arrowstyle": "-", "color": purple, "shrinkB": 5},
        color=darker_color(purple),
        ha="center",
        fontsize=13,
    )
    merit.annotate(
        f"Best merit falls to {best[-1]:.3f}",
        xy=(15, best[-1]),
        xytext=(10, 0.1),
        arrowprops={"arrowstyle": "-", "color": blue, "shrinkB": 4},
        color=darker_color(blue),
        ha="center",
        fontsize=13,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> SimulatedAnnealingResult:
    """Run two cooling cycles and compare acceptance chances for the same uphill move.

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
    SimulatedAnnealingResult
        Complete run with the recorded search history.

    Raises
    ------
    ArithmeticError
        A recorded decision or the returned cost disagrees with the calculation.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("simulated_annealing", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(_objective, [1.3], [-1.5], [1.5])
        options = SimulatedAnnealingOptions(
            rng=267, block_size=1, step_scale=0.42, cooling_rate=0.8, reanneal_ratio=0.08
        )
        result = simulated_annealing(problem, options=options)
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
            explain_steps(result, False)
        return result


def explain_steps(result: SimulatedAnnealingResult, draw: bool) -> Figure | None:
    """Trace the decisions and check the recorded result."""
    trials = [r for r in result.history if isinstance(r, SimulatedAnnealingIteration)]
    if not (
        result.status is OptimizationStatus.EVALUATIONS_COMPLETED
        and len(trials) == 24
        and [t.iteration for t in trials if t.reannealed] == [13]
    ):
        raise ArithmeticError("The illustration requires two cycles of twelve trials.")
    before, reset, next_trial, improved = trials[11:15]
    previous, uphill = _objective(np.vstack((before.point, reset.current_point)))
    increase = float(uphill - previous)
    if not (
        before.current_objective == before.objective_value == reset.objective_value
        and np.isclose(increase, reset.current_objective - before.objective_value)
        and reset.acceptance_rate == 1
        and increase > 0
        and reset.temperature > before.temperature
        and reset.current_point[0] > 0 > next_trial.current_point[0]
        and reset.objective_value > next_trial.objective_value > improved.objective_value
        and improved.objective_value == result.objective_value < trials[-1].current_objective
    ):
        raise ArithmeticError("Expected an uphill move followed by two improving moves.")
    cold_probability = math.exp(-increase / before.temperature)
    warm_probability = math.exp(-increase / reset.temperature)
    print(f"The solver accepts an increase of {increase:.3f} at trial 13.")
    print(
        f"The same increase has acceptance probability {cold_probability:.1%} "
        f"before the reset and {warm_probability:.1%} after it."
    )
    print(
        f"The last merit is {trials[-1].current_objective:.3f}. "
        f"The solver returns the best merit of {result.objective_value:.3f}."
    )
    target = np.array([-1.0])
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
    if draw:
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(10.5, 7))
            _draw(figure, trials, increase, cold_probability, warm_probability)
            return figure
    return None


def plot_run(
    result: SimulatedAnnealingResult,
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
        decision = explain_steps(result, True)
        assert decision is not None
        record("simulated_annealing", decision)
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(
                result, algorithm="Simulated annealing", animate=animate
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
