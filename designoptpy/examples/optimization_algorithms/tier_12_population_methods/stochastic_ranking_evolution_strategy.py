# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how an infeasible design can become the first parent in stochastic ranking.

Minimize x squared for x between 0 and 5, subject to x >= 3.
The first generation starts with A at 1, B at 3 and C at 4.

Stochastic ranking compares neighboring designs over several passes.
A violates the constraint by 2. Each time A meets B, the comparison favors
A on objective with probability 0.45 or B on violation with probability 0.55.
B and C are both feasible, so B always wins their comparison on objective.
The bar shows the probabilities for a single comparison. A final rank depends
on the shuffle and the sequence of comparisons.

The improved stochastic ranking evolution strategy (ISRES) selects two parents.
With this seed A ranks first. B still has the lowest objective among all feasible
observations, including the offspring. The solver returns B after the last generation.
See :mod:`designoptpy.point.methods.stochastic_ranking_evolution_strategy`.

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip the run folder.

Which comparison keeps A ahead of B? Compare the draw with the probability bar.

Inspect the selected parents and their offspring in Python from ``designoptpy``::

    from examples.optimization_algorithms.tier_12_population_methods import (
        stochastic_ranking_evolution_strategy as lesson,
    )
    result = lesson.run(results_folder=None, keep_figures=True)
    step = result.history[0]
    print(result.initial_population[step.selected_indices])
    print(step.population, step.ranking_violation, result.point)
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
from designoptpy.core.plotting.style import GOOD_COLOR, INFEASIBLE_RING_COLOR
from designoptpy.point import (
    NonlinearConstraints,
    OptimizationProblem,
    PopulationOptimizationResult,
    StochasticRankingEvolutionStrategyIteration,
    StochasticRankingEvolutionStrategyOptions,
    stochastic_ranking_evolution_strategy,
)


def _objective(points: FloatArray) -> FloatArray:
    """Return the squared coordinate of each design."""
    return points[:, 0] ** 2


def _draw(
    figure: Figure,
    result: PopulationOptimizationResult,
    violation: FloatArray,
    probability: float,
) -> None:
    """Show the recorded parent order and the rule for one pairwise comparison."""
    ink, gray = "#12283d", "#354861"
    red, green = INFEASIBLE_RING_COLOR, "#175e32"
    axes = figure.subplots()
    axes.set_title(
        "Stochastic ranking can put an infeasible parent first", fontsize=19, pad=40, color=ink
    )
    axes.text(
        0.5,
        1.035,
        r"Minimize $f(x) = x^2$ subject to $x \geq 3$. This run selects A first and returns B.",
        transform=axes.transAxes,
        ha="center",
        fontsize=14,
        color=gray,
    )
    axes.set(
        xlim=(0, 5),
        ylim=(0, 21),
        xticks=range(6),
        yticks=range(0, 21, 5),
        xlabel="Design $x$",
        ylabel="Objective $f(x)$",
    )
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0, pad=7)
    axes.grid(False)
    axes.axvspan(3, 5, color="#eaf5ee", zorder=0)
    axes.axvline(3, color=GOOD_COLOR, linewidth=1.5, linestyle="--")
    axes.text(3.1, 19.5, r"Feasible region  $x \geq 3$", fontsize=13, color=green)
    x = np.linspace(0, 5, 301)
    axes.plot(x, _objective(x[:, None]), color=ink, linewidth=2.3)

    designs = result.initial_population[:, 0]
    values = result.initial_population_objectives
    for row, label, detail, marker, color, offset in (
        (0, "A    First parent", "Infeasible", "X", red, (-85, 49)),
        (1, "B    Second parent", "Best feasible design returned", "D", green, (15, -12)),
        (2, "C    Third place", "Feasible", "o", gray, (15, -14)),
    ):
        point = (designs[row], values[row])
        axes.plot(
            *point, marker=marker, markersize=13, color=color, markeredgecolor="white", zorder=4
        )
        axes.annotate(
            f"{label}\n{detail},  $f={values[row]:g}$",
            xy=point,
            xytext=offset,
            textcoords="offset points",
            va="center",
            fontsize=13,
            color=color,
            linespacing=1.45,
        )
    axes.annotate(
        "",
        xy=(3, values[0]),
        xytext=(designs[0], values[0]),
        arrowprops={"arrowstyle": "<->", "lw": 1.7, "color": red, "shrinkA": 7, "shrinkB": 0},
    )
    axes.text(
        2,
        1.55,
        f"Violation of A = {violation[0]:g}",
        ha="center",
        color=red,
    )
    axes.text(
        4,
        3.2,
        "B and C are both feasible.\nB always beats C because $9 < 16$.",
        ha="center",
        va="center",
        color=green,
        linespacing=1.4,
        fontsize=13,
    )

    axes.text(
        1.46, 11.7, "In this run, A beats B on objective.", ha="center", color=red, fontsize=13
    )

    # Keep the probability scale separate from the objective and design axes.
    rule = axes.inset_axes((0.025, 0.61, 0.53, 0.35))
    rule.set_xticks([])
    rule.set_yticks([])
    rule.spines[:].set(visible=True, color="#bccddd", linewidth=0.8)
    rule.set(xlim=(-0.023, 1.023), ylim=(0, 1))
    rule.text(
        0.5,
        0.88,
        "Each comparison of A and B uses a fresh draw",
        ha="center",
        va="center",
        color=ink,
        fontsize=15,
    )
    for left, width, criterion, winner, color in (
        (
            0.0,
            probability,
            "objective",
            f"A wins  $({values[0]:g} < {values[1]:g})$",
            red,
        ),
        (
            probability,
            1 - probability,
            "violation",
            f"B wins  $({violation[1]:g} < {violation[0]:g})$",
            green,
        ),
    ):
        center = left + width / 2
        rule.barh(
            0.55, width, height=0.36, left=left, color=color, edgecolor="white", linewidth=2.5
        )
        rule.text(
            center,
            0.55,
            f"{width:.0%}  {criterion}",
            ha="center",
            va="center",
            color="white",
            fontsize=13,
        )
        rule.text(center, 0.20, winner, ha="center", va="center", color=color, fontsize=13)


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> PopulationOptimizationResult:
    """Compare the first ranked parent with the best feasible observation.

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
    PopulationOptimizationResult
        Complete run with the recorded search history.

    Raises
    ------
    ArithmeticError
        A recorded decision or the returned cost disagrees with the calculation.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(
            "stochastic_ranking_evolution_strategy", results_folder=Path(results_folder)
        )
    ) as archive:
        problem = OptimizationProblem.from_bounds(
            _objective,
            [[1], [3], [4]],
            [0],
            [5],
            constraints=NonlinearConstraints(inequality=lambda x: 3 - x[:, 0], tolerance=0.0),
        )
        options = StochasticRankingEvolutionStrategyOptions(
            population_size=3, parent_count=2, max_iterations=20, rng=1, retain_evaluations=True
        )
        result = stochastic_ranking_evolution_strategy(problem, options=options)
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


def explain_steps(result: PopulationOptimizationResult, *, make_figure: bool) -> Figure | None:
    """Trace the decisions and check the recorded result."""
    first = result.history[0]
    assert isinstance(first, StochasticRankingEvolutionStrategyIteration)
    assert result.initial_population_evaluations is not None
    violation = np.array(
        [
            record.constraints.violation(None)[0]
            for record in result.initial_population_evaluations
            if record is not None and record.constraints is not None
        ]
    )
    if not (
        np.array_equal(violation, np.maximum(3 - result.initial_population[:, 0], 0))
        and np.array_equal(result.initial_population_objectives, [1, 9, 16])
        and np.array_equal(violation, [2, 0, 0])
        and np.array_equal(first.selected_indices, [0, 1])
        and result.feasible
        and np.array_equal(result.point, [3])
        and result.objective_value == 9
    ):
        raise ArithmeticError(
            "A must rank first among the parents and B must remain best feasible."
        )
    # No random points were needed. Replay the shuffle and the A-B comparison.
    rng = np.random.default_rng(1)
    order = rng.permutation(3)
    draw = rng.random()
    if not (np.array_equal(order, [0, 1, 2]) and draw < 0.45):
        raise ArithmeticError("The first comparison must use the objective.")
    print(f"Order A, B, C. Draw {draw:.3f} < 0.45 selects cost. A beats B.")
    print("B beats C because both satisfy the constraint and B costs less.")
    print("No pair swaps, so ranking stops after one pass.")
    print("The first two parents are A and B, in that order.")
    print(f"A has objective 1 and violates the constraint by {violation[0]:g}.")
    print(f"B remains best feasible with objective {result.objective_value:g}.")
    target = np.array([3.0])
    cost = _objective(result.point[None, :])[0]
    if not (result.feasible and np.isclose(cost, result.objective_value, rtol=1e-12, atol=1e-14)):
        raise ArithmeticError("The returned design must be feasible and reproduce its cost.")
    print(f"Best observed design {result.point}, cost {cost:.6g}.")
    print(f"Known minimizer {target}, distance {np.linalg.norm(target - result.point):.4g}.")
    print("Known minimum 9. The search gives no global certificate.")
    print(
        f"{result.status.value}, {result.n_iterations} iterations, "
        f"{result.counts.objective} objective evaluations."
    )
    if make_figure:
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(10.5, 7))
            _draw(
                figure,
                result,
                violation,
                StochasticRankingEvolutionStrategyOptions().objective_probability,
            )
            return figure
    return None


def plot_run(
    result: PopulationOptimizationResult,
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
        record("stochastic_ranking_evolution_strategy", decision)
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(
                result, algorithm="Stochastic ranking", animate=animate
            ),
        )
        record("population", plots.plot_population(result))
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
