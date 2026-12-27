# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why an artificial bee colony can replace its best food source.

Each of five food sources holds a design for minimizing ``f(x, y) = x**2 + y**2``.
An employed bee tries to improve each source by changing one coordinate.
Five onlookers then choose sources independently. The probability of choosing
a source is proportional to its fitness, ``1 / (1 + f)`` for this objective.

The figure follows one cycle. The table uses the sources after the employed
bees finish. The map shows the four rejected neighbors of A. One came from
the employed bee and three came from onlookers. These failures trigger a scout
to draw a new design uniformly in the box. The first cycle keeps the best observation
even after its source moves. See :mod:`designoptpy.point.methods.artificial_bee_colony`.

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip the run folder.

Compare successive populations. How often does a scout remove the best source?

Inspect the source choices and compare the replacement with the best design
in a Python session started in ``designoptpy``::

    from examples.optimization_algorithms.tier_12_population_methods import (
        artificial_bee_colony as lesson,
    )
    result = lesson.run(results_folder=None, keep_figures=True)
    cycle = result.history[0]
    print(cycle.onlooker_probabilities, cycle.onlooker_sources)
    print(cycle.population[cycle.scout_source], result.point)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    ArtificialBeeColonyIteration,
    ArtificialBeeColonyOptions,
    OptimizationProblem,
    PopulationOptimizationResult,
    artificial_bee_colony,
)
from designoptpy.point.benchmarks import sphere


def _draw(
    figure: Figure,
    cycle: ArtificialBeeColonyIteration,
    sources: FloatArray,
    visits: IntArray,
    rejected: FloatArray,
) -> None:
    """Compare selection probabilities with realized visits and trace the reset of A."""
    ink, gray = "#12283d", "#425872"
    blue, purple = TOL_BRIGHT["blue"], TOL_BRIGHT["purple"]
    figure.suptitle("Why does the scout replace the best source?", y=0.965, fontsize=21, color=ink)
    figure.text(
        0.5,
        0.88,
        r"Lower $f(x,y)=x^2+y^2$ raises the chance of a visit. Gray curves show equal $f$.",
        color=gray,
        ha="center",
        fontsize=13,
    )

    table = figure.add_axes((0.045, 0.235, 0.4, 0.55))
    table.set_title("Five onlookers choose sources", pad=14, color=ink, fontsize=16)
    table.set_axis_off()
    table.set(xlim=(0, 1), ylim=(0, 6))
    for x, label in ((0.08, "Source"), (0.25, "$f$"), (0.56, "Probability"), (0.92, "Visits")):
        table.text(x, 5.6, label, ha="center", va="center", color=gray)
    table.hlines(range(6), 0, 1, color="#dce3eb", linewidth=1, clip_on=False)
    table.axhspan(4, 5, color="#edf5fb", zorder=0)
    values = sphere(sources)
    for row, name in enumerate("ABCDE"):
        y = 4.5 - row
        tone = "#245786" if row == 0 else gray
        probability = cycle.onlooker_probabilities[row]
        table.barh(y, probability * 0.57, height=0.29, left=0.365, color=blue)
        table.text(0.08, y, name, ha="center", va="center", fontsize=14, color=tone)
        table.text(0.25, y, f"{values[row]:.3f}", ha="center", va="center", color=tone)
        table.text(0.39 + probability * 0.57, y, f"{probability:.1%}", va="center", color=tone)
        table.text(0.92, y, str(visits[row]), ha="center", va="center", fontsize=14, color=tone)
    table.text(
        0.5, -0.57, r"Each draw uses weights $1/(1+f)$.", color=gray, ha="center", va="center"
    )

    axes = figure.add_axes((0.555, 0.2, 0.39, 0.585))
    axes.set_title("Four failed trials trigger a scout", pad=14, color=ink, fontsize=16)
    axes.set_aspect("equal")
    axes.set(xlim=(-3, 3), ylim=(-3, 3), xlabel="$x$")
    axes.set_ylabel("$y$", rotation=0, labelpad=8)
    axes.grid(False)
    axes.tick_params(length=0, pad=9)
    axes.spines[:].set_color("#cdd8e3")
    xx, yy = np.meshgrid(np.linspace(-3, 3, 241), np.linspace(-3, 3, 241))
    axes.contour(
        xx, yy, xx**2 + yy**2, levels=[0.5, 2, 4, 6, 9, 12], colors="#d2dae4", linewidths=1
    )
    halo = [withStroke(linewidth=4, foreground="white")]
    for name, point in zip("BCDE", sources[1:], strict=True):
        axes.plot(*point, "o", ms=8, color=gray)
        axes.annotate(
            name,
            xy=tuple(point),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            color=gray,
            path_effects=halo,
        )
    old, new = sources[0], cycle.population[0]
    for trial in rejected:
        axes.plot(*np.column_stack((old, trial)), color="#8693a4", linewidth=1.2)
    axes.plot(*rejected.T, "x", color="#39455a", ms=9, mew=2.2)
    axes.text(0.55, 1.49, "Rejected trials", color="#39455a", path_effects=halo)
    axes.annotate(
        "",
        xy=tuple(new),
        xytext=tuple(old),
        arrowprops={
            "arrowstyle": "-|>",
            "color": purple,
            "lw": 1.45,
            "alpha": 0.8,
            "linestyle": "--",
            "mutation_scale": 17,
            "shrinkA": 7,
            "shrinkB": 8,
        },
    )
    axes.plot(*old, "o", ms=12, color=blue, mec="white")
    axes.plot(*new, "D", ms=11, color=purple, mec="white")
    axes.text(
        old[0],
        old[1] - 0.42,
        "Best design A",
        ha="center",
        color="#245786",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )
    axes.text(
        new[0] + 0.26,
        new[1],
        r"New A resets failures from 4 to 0",
        va="center",
        color=purple,
        path_effects=halo,
    )

    figure.text(
        0.5,
        0.076,
        "One employed bee and three onlookers fail to improve A. The scout draws a new A.",
        ha="center",
        color=ink,
        fontsize=13,
    )
    figure.text(
        0.5,
        0.031,
        rf"The colony keeps the original A as its best design ($f={cycle.objective_value:g}$).",
        ha="center",
        color="#245786",
        fontsize=13,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> PopulationOptimizationResult:
    """Trace the first scout replacement and follow the best observed design.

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
        else RunArchive("artificial_bee_colony", results_folder=Path(results_folder))
    ) as archive:
        starts = np.array([[0.25, -0.25], [-0.9, 0.95], [1.65, 0.9], [-1.75, -1.7], [1.7, -2.4]])
        problem = OptimizationProblem.from_bounds(sphere, starts, [-3, -3], [3, 3])
        options = ArtificialBeeColonyOptions(population_size=5, limit=4, max_iterations=24, rng=197)
        result = artificial_bee_colony(problem, options=options)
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


def explain_steps(result: PopulationOptimizationResult, draw: bool) -> Figure | None:
    """Trace the decisions and check the recorded result."""
    starts = result.initial_population
    cycle = result.history[0]
    assert isinstance(cycle, ArtificialBeeColonyIteration)
    # Reconstruct the sources that the onlookers saw, before the scout replacement.
    sources = np.where(cycle.employed_accepted[:, None], cycle.employed_trials, starts)
    weights = 1 / (1 + sphere(sources))
    visits = np.bincount(cycle.onlooker_sources, minlength=len(sources))
    at_a = cycle.onlooker_sources == 0
    rejected = np.vstack((cycle.employed_trials[0], cycle.onlooker_trials[at_a]))
    if not (
        np.allclose(weights / weights.sum(), cycle.onlooker_probabilities)
        and visits[0] == 3
        and not cycle.employed_accepted[0]
        and not np.any(cycle.onlooker_accepted[at_a])
        and np.all(sphere(rejected) > cycle.objective_value)
        and cycle.scout_source == 0
        and cycle.failures[0] == 0
        and np.array_equal(cycle.point, sources[0])
        and cycle.objective_value < np.min(cycle.population_objectives)
    ):
        raise ArithmeticError("Expected the scout to replace A after four failed visits.")
    print(f"A has probability {cycle.onlooker_probabilities[0]:.1%} and {visits[0]} visits.")
    print(f"The scout replaces A at {sources[0]} with {cycle.population[0]}.")
    print(f"The first cycle keeps {cycle.point} with objective {cycle.objective_value:g}.")
    target = np.zeros(2)
    cost = sphere(result.point[None, :])[0]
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
            figure = plt.figure(figsize=(10.5, 7), layout="none")
            _draw(figure, cycle, sources, visits, rejected)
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
        decision = explain_steps(result, True)
        assert decision is not None
        record("artificial_bee_colony", decision)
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
            plots.plot_objective_value_progress_nd(
                result, algorithm="Artificial bee colony", animate=animate
            ),
        )
        record("population", plots.plot_population(result))
        record("movement", plots.plot_population_progress(result, stage="none", animate=animate))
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
