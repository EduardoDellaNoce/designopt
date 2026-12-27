# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how an ant selects a Gaussian center and samples a new design.

The cost ``(x + y/2)**2 + 15*(y - x/2)**2`` rises slowly along y = x/2
and steeply across it.
Seven archived designs lie near this valley. The solver ranks them by cost.
Each ant chooses one design as its center. The best rank has the highest
probability, but this ant draws the second rank.

Both runs use the same seed and one ant per update. Each ellipse shows one Gaussian
kernel before reflection at the bounds. A sample can fall outside the ellipse.
Each standard deviation is 0.85 times the mean distance from design 2
to the six other designs along the corresponding direction.
With fixed axes, the spread in x and y hides the narrow width of the valley.
Rotation uses an archive offset for one direction and its perpendicular for
the other. Projecting the offsets onto these axes gives a narrower distribution
across the valley. See :mod:`designoptpy.point.methods.ant_colony`.

The archive keeps the seven lowest costs. In this draw, only the rotated trial
enters the archive. Another draw can reverse the outcome. Neither run tests
for convergence.

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip the run folder.

Compare the final archives. Did the first successful trial predict the better final cost?

Inspect the distributions in a Python session started in ``designoptpy`` with::

    from examples.optimization_algorithms.tier_12_population_methods import (
        ant_colony as lesson,
    )
    fixed, rotated = lesson.run(results_folder=None, keep_figures=True)
    for result in (fixed, rotated):
        step = result.history[0]
        print(step.center_indices, step.directions, step.standard_deviations)
        print(step.trials, result.final_population)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.point import (
    AntColonyIteration,
    AntColonyOptions,
    OptimizationProblem,
    PopulationOptimizationResult,
    ant_colony,
)


def _cost(points: FloatArray) -> FloatArray:
    """Measure squared distance along and across the valley."""
    x, y = points.T
    return np.asarray((x + y / 2) ** 2 + 15 * (y - x / 2) ** 2, dtype=float)


def _ellipse(step: AntColonyIteration, width: FloatArray, xi: float) -> FloatArray:
    """Check the recorded radii and convert the ellipse to design coordinates."""
    archive = step.starting_population
    assert archive is not None
    index = step.center_indices[0]
    center = archive[index]
    directions = np.eye(2) if step.directions is None else step.directions[0]
    others = np.delete(archive, index, axis=0)
    projections = ((others - center) / width) @ directions.T
    radii = step.standard_deviations[0]
    if not np.allclose(radii, xi * np.mean(np.abs(projections), axis=0)):
        raise ArithmeticError("The kernel widths disagree with the projected archive distances.")
    angles = np.linspace(0, 2 * np.pi, 361)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    return np.asarray(center + ((circle * radii) @ directions) * width, dtype=float)


def _draw(
    figure: Figure,
    fixed: AntColonyIteration,
    rotated: AntColonyIteration,
    ellipses: tuple[FloatArray, FloatArray],
    costs: FloatArray,
) -> None:
    """Link the chosen rank to both sampling ellipses and the recorded trials."""
    ink, gray = "#12283d", "#465b70"
    blue, purple, chosen = "#265c90", "#992063", "#815200"
    archive = fixed.starting_population
    assert archive is not None
    selected = int(fixed.center_indices[0])
    figure.suptitle("How an ant samples a new design", y=0.965, fontsize=21, color=ink)
    figure.text(
        0.5,
        0.885,
        "Both runs choose design 2. Rotating the Gaussian aligns it with the low-cost valley.",
        ha="center",
        color=gray,
        fontsize=14,
    )
    ranks = figure.add_axes((0.025, 0.225, 0.345, 0.535))
    plot = figure.add_axes((0.43, 0.225, 0.55, 0.535))
    ranks.set_title("Center selection", pad=15, color=ink, fontsize=16)
    ranks.set(xlim=(-17, 44), ylim=(7.6, -0.5))
    ranks.set_axis_off()
    for x, label in ((-13, "Rank"), (-4, "Cost"), (21, "Draw probability")):
        ranks.text(x, 0, label, ha="center", va="center", color=gray)
    for i, probability in enumerate(fixed.rank_probabilities):
        color = chosen if i == selected else gray
        ranks.text(-4, i + 1, f"{costs[i]:.2f}", ha="center", va="center", color=color)
        percent = 100 * probability
        ranks.barh(
            i + 1, percent, left=2, height=0.36, color=chosen if i == selected else "#7894ac"
        )
        ranks.text(3 + percent, i + 1, f"{percent:.1f}%", va="center", color=color)

    plot.set_title("First trial of each run", pad=15, color=ink, fontsize=16)
    plot.set(
        aspect="equal",
        xlim=(-2.2, 2.2),
        ylim=(-1.42, 1.42),
        xticks=range(-2, 3),
        yticks=[-1, 0, 1],
        xlabel="$x$",
    )
    plot.set_ylabel("$y$", rotation=0, labelpad=10)
    plot.grid(False)
    plot.spines[:].set_visible(False)
    plot.tick_params(length=0)
    x_grid, y_grid = np.meshgrid(np.linspace(-2.2, 2.2, 361), np.linspace(-1.42, 1.42, 241))
    values = _cost(np.column_stack((x_grid.ravel(), y_grid.ravel()))).reshape(x_grid.shape)
    plot.contour(
        x_grid, y_grid, values, levels=[0.6, 2, 5, 10, 20, 40], colors="#c6ced8", linewidths=0.9
    )
    halo = [withStroke(linewidth=4, foreground="white")]
    for step, ellipse, color, line, marker, label, position in (
        (fixed, ellipses[0], purple, "--", "X", "Fixed-axis trial (dashed ellipse)", (-1.08, 1.10)),
        (rotated, ellipses[1], blue, "-", "D", "Rotated trial (solid ellipse)", (1.22, -0.65)),
    ):
        plot.fill(*ellipse.T, color=color, alpha=0.075)
        plot.plot(*ellipse.T, color=color, linestyle=line, linewidth=2.3)
        trial = step.trials[0]
        kept = np.any(np.all(step.population == trial, axis=1))
        decision = "kept" if kept else "discarded"
        plot.plot(
            *trial, marker=marker, markersize=12, color=color, markeredgecolor="white", zorder=5
        )
        plot.annotate(
            f"{label}\nCost {step.trial_objectives[0]:.2f}, {decision}",
            xy=tuple(trial),
            xytext=position,
            ha="center",
            va="center",
            linespacing=1.4,
            color=color,
            path_effects=halo,
            arrowprops={
                "arrowstyle": "-",
                "color": color,
                "lw": 1.3,
                "shrinkB": 8,
                "relpos": (0.85, 1) if step is rotated else (0.5, 0),
            },
        )
    for i, point in enumerate(archive):
        for axes, xy in ((ranks, (-13, i + 1)), (plot, tuple(point))):
            axes.plot(
                *xy,
                marker="o",
                markersize=19 if i == selected else 16,
                markerfacecolor=chosen if i == selected else "white",
                markeredgecolor=chosen if i == selected else gray,
                markeredgewidth=1.6,
                zorder=6,
            )
            axes.text(
                xy[0],
                xy[1],
                str(i + 1),
                ha="center",
                va="center",
                fontsize=12,
                color="white" if i == selected else ink,
                zorder=7,
            )
    figure.text(
        0.5,
        0.091,
        "Trials can fall outside the one-standard-deviation ellipses. Gray curves show equal cost.",
        ha="center",
        fontsize=12.5,
        color=ink,
    )
    figure.text(
        0.5,
        0.042,
        "To enter the archive, a trial must beat the unrounded cost "
        f"of design 7 ({costs[-1]:.4f}).",
        ha="center",
        fontsize=12.5,
        color=gray,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> tuple[PopulationOptimizationResult, PopulationOptimizationResult]:
    """Compare one ant with fixed and rotated sampling directions.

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
    tuple[PopulationOptimizationResult, PopulationOptimizationResult]
        Fixed and rotated runs. The progress views follow the rotated run.

    Raises
    ------
    ArithmeticError
        A recorded decision or the returned cost disagrees with the calculation.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("ant_colony", results_folder=Path(results_folder))
    ) as archive:
        initial = np.array(
            [
                [-1.8, -0.88],
                [-1.1, -0.38],
                [-0.65, -0.48],
                [0.05, 0.17],
                [0.48, 0.2],
                [1.18, 0.44],
                [1.8, 1.1],
            ]
        )
        problem = OptimizationProblem.from_bounds(_cost, initial, [-3, -3], [3, 3])
        options = AntColonyOptions(
            archive_size=len(initial), ants=1, q=0.32, max_iterations=70, rng=18
        )
        fixed = ant_colony(problem, options=replace(options, rotate=False))
        rotated = ant_colony(problem, options=options)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                fixed,
                rotated,
                folder,
                show_figures=show_figures,
                keep_figures=keep_figures,
                save_gifs=save_gifs,
                animate=animate,
            )
        else:
            explain_steps(fixed, rotated, make_figure=False)
        return fixed, rotated


def explain_steps(
    fixed: PopulationOptimizationResult, rotated: PopulationOptimizationResult, *, make_figure: bool
) -> Figure | None:
    """Trace the decisions and check the recorded result."""
    first, second = fixed.history[0], rotated.history[0]
    assert isinstance(first, AntColonyIteration) and isinstance(second, AntColonyIteration)
    costs = fixed.initial_population_objectives
    # The supplied archive leaves the first random draw for selecting a rank.
    weights = np.exp(-0.5 * (np.arange(len(costs)) / (0.32 * len(costs))) ** 2)
    edges = np.cumsum(weights / weights.sum())
    draw = np.random.default_rng(18).random()
    rank = int(np.searchsorted(edges, draw)) + 1
    print(f"Draw {draw:.4f} selects rank {rank} between {edges[0]:.4f} and {edges[1]:.4f}.")
    if not (
        rank == 2
        and first.starting_population is not None
        and second.starting_population is not None
        and np.array_equal(first.starting_population, second.starting_population)
        and first.center_indices[0] == second.center_indices[0] == 1
        and np.array_equal(first.rank_probabilities, second.rank_probabilities)
        and second.trial_objectives[0] < costs[-1] < first.trial_objectives[0]
        and np.array_equal(first.population, first.starting_population)
        and np.any(np.all(second.population == second.trials[0], axis=1))
    ):
        raise ArithmeticError(
            "Expected both ants to choose rank 2 and only the rotated trial to enter."
        )
    width = fixed.problem.bounds.width
    ellipses = (
        _ellipse(first, width, AntColonyOptions().xi),
        _ellipse(second, width, AntColonyOptions().xi),
    )
    print(f"Both ants choose rank 2 with probability {first.rank_probabilities[1]:.1%}.")
    print(f"The highest cost in the initial archive is {costs[-1]:.2f}.")
    print(f"The fixed-axis trial costs {first.trial_objectives[0]:.2f} and is discarded.")
    print(f"The rotated trial costs {second.trial_objectives[0]:.2f} and enters the archive.")
    for search in (fixed, rotated):
        observed = _cost(search.point[None, :])[0]
        if not (
            search.feasible and np.isclose(observed, search.objective_value, rtol=1e-12, atol=1e-14)
        ):
            raise ArithmeticError("The returned design must be feasible and reproduce its cost.")
    result = rotated
    print(
        f"Final costs with fixed axes {fixed.objective_value:.4g} "
        f"and rotated axes {rotated.objective_value:.4g}."
    )
    target = np.zeros(2)
    cost = _cost(result.point[None, :])[0]
    print(f"Best observed design {result.point}, cost {cost:.6g}.")
    print(f"Known minimizer {target}, distance {np.linalg.norm(target - result.point):.4g}.")
    print("Known minimum 0. The search gives no global certificate.")
    print(
        f"{result.status.value}, {result.n_iterations} iterations, "
        f"{result.counts.objective} objective evaluations."
    )
    if make_figure:
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(10.5, 7), layout="none")
            _draw(figure, first, second, ellipses, costs)
            return figure
    return None


def plot_run(
    fixed: PopulationOptimizationResult,
    rotated: PopulationOptimizationResult,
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
        decision = explain_steps(fixed, rotated, make_figure=True)
        assert decision is not None
        record("ant_colony", decision)
        result = rotated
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
            plots.plot_objective_value_progress_nd(result, algorithm="Ant colony", animate=animate),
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
