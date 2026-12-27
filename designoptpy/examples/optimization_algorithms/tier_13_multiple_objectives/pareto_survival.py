# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how three Pareto survival rules fill five places from the same front.

Choose a location x to minimize its distances to 0 and 1. Between these endpoints,
moving closer to one always increases the other distance. All these locations are
nondominated. The archive keeps all observed tradeoffs. The population has only five
places, so the solver must split this front.

The five parents start at or to the left of zero. Each has a different dominance
rank. Parent tournaments therefore agree even when the rules for ties differ.
With the same seed, all runs generate the same children. The figure compares
the recorded survivors after one generation.

- Crowding distance favors both endpoints and wide spans between a member's
  two neighbors. For example, the neighbors of the survivor near x = 0.20
  lie at x = 0 and x = 0.273 to three decimal places. Each objective spans
  0.273 between them. The sum of both spans gives the crowding distance here.
- Reference directions divide the front into niches. Each member belongs to
  the nearest line through the normalized origin. Here both intercepts are one
  and every line has candidates. Each niche contributes its closest member.
- An aspiration point gives desired objective values. Here the two distances
  cannot sum to less than one, so the point (0.3, 0.5) is unattainable.
  Preference ranks order the front by Euclidean distance to this point after
  dividing each objective difference by its span over all feasible parents
  and children. The leftmost parent makes the second span 1.4. The first is 1.
  The circle through the fifth survivor in scaled coordinates becomes an
  ellipse in raw coordinates. Setting ``epsilon=0`` gives
  lower priority only to duplicates. The front has none.

See :mod:`designoptpy.point.methods.pareto_search` for the general selection rules.
Next, minimize squared distances to (0, 0) and (1, 0). At each x, y = 0
minimizes both distances. Along this segment reducing one cost increases
the other. The exact front satisfies sqrt(f1) + sqrt(f2) = 1. Its dominated
area up to (1, 1) is the integral of 2 sqrt(u) - u from 0 to 1, or 5/6.
The residual checks proximity. The area also detects gaps in coverage.

The full search uses the nondominated sorting genetic algorithm III (NSGA-III).
Try eight lines with reference_directions(2, 7). Which lines attract several survivors?

Run this file directly. Use --no-show to save the figures without windows.
Use --no-save to skip recording. After import, run(keep_figures=True)
leaves the views open for inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    MultiobjectiveOptimizationResult,
    OptimizationProblem,
    ParetoSearchOptions,
    pareto_hypervolume,
    pareto_search,
    reference_directions,
)
from designoptpy.point import plotting as plots
from designoptpy.point.results import ParetoIteration


def _distances(locations: FloatArray) -> FloatArray:
    """Return each location's distances to zero and one."""
    return np.hstack((np.abs(locations), np.abs(1 - locations)))


def _draw(
    figure: Figure,
    records: dict[str, ParetoIteration],
    directions: FloatArray,
    aspiration: FloatArray,
    spans: FloatArray,
) -> None:
    """Show the common archive and mark the population chosen by each rule."""
    crowding, lines, point = figure.subplots(1, 3)
    front = records["crowding"].pareto_objectives
    front = front[np.argsort(front[:, 0])]
    figure.suptitle(f"Which five designs survive on a front of {len(front)}?", fontsize=19)
    for axes, rule, title, caption in (
        (
            crowding,
            "crowding",
            "Crowding distance",
            "Keep both ends and the three designs\nwith the widest spans between neighbors.",
        ),
        (
            lines,
            "reference-directions",
            "Reference directions",
            "Group designs by their nearest line.\nKeep the closest design in each group.",
        ),
        (
            point,
            "reference-points",
            "Aspiration point",
            rf"Divide $\Delta f_1$ by {spans[0]:g} and $\Delta f_2$ by {spans[1]:g}."
            "\nKeep the five nearest designs.",
        ),
    ):
        axes.set_title(title, pad=45)
        axes.text(0.5, 1.04, caption, transform=axes.transAxes, ha="center", color="#354861")
        axes.set_aspect("equal")
        ticks = np.linspace(0, 1, 6)
        axes.set(xlim=(-0.05, 1.1), ylim=(-0.05, 1.1), xticks=ticks, yticks=ticks)
        axes.set_xlabel(r"Distance to zero $f_1 = |x|$")
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0)
        axes.grid(color="#e0e5eb", linewidth=0.8, alpha=1.0)
        axes.plot(*front.T, color="#a6b1c0", linewidth=1.5)
        others = axes.scatter(
            *front.T, s=48, facecolor="white", edgecolor="#607286", linewidth=1.5, zorder=3
        )
        kept = axes.scatter(
            *records[rule].population_objectives.T,
            s=110,
            color=TOL_BRIGHT["blue"],
            edgecolor="white",
            linewidth=1.2,
            zorder=4,
        )
    crowding.set_ylabel(r"Distance to one $f_2 = |1 - x|$")

    # Measure the span in the first objective above the two neighbors.
    i = 1 + np.argmax(front[2:, 0] - front[:-2, 0])
    neighbors = front[[i - 1, i + 1]]
    for x, y in neighbors:
        crowding.plot([x, x], [y, 1.07], color="#607286", linewidth=1)
    left, right = neighbors[:, 0]
    crowding.annotate(
        "",
        xy=(left, 1.05),
        xytext=(right, 1.05),
        arrowprops={"arrowstyle": "<->", "color": "#354861"},
    )
    crowding.text(
        right + 0.04,
        1.05,
        rf"Widest span in $f_1$ = {right - left:.3f}",
        va="center",
        bbox={"fc": "white", "ec": "none"},
    )
    crowding.annotate(
        "Survivor between\nthese neighbors",
        xy=front[i],
        xytext=(0.22, 0.43),
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "#354861", "shrinkB": 7},
        bbox={"fc": "white", "ec": "none"},
    )

    purple = TOL_BRIGHT["purple"]
    for direction in directions:
        (line,) = lines.plot(
            [0, direction[0]], [0, direction[1]], "--", color=purple, linewidth=1.5
        )
    spread = records["reference-directions"]
    assert spread.niche_indices is not None and spread.niche_distances is not None
    for survivor, index, distance in zip(
        spread.population_objectives, spread.niche_indices, spread.niche_distances, strict=True
    ):
        direction = directions[index]
        if direction[0] == direction[1]:
            foot = direction * (survivor @ direction) / (direction @ direction)
            lines.plot(*np.vstack((survivor, foot)).T, color="#354861", linewidth=2)
            lines.annotate(
                f"Perpendicular\ndistance {distance:.3f}",
                xy=(survivor + foot) / 2,
                xytext=(0.76, 0.85),
                ha="center",
                color="#354861",
                arrowprops={"arrowstyle": "->", "color": "#354861"},
                bbox={"fc": "white", "ec": "none"},
            )
    ideal = lines.scatter(0, 0, s=40, marker="D", color=purple)

    # A circle in scaled units becomes an ellipse in the original objectives.
    selected = records["reference-points"].population_objectives
    radius = np.max(np.linalg.norm((selected - aspiration) / spans, axis=1))
    width, height = 2 * radius * spans
    point.add_patch(
        Ellipse(
            (aspiration[0], aspiration[1]),
            width,
            height,
            facecolor="#fbf1f7",
            edgecolor=purple,
            linestyle="-",
            linewidth=1.5,
        )
    )
    goal = point.scatter(*aspiration, marker="*", s=225, color=purple, zorder=5)
    point.annotate(
        "Same scaled distance\nas the fifth survivor",
        xy=aspiration + radius * spans / np.sqrt(2),
        xytext=(0.78, 0.91),
        ha="center",
        color=purple,
        arrowprops={"arrowstyle": "->", "color": purple},
        bbox={"fc": "white", "ec": "none"},
    )
    point.annotate(
        f"({aspiration[0]:g}, {aspiration[1]:g})",
        xy=aspiration,
        xytext=(0, -22),
        textcoords="offset points",
        ha="center",
        color=purple,
    )
    figure.legend(
        [kept, others, ideal, line, goal],
        [
            "Survivor",
            "Other design on the front",
            "Ideal point",
            "Reference line",
            "Aspiration point",
        ],
        loc="outside lower center",
        ncols=5,
        frameon=False,
    )


def _decision(draw: bool) -> Figure | None:
    """Check one selection and optionally illustrate it with the recorded values."""
    parents = np.array([[-0.4], [-0.3], [-0.2], [-0.1], [0.0]])
    problem = OptimizationProblem.from_bounds(_distances, parents, [-0.4], [1.0])
    common = ParetoSearchOptions(
        population_size=5,
        offspring_size=20,
        max_iterations=1,
        mutation_rate=1.0,
        mutation_scale=0.45,
        rng=1573,
    )
    directions = reference_directions(2, 4)
    aspiration = np.array([0.3, 0.5])
    rules = (
        common,
        replace(common, survival="reference-directions", reference_directions=directions),
        replace(
            common, survival="reference-points", aspiration_points=aspiration[None, :], epsilon=0
        ),
    )
    records: dict[str, ParetoIteration] = {
        options.survival: pareto_search(problem, options=options).history[0] for options in rules
    }
    baseline = records["crowding"]
    for record in records.values():
        if not np.array_equal(record.offspring, baseline.offspring) or not np.array_equal(
            record.pareto_objectives, baseline.pareto_objectives
        ):
            raise ArithmeticError("The survival rules need the same children and front.")
    spans = np.ptp(np.vstack((_distances(parents), baseline.offspring_objectives)), axis=0)

    # Both intercepts are one. Project each design onto the central line.
    values = baseline.pareto_objectives
    distances = np.abs(values[:, 0] - values[:, 1]) / np.sqrt(2)
    nearest = values[np.argmin(distances)]
    spread = records["reference-directions"]
    assert spread.niche_indices is not None
    center = spread.population_objectives[spread.niche_indices == 2]
    print("Closest pair to the diagonal", nearest, "Distance", distances.min())
    if center.shape != (1, 2) or not np.allclose(center[0], nearest):
        raise ArithmeticError("The empty diagonal niche must take its nearest design.")
    print(f"The common archive holds {len(baseline.pareto_objectives)} tradeoffs.")
    print("Surviving locations x in increasing order")
    for name, record in records.items():
        print(f"{name:22} {np.sort(record.population[:, 0]).round(3)}")
    print(f"Distances to {aspiration} use objective spans {spans}.")
    if not draw:
        return None
    with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
        figure = plt.figure(figsize=(13.5, 6.4))
        _draw(figure, records, directions, aspiration, spans)
    return figure


def solve() -> MultiobjectiveOptimizationResult:
    """Return the full search for the segment joining the two targets."""

    def distances(points: FloatArray) -> FloatArray:
        x, y = points.T
        return np.column_stack((x**2 + y**2, (1 - x) ** 2 + y**2))

    problem = OptimizationProblem.from_bounds(distances, np.empty((0, 2)), [0, -0.5], [1, 0.5])
    options = ParetoSearchOptions(
        survival="reference-directions",
        reference_directions=reference_directions(2, 15),
        population_size=16,
        max_iterations=20,
        rng=7,
    )
    result = pareto_search(problem, options=options)
    costs = result.pareto_objectives
    residual = np.sqrt(costs).sum(axis=1) - 1
    area = pareto_hypervolume(costs, np.ones(2))
    print("Full search", result.status.value, result.counts.objective, "evaluations")
    print(len(costs), "archived designs. Largest absolute front residual", np.max(np.abs(residual)))
    print("Dominated area up to (1, 1)", area, "Exact area", 5 / 6)
    return result


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> MultiobjectiveOptimizationResult:
    """Run the lesson and compare the result with the known solution.

    Parameters
    ----------
    results_folder : str or Path or None
        Parent of the run folder. None disables recording.
    show_figures : bool
        Open the figures. Close the windows to resume unless keep_figures is true.
    keep_figures : bool
        Leave the figures open for interactive work.

    Returns
    -------
    MultiobjectiveOptimizationResult
        Observed front and generation history for the two squared distances.

    Raises
    ------
    ArithmeticError
        A recorded decision disagrees with the worked example.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("pareto_survival", results_folder=Path(results_folder))
    ) as archive:
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        existing = set(plt.get_fignums())
        try:
            draw = folder is not None or show_figures or keep_figures
            decision = _decision(draw)
            result = solve()
            if draw:
                with plt.ioff():
                    views = {
                        "front": plots.plot_point_multiobjective_optimization_results(result).figure
                    }
                    assert decision is not None
                    views["selection"] = decision
                    if folder is not None:
                        for label, view in views.items():
                            save_figure(view, folder / f"{label}.png")
            if show_figures:
                plt.show(block=not keep_figures)
            return result
        except BaseException:
            keep_figures = False
            raise
        finally:
            if not keep_figures:
                for number in set(plt.get_fignums()) - existing:
                    plt.close(number)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="open no windows")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    args = parser.parse_args()
    run(results_folder=None if args.no_save else "RESULTS", show_figures=not args.no_show)
