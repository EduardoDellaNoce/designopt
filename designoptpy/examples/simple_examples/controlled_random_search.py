# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how controlled random search uses a rejected reflection.

Run ``python examples/simple_examples/controlled_random_search.py`` from ``designoptpy``.
Four designs form a small population for minimizing ``f(x, y) = x**2 + y**2``.
The best design and two random members form a triangle, the simplex in two dimensions.
Reflecting one vertex through the midpoint of the opposite edge gives the first trial.
It lies outside the circle through the worst member, so its objective is too high.

Local mutation takes the vector from the rejected point to the best member.
It starts at the best member and scales each component of that vector independently
by a uniform draw in [0, 1). The shaded rectangle shows the range of possible mutations.
The recorded mutation replaces the worst member even though the best member still wins.
See :mod:`designoptpy.point.methods.controlled_random_search` for the selection rule.

The script saves console output and a figure in ``RESULTS/controlled_random_search/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the two trials and compare the populations in Python from ``designoptpy``::

    from examples.simple_examples.controlled_random_search import run
    result = run(results_folder=None, keep_figures=True)
    step = result.history[0]
    print(step.trials, step.trial_objectives)
    print(step.starting_population, step.population)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle
from matplotlib.patheffects import withStroke

from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import GOOD_COLOR, TOL_BRIGHT
from designoptpy.point import (
    ControlledRandomSearchIteration,
    ControlledRandomSearchOptions,
    OptimizationProblem,
    PopulationOptimizationResult,
    controlled_random_search,
)
from designoptpy.point.benchmarks import sphere


def _draw(figure: Figure, step: ControlledRandomSearchIteration, cutoff: float) -> None:
    """Draw the sampled triangle, both trials and the strict replacement threshold."""
    assert step.starting_population is not None
    triangle = step.starting_population[step.simplex_indices]
    best, other, vertex = triangle
    midpoint = (best + other) / 2
    worst = step.starting_population[step.worst_index]
    reflection, mutation = step.trials
    failed, accepted = step.trial_objectives
    ink, gray = "#12283d", "#425872"
    blue, purple = TOL_BRIGHT["blue"], TOL_BRIGHT["purple"]
    green = "#14632f"
    axes = figure.subplots()
    axes.set_title(
        "Controlled random search tries local mutation after reflection fails",
        fontsize=18,
        pad=41,
        color=ink,
    )
    axes.text(
        0.5,
        1.035,
        r"For $f(x,y)=x^2+y^2$, only trials inside the circle beat the worst member "
        rf"($f={cutoff:g}$).",
        transform=axes.transAxes,
        ha="center",
        color=gray,
        fontsize=13,
    )
    axes.set_aspect("equal")
    axes.set(xlim=(-4.4, 5.2), ylim=(-3.1, 3.1), xlabel="$x$")
    axes.set_ylabel("$y$", rotation=0, labelpad=12)
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)
    axes.add_patch(Circle((0, 0), np.sqrt(cutoff), ec="#8798ab", fc="#f7f9fc", lw=1.5))
    axes.fill(*triangle.T, ec=blue, fc="#dbeaf6", lw=1.8)
    corner = 2 * best - reflection
    axes.add_patch(
        Rectangle(tuple(corner), *(best - corner), ec=GOOD_COLOR, fc="#e1f3e7", ls=":", lw=1.8)
    )
    axes.text(0.06, -0.7, "Mutation range", color=green, ha="center", va="center")
    axes.text(
        4.06,
        -1.32,
        "Start at the best point.\nMove away from the\nrejected trial by separate\n"
        "random fractions in $x$ and $y$.",
        color=gray,
        ha="center",
        va="center",
        linespacing=1.4,
    )

    # The dashed line supplies the component directions for the second trial.
    axes.annotate(
        "",
        xy=tuple(best),
        xytext=tuple(reflection),
        arrowprops={
            "arrowstyle": "->",
            "color": gray,
            "linestyle": "--",
            "lw": 1.5,
            "shrinkA": 7,
            "shrinkB": 6,
        },
    )
    for start, end, color in ((vertex, reflection, purple), (best, mutation, GOOD_COLOR)):
        axes.annotate(
            "",
            xy=tuple(end),
            xytext=tuple(start),
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": 2.5,
                "mutation_scale": 17,
                "shrinkA": 5,
                "shrinkB": 6,
            },
        )

    halo = [withStroke(linewidth=4, foreground="white")]
    for point, label, marker, color, offset, align in (
        (vertex, "Vertex to reflect", "o", blue, (-50, 25), "right"),
        (other, "Second vertex", "o", blue, (-7, 17), "right"),
        (midpoint, "Edge midpoint", "s", ink, (10, 16), "left"),
        (best, f"Best member\n$f={step.objective_value:g}$", "o", blue, (12, -17), "left"),
        (worst, rf"Worst member  $f={cutoff:g}$", "o", gray, (-11, 0), "right"),
        (
            reflection,
            f"1. Rejected reflection\n$f={failed:g}>{cutoff:g}$",
            "X",
            purple,
            (0, 34),
            "center",
        ),
        (
            mutation,
            f"2. Accepted mutation\n$f\\approx{accepted:.2f}<{cutoff:g}$",
            "D",
            green,
            (14, -53),
            "center",
        ),
    ):
        axes.plot(
            *point, marker=marker, ms=11, color=color, markeredgecolor="white", mew=1.3, zorder=5
        )
        axes.annotate(
            label,
            xy=tuple(point),
            xytext=offset,
            textcoords="offset points",
            ha=align,
            va="center",
            color="#265c90" if color == blue else color,
            linespacing=1.4,
            arrowprops={"arrowstyle": "-", "color": blue, "shrinkB": 6}
            if point is vertex
            else None,
            path_effects=halo,
        )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> PopulationOptimizationResult:
    """Run one controlled random search iteration and show both trial decisions.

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
    PopulationOptimizationResult
        Initial and final populations with the recorded reflection and mutation.

    Raises
    ------
    ArithmeticError
        The recorded trials or the replacement differ from the illustrated step.
    """
    initial = [[1, 0], [1, 2], [-2, 1], [-2, -2]]
    problem = OptimizationProblem.from_bounds(sphere, initial, [-5, -5], [5, 5])
    options = ControlledRandomSearchOptions(population_size=4, max_iterations=1, rng=3)
    result = controlled_random_search(problem, options=options)
    step = result.history[0]
    assert isinstance(step, ControlledRandomSearchIteration)
    if not np.array_equal(step.simplex_indices, [0, 1, 2]) or len(step.trials) != 2:
        raise ArithmeticError("The sampled triangle must give a rejected reflection.")
    best, other, vertex = result.initial_population[step.simplex_indices]
    reflection, mutation = step.trials
    factors = (mutation - best) / (best - reflection)
    cutoff = float(result.initial_population_objectives[step.worst_index])
    if not (
        np.allclose(reflection, best + other - vertex)
        and np.all((factors >= 0) & (factors < 1))
        and np.allclose(sphere(step.trials), step.trial_objectives)
        and step.trial_objectives[0] > cutoff > step.trial_objectives[1] > step.objective_value
        and step.accepted
        and np.array_equal(step.population[step.worst_index], mutation)
        and np.array_equal(step.point, best)
    ):
        raise ArithmeticError("Only the mutation should beat the worst member and replace it.")

    figure: Figure | None = None
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("controlled_random_search", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(
                f"The reflection {reflection} gives {step.trial_objectives[0]:g}, above {cutoff:g}."
            )
            print(f"Mutation scales both components by {factors[0]:.3f} and {factors[1]:.3f}.")
            print(f"The mutation {mutation} replaces the worst member. The best stays at {best}.")
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=13)):
                    figure = plt.figure(figsize=(10.5, 7.0))
                    _draw(figure, step, cutoff)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "controlled_random_search.png")
        if show_figures:
            plt.show(block=not keep_figures)
    except BaseException:
        if figure is not None:
            plt.close(figure)
        raise
    if figure is not None and not keep_figures:
        plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect one reflection and local mutation.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
