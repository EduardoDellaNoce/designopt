# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare three population searches on the Himmelblau function with its four minima.

Run from ``designoptpy``::

    python examples/optimization_algorithms/comparisons/point_population_search.py

Problem: minimize the Himmelblau function ``f(x) = (x1^2 + x2 - 11)^2 + (x1 + x2^2 - 7)^2`` on
the box ``[-4, 4]^2``. The initial design ``[-3, 0]`` is placed in the first population of each
search. The function has four minima with ``f = 0``: ``[3, 2]``,
``[-2.805118, 3.131313]``, ``[-3.779310, -3.283186]``, and ``[3.584428, -1.848127]``. The
smallest distance between two minima is about 3.89, so each well has a radius of more than 1.9.

Methods, in the order of the run:

- The genetic algorithm selects parents by fitness, recombines them (crossover), changes
  coordinates at random (mutation), and keeps the better designs. Lesson settings: 40 members,
  mutation rate 0.3, crossover rate 0.8.
- Differential evolution builds each trial from a donor ``x_r1 + F (x_r2 - x_r3)`` of three
  other members, mixes it with its target coordinate by coordinate (binomial recombination),
  and keeps the trial only when it is better. Lesson settings: 10 members, mutation factor
  ``F = 0.85``, crossover probability 0.52.
- Particle swarm optimization moves each particle with a velocity that combines its previous
  velocity (inertia ``w``), a pull toward its own best position (cognitive coefficient ``c1``),
  and a pull toward the best position of the swarm (social coefficient ``c2``). Lesson settings:
  10 particles, the Clerc-Kennedy constriction values ``w = 0.7298`` and
  ``c1 = c2 = 1.49618``, and a velocity limit of 0.125 of the box width (1 design unit).

Theory:

1. The function has four minima of equal value.
2. A population samples the whole box and can move between wells. It uses objective values
   only, no derivatives.
3. The random draws decide the well that a search ends in, so one seed shows one outcome. Each
   search creates its own generator from the same integer seed, so its result does not depend on
   the order of the searches.
4. The work per iteration is at most the population size (40, 10, and 10). The genetic algorithm
   evaluates only new proposals and reuses exact copies, about 23 designs per generation with the
   defaults. Equal iteration limits are therefore not equal work; the lesson prints the objective
   rows of each search.
5. The mutation rate, the constriction values, and the velocity limit illustrate the mechanisms.
   They were not tuned. The velocity limit bounds each jump between wells.
6. Swarm stability. With the random attraction ``phi = c1 R1 + c2 R2`` for uniform draws
   ``R1, R2`` in ``[0, 1]``, ``E(phi) = (c1 + c2) / 2`` and ``Var(phi) = (c1^2 + c2^2) / 12``.
   The mean and the spread of a particle with fixed best positions settle at one fixed point
   from every start exactly when
   ``(1 + w)(1 - w^2) > (1 + w) Var(phi) + (1 - w)(1 + w - E(phi))^2`` (order-2 stability,
   Poli 2009). When the strict inequality fails, contraction is not guaranteed. For
   ``c1 = c2 = c`` the test reduces to ``c < 12 (1 - w^2) / (7 - 5 w)``. The defaults satisfy
   it (``0.81 > 0.66``). ``w = 0.95, c1 = 0.9, c2 = 1.9`` violates it
   (``0.19 < 0.73``), so the spread stays large and only the velocity limit and the box bound
   the motion. ``swarm_order_two_terms`` of ``_point_lessons.py`` computes both sides.

Each run is checked with the shared lesson check of ``_point_lessons.py``: the original
function is evaluated again at the returned design, and the design is compared with the nearest
of the four minima.

What a run prints, saves, and shows: a call of :func:`run`, and also direct execution, prints
the lesson, the swarm stability line, one table row per method, the objective rows of each
search, and the elapsed time. It records the console output, two figures, and ``Results.json``
in a new ``RESULTS/point_population_search/<timestamp>`` folder below the current folder.
``search_paths.png`` compares the best designs on the objective contours.
Each detail panel scales the axes independently. Use the overview to compare distances and angles.
The start is the best initial member.
Arrows show the direction of long steps. The final marker shows the returned design.
``objective_error.png`` shows ``|f - f*|`` over the iterations. Then it shows the figures and
waits until their windows close. ``results_folder=None``, or the script option ``--no-save``,
writes no file. ``show_figures=False``, or ``--no-show``, shows no window.

Limits: a finite iteration limit can stop a search before the minimum; one seed shows one
outcome and does not rank the methods in general. "Feasible" in this lesson refers to the
bounds of the optimization problem only.

Interactive path, from a Python session started in ``designoptpy``::

    from examples.optimization_algorithms.comparisons.point_population_search import run
    result = run(results_folder=None, keep_figures=True)
    result.summaries[2].run.result.history[-1]   # the last particle-swarm record

Experiments: ``run(seed=7)`` draws other numbers; ``run(inertia=0.95, cognitive=0.9,
social=1.9)`` runs the unstable swarm; ``run(velocity_bounds=0.2)`` uses the library velocity
limit.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from contextlib import nullcontext
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.point import (
    DifferentialEvolutionOptions,
    GeneticAlgorithmOptions,
    OptimizationProblem,
    ParticleSwarmOptions,
    differential_evolution,
    genetic_algorithm,
    particle_swarm,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

if TYPE_CHECKING or __package__:
    from ._point_lessons import (
        PointLesson,
        PointLessonResult,
        finite_real,
        plot_point_lesson,
        point_run,
        point_run_record,
        print_point_lesson,
        summarize_point_result,
        swarm_order_two_terms,
    )
else:
    from _point_lessons import (
        PointLesson,
        PointLessonResult,
        finite_real,
        plot_point_lesson,
        point_run,
        point_run_record,
        print_point_lesson,
        summarize_point_result,
        swarm_order_two_terms,
    )

HIMMELBLAU_MINIMA: Final[tuple[tuple[float, float], ...]] = (
    (3.0, 2.0),
    (-2.805118086952745, 3.131312518250573),
    (-3.779310253377747, -3.2831859912861696),
    (3.5844283403304917, -1.8481265269644034),
)
"""The four minima of the Himmelblau function, each with the value zero.

Newton iteration on the gradient gives the three irrational minima to full float64 precision."""


def himmelblau(points: FloatArray) -> FloatArray:
    """Return ``(x1^2 + x2 - 11)^2 + (x1 + x2^2 - 7)^2`` for each design row of shape (n, 2).

    The values are nonnegative and zero at the four minima of :data:`HIMMELBLAU_MINIMA`.
    """
    x1, x2 = points[:, 0], points[:, 1]
    return (x1**2 + x2 - 11.0) ** 2 + (x1 + x2**2 - 7.0) ** 2


def _fraction(value: float, name: str) -> float:
    """Return a finite rate in ``[0, 1]`` as a built-in float.

    Raises
    ------
    TypeError
        If ``value`` is not a real number.
    ValueError
        If ``value`` is not finite or lies outside ``[0, 1]``.
    """
    real = finite_real(value, name)
    if not 0.0 <= real <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1].")
    return real


def _add_path_details(figure: Figure, result: PointLessonResult) -> None:
    """Keep the contour overview and draw each run separately at its own scale."""
    from matplotlib.lines import Line2D

    from designoptpy.core.plotting import NEUTRAL_COLOR, darker_color, is_light_color, item_color
    from designoptpy.point.plotting.base import FIELD_LINE_COLOR

    figure.set_size_inches(2 * figure.get_figwidth(), 2 * figure.get_figheight())
    grid = figure.add_gridspec(3, 2, height_ratios=(0.05, 1, 1))
    overview = figure.axes[0]
    overview.set_subplotspec(grid[2])
    figure.suptitle("Best design at each iteration")
    # Keep the contour map readable when several paths end at the same minimum.
    for line in overview.lines:
        if (line.get_gid() or "").startswith("search-path-"):
            line.set_marker("None")
            line.set_linewidth(1.0)
    starts = np.stack([s.run.path[0] for s in result.summaries])
    ends = np.stack([s.run.point for s in result.summaries])
    # The seed determines which methods, if any, share the same initial best member.
    shared = [
        summary.run.method
        for summary, start in zip(result.summaries, starts, strict=True)
        if np.count_nonzero(np.all(starts == start, axis=1)) > 1
    ]
    note = (
        "See the detail panels for short or overlapping paths. Each detail axis has its own scale."
    )
    if len(shared) == 3:
        note += "\nAll three methods start at the same design."
    elif len(shared) == 2:
        note += f"\n{shared[0]} and {shared[1]} start at the same design."
    subtitle = figure.add_subplot(grid[0, :])
    subtitle.set_axis_off()
    subtitle.text(0.5, 0.5, note, ha="center", va="center", color=NEUTRAL_COLOR, linespacing=1.5)
    for positions, marker, label in ((starts, "s", "start"), (ends, "D", "final design")):
        overview.plot(
            positions[:, 0],
            positions[:, 1],
            marker,
            label=label,
            markerfacecolor="none",
            markeredgecolor=NEUTRAL_COLOR,
            markersize=7,
            zorder=4,
            clip_on=False,
        )
    contours = Line2D([], [], color=FIELD_LINE_COLOR, linewidth=0.8, label="objective contours")
    overview.legend(
        handles=[contours, *overview.lines],
        title="Overview on objective contours",
        title_fontsize="large",
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncols=2,
    )
    for index, summary in enumerate(result.summaries):
        axes = figure.add_subplot(grid[index + 3])
        run = summary.run
        path = run.path
        color = item_color(index)
        stroke = darker_color(color, 0.65) if is_light_color(color) else color
        # A long step in one coordinate can hide nearly all motion in the other.
        points = np.vstack((path, run.point))
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        span = np.maximum(np.ptp(points, axis=0), 0.01)
        axes.set_xlim(center[0] - 0.6 * span[0], center[0] + 0.6 * span[0])
        axes.set_ylim(center[1] - 0.6 * span[1], center[1] + 0.6 * span[1])
        axes.set_box_aspect(1)
        axes.grid(True)
        axes.set_xlabel("$x_{1}$")
        axes.set_ylabel("$x_{2}$")
        axes.plot(path[:, 0], path[:, 1], ".-", color=stroke, linewidth=1.5)
        # Try alternate positions when two steps retrace the same route.
        occupied = [path[0]]
        for start, end in pairwise(path):
            step = end - start
            length = np.linalg.norm(step / span)
            if length < 0.18:
                continue
            for fraction in (0.6, 0.25, 0.75):
                position = start + fraction * step
                # Leave the cluster of short final steps clear.
                if np.linalg.norm((position - run.point) / span) < 0.12:
                    continue
                if any(np.linalg.norm((position - mark) / span) < 0.065 for mark in occupied):
                    continue
                occupied.append(position)
                axes.annotate(
                    "",
                    xy=position + 0.02 * step / length,
                    xytext=position - 0.035 * step / length,
                    arrowprops={
                        "arrowstyle": "-|>",
                        "color": stroke,
                        "shrinkA": 0,
                        "shrinkB": 0,
                        "mutation_scale": 15,
                    },
                )
                break
        axes.plot(*path[0], "s", color=color, markeredgecolor=stroke, markersize=9, label="start")
        axes.plot(
            *run.point,
            "D",
            color=NEUTRAL_COLOR,
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=1.1,
            zorder=5,
            label="final design",
        )
        axes.legend(
            title=run.method,
            title_fontsize="large",
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncols=2,
        )


def run(
    *,
    initial_design: Sequence[float] = (-3.0, 0.0),
    seed: int = 4,
    max_iterations: int = 30,
    feasibility_tolerance: float = 1e-6,
    genetic_algorithm_population_size: int = 40,
    mutation_rate: float = 0.3,
    crossover_rate: float = 0.8,
    differential_evolution_population_size: int = 10,
    mutation_factor: float = 0.85,
    crossover_probability: float = 0.52,
    particle_swarm_population_size: int = 10,
    inertia: float = 0.7298,
    cognitive: float = 1.49618,
    social: float = 1.49618,
    velocity_bounds: float = 0.125,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> PointLessonResult:
    """Run three population searches on the Himmelblau function and compare their results.

    Parameters
    ----------
    initial_design : sequence of float, default=(-3.0, 0.0)
        Design placed in the first population of every search: two finite values inside
        ``[-4, 4]^2``.
    seed : int, default=4
        Nonnegative integer seed. Each search creates its own generator from it, so the three
        streams are equal and independent of the call order. A shared Generator would break
        this, so it is not accepted.
    max_iterations : int, default=30
        Positive iteration (generation) limit of every search.
    feasibility_tolerance : float, default=1e-6
        Finite, nonnegative tolerance of the independent check.
    genetic_algorithm_population_size : int, default=40
        Positive population size of the genetic algorithm.
    mutation_rate : float, default=0.3
        Genetic-algorithm mutation rate in ``[0, 1]``.
    crossover_rate : float, default=0.8
        Genetic-algorithm crossover rate in ``[0, 1]``.
    differential_evolution_population_size : int, default=10
        Population size of differential evolution, at least 4 (the target and three other
        members).
    mutation_factor : float, default=0.85
        Differential-evolution mutation factor ``F`` in ``(0, 2]``.
    crossover_probability : float, default=0.52
        Differential-evolution crossover probability in ``[0, 1]``.
    particle_swarm_population_size : int, default=10
        Positive number of particles.
    inertia : float, default=0.7298
        Finite, nonnegative inertia weight ``w``.
    cognitive : float, default=1.49618
        Finite, nonnegative cognitive coefficient ``c1``, at most ``1e150``, so that the
        stability test can square it.
    social : float, default=1.49618
        Finite, nonnegative social coefficient ``c2``, at most ``1e150``, so that the
        stability test can square it.
    velocity_bounds : float, default=0.125
        Finite, positive velocity limit as a fraction of the box width; 0.125 is one design
        unit on the box ``[-4, 4]^2``. The library default is 0.2.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/point_population_search/<timestamp>`` run folder. A
        relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the Portable
        Network Graphics (PNG) files ``search_paths.png`` and ``objective_error.png``. Its last
        file is ``Results.json``, with the keywords of the call, the analytical minima, and one
        record per checked run. None writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows, and then it closes the figures.
    keep_figures : bool, default=False
        Keep the figures open as pyplot figures after the call. With ``show_figures``, the
        windows open without waiting. Without ``show_figures``, nothing is displayed until the
        caller calls ``matplotlib.pyplot.show()``. With ``results_folder=None`` and both options
        False, the call draws no figure.

    Returns
    -------
    PointLessonResult
        The lesson, one check per method in the order genetic algorithm, differential
        evolution, and particle swarm, and the elapsed time.

    Raises
    ------
    TypeError
        If a keyword has the wrong type, for example a Generator as ``seed``.
    ValueError
        If a keyword is outside its domain. The check runs before the run folder opens, so an
        invalid input creates no folder.

    Notes
    -----
    NumPy's global random state is not read or changed. The views are shown only after the run
    folder closes, because the run folder copies the console output of the whole process while
    it is open. An error while the views are drawn or saved closes them.
    """
    start_design = np.asarray(initial_design, dtype=np.float64)
    if (
        start_design.shape != (2,)
        or not np.all(np.isfinite(start_design))
        or np.any(np.abs(start_design) > 4.0)
    ):
        raise ValueError("initial_design must hold two finite values inside [-4, 4]^2.")
    validate_integer(seed, "seed", minimum=0)
    validate_integer(max_iterations, "max_iterations", minimum=1)
    if finite_real(feasibility_tolerance, "feasibility_tolerance") < 0.0:
        raise ValueError("feasibility_tolerance must be finite and nonnegative.")
    validate_integer(
        genetic_algorithm_population_size, "genetic_algorithm_population_size", minimum=1
    )
    validate_integer(
        differential_evolution_population_size, "differential_evolution_population_size", minimum=4
    )
    validate_integer(particle_swarm_population_size, "particle_swarm_population_size", minimum=1)
    for value, name in (
        (mutation_rate, "mutation_rate"),
        (crossover_rate, "crossover_rate"),
        (crossover_probability, "crossover_probability"),
    ):
        _fraction(value, name)
    if not 0.0 < finite_real(mutation_factor, "mutation_factor") <= 2.0:
        raise ValueError("mutation_factor must lie in (0, 2].")
    for value, name in ((inertia, "inertia"), (cognitive, "cognitive"), (social, "social")):
        if finite_real(value, name) < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    if finite_real(velocity_bounds, "velocity_bounds") <= 0.0:
        raise ValueError("velocity_bounds must be finite and positive.")
    genetic_options = GeneticAlgorithmOptions(
        max_iterations=max_iterations,
        population_size=genetic_algorithm_population_size,
        mutation_rate=mutation_rate,
        crossover_rate=crossover_rate,
        rng=seed,
    )
    evolution_options = DifferentialEvolutionOptions(
        max_iterations=max_iterations,
        population_size=differential_evolution_population_size,
        mutation_factor=mutation_factor,
        crossover_probability=crossover_probability,
        rng=seed,
    )
    swarm_options = ParticleSwarmOptions(
        max_iterations=max_iterations,
        population_size=particle_swarm_population_size,
        inertia=inertia,
        cognitive=cognitive,
        social=social,
        velocity_bounds=velocity_bounds,
        rng=seed,
    )
    terms = swarm_order_two_terms(inertia, cognitive, social)
    lesson = PointLesson(
        name="Himmelblau function, bounds only",
        problem=OptimizationProblem.from_bounds(
            himmelblau, start_design, [-4.0, -4.0], [4.0, 4.0], name="Himmelblau"
        ),
        reference_points=np.array(HIMMELBLAU_MINIMA),
        reference_objective=0.0,
    )
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("point_population_search", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(
            "Minimize the Himmelblau function (x1^2 + x2 - 11)^2 + (x1 + x2^2 - 7)^2 on "
            f"[-4, 4]^2 with {start_design.tolist()} in each first population; four minima "
            "with f = 0 at [3, 2], [-2.805, 3.131], [-3.779, -3.283], and [3.584, -1.848].",
            flush=True,
        )
        print(
            "The genetic algorithm recombines and mutates selected parents. Differential "
            "evolution adds a scaled difference of two members to a third. Particle swarm "
            "optimization pulls each particle toward its own and the swarm's best positions. "
            f"Each search draws from its own generator with the seed {seed}.",
            flush=True,
        )
        start = time.perf_counter()
        problem = lesson.problem
        genetic = genetic_algorithm(problem, options=genetic_options)
        evolution = differential_evolution(problem, options=evolution_options)
        if terms is None:
            stability = "|inertia| >= 1 is outside every stability region"
        else:
            left, right = terms
            verdict = (
                "the swarm contracts"
                if left > right
                else "outside the order-2 region; contraction is not guaranteed"
            )
            stability = (
                f"order-2 terms (1 + w)(1 - w^2) = {left:.4f} and (1 + w) Var(phi) + "
                f"(1 - w)(1 + w - E(phi))^2 = {right:.4f}: {verdict}"
            )
        print(
            f"Swarm settings: inertia {inertia}, cognitive {cognitive}, social {social}; "
            f"{stability}",
            flush=True,
        )
        swarm = particle_swarm(problem, options=swarm_options)
        results = (
            ("Genetic algorithm", genetic),
            ("Differential evolution", evolution),
            ("Particle swarm", swarm),
        )
        summaries = tuple(
            summarize_point_result(
                lesson, point_run(method, result), feasibility_tolerance=feasibility_tolerance
            )
            for method, result in results
        )
        elapsed = time.perf_counter() - start
        print_point_lesson(lesson, summaries)
        for method, result in results:
            print(
                f"{method}: {result.counts.objective} objective rows in "
                f"{result.n_iterations} iterations",
                flush=True,
            )
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        lesson_result = PointLessonResult(
            lesson=lesson, summaries=summaries, elapsed_seconds=elapsed
        )
        # Without a run folder and without a request to show or keep them, the figures are
        # not drawn.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib loads only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting import figure_style
            from designoptpy.core.plotting.figures import save_figure

            # Interactive mode (plt.ion(), for example in IPython with a window backend)
            # displays a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    figures.extend(plot_point_lesson(lesson, summaries))
                    _add_path_details(figures[0], lesson_result)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figures[0], archive.path / "search_paths.png")
                        save_figure(figures[1], archive.path / "objective_error.png")
                except BaseException:
                    for figure in figures:
                        plt.close(figure)
                    raise
        # The results file is the last result file of a saved run.
        if archive is not None:
            assert archive.path is not None
            write_run_results(
                archive.path,
                run_name="point_population_search",
                elapsed_seconds=elapsed,
                settings={
                    "initial_design": [float(value) for value in start_design],
                    "seed": int(seed),
                    "max_iterations": int(max_iterations),
                    "feasibility_tolerance": float(feasibility_tolerance),
                    "genetic_algorithm_population_size": int(genetic_algorithm_population_size),
                    "mutation_rate": float(mutation_rate),
                    "crossover_rate": float(crossover_rate),
                    "differential_evolution_population_size": int(
                        differential_evolution_population_size
                    ),
                    "mutation_factor": float(mutation_factor),
                    "crossover_probability": float(crossover_probability),
                    "particle_swarm_population_size": int(particle_swarm_population_size),
                    "inertia": float(inertia),
                    "cognitive": float(cognitive),
                    "social": float(social),
                    "velocity_bounds": float(velocity_bounds),
                },
                results={
                    "lesson": lesson.name,
                    "reference_points": lesson.reference_points,
                    "reference_objective": lesson.reference_objective,
                    "runs": [point_run_record(summary) for summary in summaries],
                },
            )
    if figures:
        import matplotlib.pyplot as plt

        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return lesson_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare three population searches on the Himmelblau function, record the run below "
            "RESULTS in the current folder, and show the search paths and objective errors."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
