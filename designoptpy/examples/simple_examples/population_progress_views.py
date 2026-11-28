# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Replay four population searches in the population progress views, stage by stage.

Run from designoptpy with ``python examples/simple_examples/population_progress_views.py``.

The lesson runs four population searches with eight members each and a fixed number of
iterations, then draws six library views:

- The genetic algorithm, differential evolution, and particle swarm optimization on the
  Himmelblau function ``(x1^2 + x2 - 11)^2 + (x1 + x2^2 - 7)^2`` in ``[-4, 4]^2``. It has four
  minima with the value 0.
- Differential evolution on the three-variable sphere ``sum((x - [1, -1, 0.5])^2)`` in
  ``[-2, 2]^3``, with the minimum ``[1, -1, 0.5]``.

Each search starts from an empty initial design, so the solver samples its first population,
and creates its own generator from the seed. The convergence test of every search is replaced
by one that never passes (``_never_converged``), so every search records exactly
``max_iterations`` iterations; each record is one slider position.

The views, in this order:

1. Genetic-algorithm stages (``plot_population_progress(..., stage="genetic_algorithm")``):
   fitness-based parent selection, crossover, mutation, and survivor selection.
2. Differential-evolution stages (``stage="differential_evolution"``): donor selection, the
   donor vectors ``x_r1 + F (x_r2 - x_r3)``, binomial recombination, and selection.
3. Particle-swarm state (``stage="particle_swarm"``): positions, personal and swarm best
   positions, and velocity arrows.
4. The algorithm-independent current and next population of the swarm (``stage="none"``).
5. The population on the objective contours beside the best-objective history
   (``plot_objective_value_progress_nd``), for the two-variable differential evolution.
6. The same view for the three-variable sphere: one panel per variable pair, without contours.

Theory: a population solver changes many designs per iteration. Each panel shows a projection
on two coordinates, so more variables need one panel per pair. The stage panels show how each
algorithm builds its next population. The views replay the saved records; only the contours
evaluate the objective again, outside the solver counts. The Himmelblau function has four
minima, so the searches can end in different minima.

What a run prints, saves, and shows: a call of :func:`run`, and also direct execution, prints
each search (status, iterations, best design, objective, and nearest reference). It records the
console output in ``Console Output.txt`` and saves the six views as Portable Network Graphics
(PNG) files in a new ``RESULTS/population_progress_views/<timestamp>`` folder below the current
folder: ``genetic_algorithm_progress.png``, ``differential_evolution_progress.png``,
``particle_swarm_progress.png``, ``population_progress.png``, ``objective_progress_2d.png``, and
``objective_progress_3d.png``. Then it shows the views and waits until their windows close. When
the views are shown or kept with ``animate=True``, each view has a slider that steps through the
saved iterations; such a view is saved at its displayed frame, the last one, and the slider is
part of the image. ``results_folder=None``, or the script option ``--no-save``, writes no file.
``show_figures=False``, or ``--no-show``, shows no window. The lesson writes no other result
file.

Interactive path, from a Python session started in ``designoptpy``::

    from examples.simple_examples.population_progress_views import run
    result = run(results_folder=None, keep_figures=True)   # move the sliders
    result.particle_swarm.history[-1]

"Feasible" in this lesson refers to the bounds of the optimization problems only.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive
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
from designoptpy.point.methods.population import PopulationState
from designoptpy.point.results import PopulationOptimizationResult

if TYPE_CHECKING:
    from designoptpy.point.plotting import AnimationController, PlotResult

if TYPE_CHECKING or __package__:
    from .point_population_search import HIMMELBLAU_MINIMA, himmelblau
else:
    from point_population_search import HIMMELBLAU_MINIMA, himmelblau

SPHERE_CENTER: Final[tuple[float, float, float]] = (1.0, -1.0, 0.5)
"""Minimum of the three-variable sphere of the lesson, with the value 0."""


def sphere(points: FloatArray) -> FloatArray:
    """Return the squared distance of each design row to :data:`SPHERE_CENTER`.

    Parameters
    ----------
    points : FloatArray
        Finite design matrix of shape (n_samples, 3).

    Returns
    -------
    FloatArray
        ``sum((x - [1, -1, 0.5])^2)``, shape (n_samples,), zero at the center.
    """
    return np.sum((points - np.array(SPHERE_CENTER)) ** 2, axis=1)


def _never_converged(state: PopulationState) -> bool:
    """Return False for every population, so a search always runs its iteration limit.

    Parameters
    ----------
    state : PopulationState
        Read-only state of the current population; not read.

    Returns
    -------
    bool
        Always False.

    Notes
    -----
    The population searches call their convergence function after each iteration. This one
    disables the test, so every search records ``max_iterations`` iterations and every view
    has the same number of slider positions. A real study keeps the default test.
    """
    del state
    return False


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PopulationProgressViews(ImmutableArrayRecord):
    """Store the four searches of the lesson and the kept views.

    Attributes
    ----------
    genetic_algorithm, differential_evolution, particle_swarm : PopulationOptimizationResult
        The three searches on the Himmelblau function.
    differential_evolution_3d : PopulationOptimizationResult
        Differential evolution on the three-variable sphere.
    views : tuple[PlotResult | AnimationController, ...]
        The six drawn views when ``keep_figures`` is True, else empty. A view with a slider is
        an ``AnimationController``; keep it referenced so that the slider keeps working.
    """

    genetic_algorithm: PopulationOptimizationResult = field(metadata={"immutable": "opaque"})
    differential_evolution: PopulationOptimizationResult = field(metadata={"immutable": "opaque"})
    particle_swarm: PopulationOptimizationResult = field(metadata={"immutable": "opaque"})
    differential_evolution_3d: PopulationOptimizationResult = field(
        metadata={"immutable": "opaque"}
    )
    views: tuple[PlotResult | AnimationController, ...] = field(
        default=(), metadata={"immutable": "opaque"}
    )


def _print_search(name: str, result: PopulationOptimizationResult, references: FloatArray) -> None:
    """Print the status, iterations, best design, objective, and nearest reference of a search.

    Parameters
    ----------
    name : str
        Display name of the search.
    result : PopulationOptimizationResult
        Search result.
    references : FloatArray
        Known minima, one per row.

    Returns
    -------
    None
        The function prints one line with ``flush=True``.
    """
    point = np.asarray(result.point, dtype=np.float64)
    distances = np.linalg.norm(references - point, axis=1)
    nearest = references[int(np.argmin(distances))]
    print(
        f"{name}: status {result.status.value}; iterations {result.n_iterations}; best design "
        "[" + ", ".join(f"{value:.4g}" for value in point) + "]; objective "
        f"{result.objective_value:.4g}; nearest reference "
        "[" + ", ".join(f"{value:.4g}" for value in nearest) + "] at distance "
        f"{float(np.min(distances)):.3g}",
        flush=True,
    )


def run(
    *,
    max_iterations: int = 12,
    seed: int = 5,
    animate: bool = True,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> PopulationProgressViews:
    """Run four population searches and replay them in six progress views.

    Parameters
    ----------
    max_iterations : int, default=12
        Positive number of iterations of every search; each iteration is one slider position.
    seed : int, default=5
        Nonnegative integer seed. Each search creates its own generator from it, so its result
        does not depend on the order of the searches.
    animate : bool, default=True
        Give the views a slider when they are shown or kept. Saved files show the displayed
        frame, the last. Without ``show_figures`` and ``keep_figures``, the views are static.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/population_progress_views/<timestamp>`` run folder.
        A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the six Portable
        Network Graphics (PNG) files named in the module docstring. None writes no file.
    show_figures : bool, default=True
        Show the views after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows, and then it closes the views.
    keep_figures : bool, default=False
        Keep the views open after the call and return them in ``views``. With ``show_figures``,
        the windows open without waiting. Without ``show_figures``, nothing is displayed until
        the caller calls ``matplotlib.pyplot.show()``. With ``results_folder=None`` and both
        options False, the call draws no view.

    Returns
    -------
    PopulationProgressViews
        The four search results and, with ``keep_figures``, the six views.

    Raises
    ------
    TypeError
        If ``max_iterations`` or ``seed`` is not an integer or ``animate`` is not a Boolean.
    ValueError
        If ``max_iterations`` is not positive or ``seed`` is negative. The check runs before
        the run folder opens, so an invalid input creates no folder.

    Notes
    -----
    NumPy's global random state is not read or changed. The views are shown only after the run
    folder closes, because the run folder copies the console output of the whole process while
    it is open. An error while the views are drawn or saved closes them.
    """
    validate_integer(max_iterations, "max_iterations", minimum=1)
    validate_integer(seed, "seed", minimum=0)
    if not isinstance(animate, (bool, np.bool_)):
        raise TypeError("animate must be a Boolean.")
    genetic_options = GeneticAlgorithmOptions(
        max_iterations=max_iterations, population_size=8, rng=seed
    )
    evolution_options = DifferentialEvolutionOptions(
        max_iterations=max_iterations, population_size=8, rng=seed
    )
    swarm_options = ParticleSwarmOptions(max_iterations=max_iterations, population_size=8, rng=seed)
    himmelblau_problem = OptimizationProblem.from_bounds(
        himmelblau, np.empty((0, 2)), [-4.0, -4.0], [4.0, 4.0], name="Himmelblau"
    )
    sphere_problem = OptimizationProblem.from_bounds(
        sphere, np.empty((0, 3)), [-2.0, -2.0, -2.0], [2.0, 2.0, 2.0], name="sphere"
    )
    minima = np.array(HIMMELBLAU_MINIMA)
    views: list[PlotResult | AnimationController] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("population_progress_views", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        genetic = genetic_algorithm(
            himmelblau_problem, options=genetic_options, convergence_function=_never_converged
        )
        _print_search("Genetic algorithm on Himmelblau", genetic, minima)
        evolution = differential_evolution(
            himmelblau_problem, options=evolution_options, convergence_function=_never_converged
        )
        _print_search("Differential evolution on Himmelblau", evolution, minima)
        swarm = particle_swarm(
            himmelblau_problem, options=swarm_options, convergence_function=_never_converged
        )
        _print_search("Particle swarm on Himmelblau", swarm, minima)
        evolution_3d = differential_evolution(
            sphere_problem, options=evolution_options, convergence_function=_never_converged
        )
        _print_search(
            "Differential evolution on the sphere", evolution_3d, np.array([SPHERE_CENTER])
        )
        # Without a run folder and without a request to show or keep them, the views are not
        # drawn.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a view is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting import figure_style
            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.point.plotting import (
                AnimationController,
                plot_objective_value_progress_nd,
                plot_population_progress,
            )

            # A slider needs a window: a view that is only saved is drawn static.
            slider = bool(animate) and (show_figures or keep_figures)
            # Interactive mode (plt.ion(), for example in IPython with a window backend)
            # displays a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    views.append(
                        plot_population_progress(genetic, stage="genetic_algorithm", animate=slider)
                    )
                    views.append(
                        plot_population_progress(
                            evolution, stage="differential_evolution", animate=slider
                        )
                    )
                    views.append(
                        plot_population_progress(swarm, stage="particle_swarm", animate=slider)
                    )
                    views.append(plot_population_progress(swarm, stage="none", animate=slider))
                    views.append(
                        plot_objective_value_progress_nd(
                            evolution, algorithm="Differential evolution", animate=slider
                        )
                    )
                    views.append(
                        plot_objective_value_progress_nd(
                            evolution_3d,
                            algorithm="Differential evolution",
                            show_contour=False,
                            animate=slider,
                        )
                    )
                    if archive is not None:
                        assert archive.path is not None
                        for view, name in zip(
                            views,
                            (
                                "genetic_algorithm_progress",
                                "differential_evolution_progress",
                                "particle_swarm_progress",
                                "population_progress",
                                "objective_progress_2d",
                                "objective_progress_3d",
                            ),
                            strict=True,
                        ):
                            save_figure(view.figure, archive.path / f"{name}.png")
                except BaseException:
                    for view in views:
                        if isinstance(view, AnimationController):
                            view.close()
                        else:
                            plt.close(view.figure)
                    raise
    if views:
        import matplotlib.pyplot as plt

        from designoptpy.point.plotting import AnimationController

        if show_figures:
            # A blocking show returns when the user closes the windows. The local list keeps
            # the controllers referenced, so their sliders work while the windows are open.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for view in views:
                if isinstance(view, AnimationController):
                    view.close()
                else:
                    plt.close(view.figure)
    return PopulationProgressViews(
        genetic_algorithm=genetic,
        differential_evolution=evolution,
        particle_swarm=swarm,
        differential_evolution_3d=evolution_3d,
        views=tuple(views) if keep_figures else (),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Replay four population searches in six progress views, record the run below "
            "RESULTS in the current folder, and show the views with their sliders."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
