# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare local, sequential, and population searches on formula-based example problems.

The module provides reusable Rosenbrock, Himmelblau, and weighted
paraboloid problem definitions.
It runs a local search, a pattern-search and local-refinement
sequence, and a mixed-integer genetic algorithm.

Direct execution runs both workflows with their default settings. Each workflow call prints
its results and records this console output in its own new ``RESULTS/<workflow>/<timestamp>``
folder below the current folder: ``point_optimization`` for :func:`run` and
``point_optimization_run_constrained_workflows`` for :func:`run_constrained_workflows`.
``results_folder=None``, or the script option ``--no-save``, writes no file. The example draws
no figure.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from designoptpy.core.arrays import as_samples
from designoptpy.core.choices import parse_choice
from designoptpy.core.io import RunArchive
from designoptpy.point.adapters import ScipyMinimizeOptions
from designoptpy.point.benchmarks import rosenbrock
from designoptpy.point.methods.genetic_algorithm import GeneticAlgorithmOptions
from designoptpy.point.methods.pattern_search import PatternSearchOptions
from designoptpy.point.methods.quasi_newton import quasi_newton
from designoptpy.point.options import FeasibleStartOptions, LocalOptions
from designoptpy.point.problem import Bounds, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import OptimizationResult, SequentialOptimizationResult
from designoptpy.point.workflow_dispatch import solve

type ProblemFamily = Literal[
    "rosenbrock",
    "rosenbrock_constrained",
    "himmelblau",
    "himmelblau_constrained",
    "paraboloid_2d",
    "paraboloid_4d",
]
type FloatArray = NDArray[np.float64]


def himmelblau(points: FloatArray) -> FloatArray:
    """Return Himmelblau objective values for each two-variable design.

    The sum of two squared polynomial residuals is
    nonnegative and has four global minima with value zero.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Objective input coordinates, with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        One nonnegative objective value per row. The function has four global
        minima with value zero.

    Raises
    ------
    ValueError
        If ``points`` is not a two-column matrix.
    """

    samples = as_samples(points, name="points")
    if samples.ndim != 2 or samples.shape[1] != 2:
        raise ValueError("points must be a sample-major matrix with two columns")
    x_coordinate, y_coordinate = samples.T
    return np.asarray(
        (x_coordinate**2 + y_coordinate - 11.0) ** 2 + (x_coordinate + y_coordinate**2 - 7.0) ** 2,
        dtype=np.float64,
    )


def weighted_paraboloid(points: FloatArray) -> FloatArray:
    """Return weighted squared distances from the known two- or four-dimensional optimum.

    Positive weights make the objective nonnegative. It reaches zero only at the documented center.
    NumPy applies the same center and weight vectors to every sample row through
    broadcasting, which expands compatible length-one or missing array axes.
    Array arithmetic evaluates the complete batch together; this is vectorization.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2) or (n_samples, 4)
        Design points. The two-dimensional problem uses the first two centers
        and weights of the four-dimensional definition.

    Returns
    -------
    ndarray of shape (n_samples,)
        Weighted squared distance from the known optimum. The center is
        ``[1.5, 2.0]`` or ``[1.5, 2.0, 3.0, 4.0]`` and the corresponding
        weights are ``[1, 5]`` or ``[1, 5, 3, 2]``.

    Raises
    ------
    ValueError
        If ``points`` is not a matrix with two or four columns.
    """

    samples = as_samples(points, name="points")
    if samples.ndim != 2 or samples.shape[1] not in {2, 4}:
        raise ValueError("points must have two or four columns")
    center = np.array([1.5, 2.0, 3.0, 4.0])[: samples.shape[1]]
    weights = np.array([1.0, 5.0, 3.0, 2.0])[: samples.shape[1]]
    return np.sum(weights * (samples - center) ** 2, axis=1)


def make_problem(family: ProblemFamily) -> OptimizationProblem:
    """Create the selected bounded objective problem and its optional nonlinear constraints.

    The problem holds the objective, initial design, bounds, and descriptive name.
    For constrained variants, the function attaches inequality residuals
    whose nonpositive values identify feasible points.

    Parameters
    ----------
    family : {"rosenbrock", "rosenbrock_constrained", "himmelblau", \
              "himmelblau_constrained", "paraboloid_2d", "paraboloid_4d"}
        Objective family and, where available, whether its nonlinear
        inequality constraints should be included.

    Returns
    -------
    OptimizationProblem
        Fully specified objective, initial design, bounds, optional nonlinear
        constraints, and descriptive problem name.

    Notes
    -----
    A callback is a caller-supplied function invoked by another operation.
    Inequality callbacks follow the DesignOptPy convention ``c(x) <= 0``.
    Consequently the constrained Rosenbrock problem requires ``x[0] <= 0.5``;
    the constrained Himmelblau problem requires ``x[0] <= 0`` and ``x[1] <= 2``.
    """

    family = parse_choice(
        family,
        (
            "rosenbrock",
            "rosenbrock_constrained",
            "himmelblau",
            "himmelblau_constrained",
            "paraboloid_2d",
            "paraboloid_4d",
        ),
        name="family",
    )
    if family.startswith("rosenbrock"):

        def rosenbrock_inequality(points: FloatArray) -> FloatArray:
            """Return x0 - 0.5 as an (n_samples, 1) inequality matrix.

            Parameters
            ----------
            points : FloatArray
                Finite real design matrix of shape (n_samples, 2), one design per row.

            Returns
            -------
            FloatArray
                x0 - 0.5 as an (n_samples, 1) inequality matrix.

            Notes
            -----
            Nonpositive residuals enforce x0 <= 0.5.
            """
            return points[:, [0]] - 0.5

        constraints = (
            NonlinearConstraints(inequality=rosenbrock_inequality)
            if family.endswith("constrained")
            else None
        )
        return OptimizationProblem.from_bounds(
            rosenbrock,
            np.array([0.1, 0.5]),
            np.zeros(2),
            np.full(2, 1.5),
            constraints=constraints,
            name=family,
        )
    if family.startswith("himmelblau"):

        def himmelblau_inequalities(points: FloatArray) -> FloatArray:
            """Return [x0, x1 - 2] as an (n_samples, 2) inequality matrix.

            Parameters
            ----------
            points : FloatArray
                Finite real design matrix of shape (n_samples, 2), one design per row.

            Returns
            -------
            FloatArray
                [x0, x1 - 2] as an (n_samples, 2) inequality matrix.

            Notes
            -----
            Nonpositive residuals enforce x0 <= 0 and x1 <= 2.
            """
            return np.column_stack((points[:, 0], points[:, 1] - 2.0))

        constraints = (
            NonlinearConstraints(inequality=himmelblau_inequalities)
            if family.endswith("constrained")
            else None
        )
        return OptimizationProblem.from_bounds(
            himmelblau,
            np.array([-3.0, 0.0]),
            np.full(2, -4.0),
            np.full(2, 4.0),
            constraints=constraints,
            name=family,
        )
    dimension = 2 if family == "paraboloid_2d" else 4
    return OptimizationProblem.from_bounds(
        weighted_paraboloid,
        np.array([0.5, 1.5, 2.5, 3.5])[:dimension],
        np.array([0.0, 1.0, 2.0, 3.0])[:dimension],
        np.array([3.0, 3.0]) if dimension == 2 else np.array([3.0, 4.0, 5.0, 6.0]),
        name=family,
    )


def run(
    *, options: LocalOptions | None = None, results_folder: str | Path | None = "RESULTS"
) -> OptimizationResult:
    """Minimize bounded Rosenbrock and print the final local-search outcome.

    A quasi-Newton method approximates curvature from successive gradient changes.
    The function returns its final design, termination information, evaluation counts, and
    retained iterations.

    Parameters
    ----------
    options : LocalOptions, optional
        Local-search settings. Omitted allows 100 iterations with the solver's other defaults.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/point_optimization/<timestamp>`` run folder. A
        relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call. None writes no file.

    Returns
    -------
    OptimizationResult
        Final design, objective, termination, counts and retained iterations.

    Notes
    -----
    The function prints the termination status, solution, objective, and
    objective-evaluation count so the file is useful as an executable script.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("point_optimization", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        problem = OptimizationProblem(
            objective=rosenbrock,
            bounds=Bounds(np.array([-3.0, -3.0]), np.array([3.0, 3.0])),
            initial_design=np.array([[-1.5, 1.5]]),
            name="Rosenbrock",
        )
        result = quasi_newton(
            problem, options=LocalOptions(max_iterations=100) if options is None else options
        )
        print(result.status.value, result.point, result.objective_value, result.counts.objective)
    return result


def run_constrained_workflows(
    *,
    search_options: PatternSearchOptions | None = None,
    refinement_options: ScipyMinimizeOptions | None = None,
    population_options: GeneticAlgorithmOptions | None = None,
    results_folder: str | Path | None = "RESULTS",
) -> tuple[SequentialOptimizationResult, OptimizationResult]:
    """Print and return a sequential constrained search and a mixed-integer genetic search.

    The function searches a quadratic objective with pattern search, then refines the search result
    with SciPy Sequential Least Squares Programming (SLSQP) through the ``refinement`` option of
    ``solve``. Both phases recover a feasible start and return the best retained feasible design.
    The function solves a second quadratic objective with a genetic algorithm whose first variable
    is integral. Its random generator starts from a fixed seed, so the result repeats. The
    defaults are the default settings of each solver, so each phase runs until its own stopping
    rules end it. The returned phase statuses are therefore those of complete solver runs.
    The function prints both final designs, their objectives, and the phase statuses.

    Parameters
    ----------
    search_options : PatternSearchOptions, optional
        Initial pattern-search settings. Omitted uses ``PatternSearchOptions()``: 100
        iterations and 10,000 objective evaluations at most.
    refinement_options : ScipyMinimizeOptions, optional
        Local-refinement settings. Omitted selects SLSQP with the SciPy default iteration
        limit.
    population_options : GeneticAlgorithmOptions, optional
        Mixed-integer population-search settings. Omitted uses ``GeneticAlgorithmOptions``
        with its defaults (100 iterations of 40 members) and random seed 42. Smaller budgets,
        such as ``PatternSearchOptions(max_iterations=5)`` and
        ``GeneticAlgorithmOptions(max_iterations=5, population_size=8, rng=42)``, give a
        shorter run, but they can stop a phase before its own stopping rules and lower the
        solution quality.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/point_optimization_run_constrained_workflows/
        <timestamp>`` run folder. A relative path starts at the current folder. The run folder
        receives ``Console Output.txt``, a copy of the console output of the call. None writes
        no file.

    Returns
    -------
    hybrid : SequentialOptimizationResult
        Both search and refinement outcomes, logs and counts.
    population : OptimizationResult
        Genetic-algorithm outcome; the first design coordinate is integral.

    Notes
    -----
    The refinement workflow returns the refinement design only when it qualifies and costs no
    more than a qualified search design. ``hybrid.returned_phase`` names the returned phase.
    Inspect the status of each phase before using the final point.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(
            "point_optimization_run_constrained_workflows", results_folder=Path(results_folder)
        )
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)

        def constrained_bowl(points: FloatArray) -> FloatArray:
            """Return squared distance to [0.25, 0.25] as an (n_samples,) objective vector.

            Parameters
            ----------
            points : FloatArray
                Finite real design matrix of shape (n_samples, 2), one design per row.

            Returns
            -------
            FloatArray
                squared distance to [0.25, 0.25] as an (n_samples,) objective vector.
            """
            return (points[:, 0] - 0.25) ** 2 + (points[:, 1] - 0.25) ** 2

        def bowl_inequality(points: FloatArray) -> FloatArray:
            """Return x0 + x1 - 0.75 as an (n_samples, 1) inequality matrix.

            Parameters
            ----------
            points : FloatArray
                Finite real design matrix of shape (n_samples, 2), one design per row.

            Returns
            -------
            FloatArray
                x0 + x1 - 0.75 as an (n_samples, 1) inequality matrix.

            Notes
            -----
            Nonpositive residuals retain designs at or below the diagonal constraint line.
            """
            return points[:, [0]] + points[:, [1]] - 0.75

        constrained = OptimizationProblem.from_bounds(
            objective=constrained_bowl,
            initial_design=np.array([0.9, 0.9]),
            lower=np.zeros(2),
            upper=np.ones(2),
            constraints=NonlinearConstraints(inequality=bowl_inequality),
            name="constrained_bowl",
        )
        hybrid = solve(
            constrained,
            "pattern-search",
            options=PatternSearchOptions() if search_options is None else search_options,
            refinement="scipy-minimize",
            refinement_options=(
                ScipyMinimizeOptions(method="SLSQP")
                if refinement_options is None
                else refinement_options
            ),
            log_evaluations=True,
            feasible_start=FeasibleStartOptions(),
            return_best_feasible=True,
        )
        if not isinstance(hybrid, SequentialOptimizationResult):
            raise TypeError("a refinement phase must return SequentialOptimizationResult")

        def mixed_integer_bowl(points: FloatArray) -> FloatArray:
            """Return squared distance to [2, 0.2] as an (n_samples,) objective vector.

            Parameters
            ----------
            points : FloatArray
                Finite real design matrix of shape (n_samples, 2), one design per row.

            Returns
            -------
            FloatArray
                squared distance to [2, 0.2] as an (n_samples,) objective vector.

            Notes
            -----
            The solver separately enforces integrality of the first coordinate.
            """
            return (points[:, 0] - 2.0) ** 2 + (points[:, 1] - 0.2) ** 2

        mixed_integer = OptimizationProblem.from_bounds(
            objective=mixed_integer_bowl,
            initial_design=np.array([0.0, 0.8]),
            lower=np.array([0.0, 0.0]),
            upper=np.array([4.0, 1.0]),
            integer_variables=np.array([0]),
            name="mixed_integer_bowl",
        )
        population = solve(
            mixed_integer,
            "genetic-algorithm",
            options=(
                GeneticAlgorithmOptions(rng=42)
                if population_options is None
                else population_options
            ),
            feasible_start=FeasibleStartOptions(),
        )
        if not isinstance(population, OptimizationResult):
            raise TypeError("a scalar solver must return OptimizationResult")
        print(
            "hybrid",
            hybrid.point,
            hybrid.objective_value,
            "phases",
            hybrid.search_result.status.value,
            hybrid.refinement_result.status.value,
            "returned phase",
            hybrid.returned_phase,
        )
        print("mixed integer", population.point, population.objective_value)
    return hybrid, population


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run the local and the constrained workflows and record each run below RESULTS in "
            "the current folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    results_folder = None if parser.parse_args().no_save else "RESULTS"
    # Each workflow records its console output in its own run folder.
    run(results_folder=results_folder)
    run_constrained_workflows(results_folder=results_folder)
