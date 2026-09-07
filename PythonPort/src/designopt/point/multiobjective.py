"""Bounded nondominated population search for multiple objectives.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
from numpy.random import Generator, default_rng
from scipy.spatial import cKDTree

from designopt.point.options import ParetoSearchOptions
from designopt.point.problem import ConstraintValues, FloatArray, OptimizationProblem
from designopt.point.results import (
    EvaluationCounts,
    MultiobjectiveOptimizationResult,
    OptimizationStatus,
    ParetoIteration,
)


def pareto_search(
    problem: OptimizationProblem, *, options: ParetoSearchOptions | None = None
) -> MultiobjectiveOptimizationResult:
    """Approximate a bounded feasible Pareto front with elitist population search.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : ParetoSearchOptions | None
        Population size, generation budget, mutation scale, feasibility
        tolerance, archive tolerance, and generator controls;
        :class:`ParetoSearchOptions` defaults are used when omitted.

    Returns
    -------
    MultiobjectiveOptimizationResult
        Nondominated feasible designs/objectives, final population data,
        termination status, evaluation counts, and generation archive history.

    """

    options = ParetoSearchOptions() if options is None else options
    if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
        np.isfinite(problem.bounds.upper)
    ):
        raise ValueError("pareto_search requires finite bounds.")
    if problem.initial_design.shape[0] > options.population_size:
        raise ValueError("initial designs cannot exceed population_size.")
    generator = default_rng() if options.generator is None else options.generator
    population = _initial_population(problem, options.population_size, generator)
    objectives = _objective_values(problem, population)
    if objectives.shape[1] < 2:
        raise ValueError("pareto_search requires at least two objective columns.")
    constraints = _constraint_values(problem, population)
    objective_count = population.shape[0]
    constraint_count = population.shape[0] if problem.constraints is not None else 0
    archive_designs, archive_objectives = _update_archive(
        np.empty((0, problem.bounds.dimension)),
        np.empty((0, objectives.shape[1])),
        population,
        objectives,
        constraints,
        _constraint_tolerance(problem),
        options.front_tolerance,
        options.archive_size_limit,
    )
    history: list[ParetoIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    stall_iterations = 0
    offspring_size = (
        options.population_size if options.offspring_size is None else options.offspring_size
    )

    for iteration in range(1, options.max_iterations + 1):
        ranks, crowding = _constrained_ranking(
            objectives,
            constraints,
            _constraint_tolerance(problem),
            options.front_tolerance,
        )
        offspring = _offspring(
            problem,
            population,
            ranks,
            crowding,
            offspring_size,
            options,
            generator,
        )
        offspring_objectives = _objective_values(problem, offspring)
        if offspring_objectives.shape[1] != objectives.shape[1]:
            raise ValueError("objective column count changed between evaluations.")
        offspring_constraints = _constraint_values(problem, offspring)
        objective_count += offspring.shape[0]
        constraint_count += offspring.shape[0] if problem.constraints is not None else 0
        combined_population = np.vstack((population, offspring))
        combined_objectives = np.vstack((objectives, offspring_objectives))
        combined_constraints = ConstraintValues(
            np.vstack((constraints.inequality, offspring_constraints.inequality)),
            np.vstack((constraints.equality, offspring_constraints.equality)),
        )
        combined_ranks, combined_crowding = _constrained_ranking(
            combined_objectives,
            combined_constraints,
            _constraint_tolerance(problem),
            options.front_tolerance,
        )
        order = np.lexsort((-combined_crowding, combined_ranks))
        selected = order[: options.population_size]
        population = combined_population[selected].copy()
        objectives = combined_objectives[selected].copy()
        constraints = ConstraintValues(
            combined_constraints.inequality[selected],
            combined_constraints.equality[selected],
        )
        previous_front = archive_objectives.copy()
        archive_designs, archive_objectives = _update_archive(
            archive_designs,
            archive_objectives,
            offspring,
            offspring_objectives,
            offspring_constraints,
            _constraint_tolerance(problem),
            options.front_tolerance,
            options.archive_size_limit,
        )
        front_change = _front_change(previous_front, archive_objectives)
        stall_iterations = stall_iterations + 1 if front_change <= options.front_tolerance else 0
        feasible = constraints.feasible(_constraint_tolerance(problem))
        current_nondominated = np.zeros(population.shape[0], dtype=bool)
        if np.any(feasible):
            feasible_indices = np.flatnonzero(feasible)
            current_nondominated[feasible_indices] = nondominated_mask(
                objectives[feasible], tolerance=options.front_tolerance
            )
        history.append(
            ParetoIteration(
                iteration=iteration,
                population=population.copy(),
                population_objectives=objectives.copy(),
                population_violations=constraints.violation(),
                nondominated=current_nondominated,
                pareto_designs=archive_designs.copy(),
                pareto_objectives=archive_objectives.copy(),
            )
        )
        if (
            len(history) > 1
            and history[-2].iteration != 1
            and history[-2].iteration % options.history_stride
        ):
            del history[-2]
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break
        if stall_iterations >= options.max_stall_iterations and archive_designs.shape[0]:
            status = OptimizationStatus.CONVERGED
            message = "The nondominated archive remained within tolerance."
            break

    success = archive_designs.shape[0] > 0 and status is not OptimizationStatus.STOPPED
    if archive_designs.shape[0] == 0:
        status = OptimizationStatus.INFEASIBLE
        message = "No feasible point was found; the Pareto archive is empty."
    return MultiobjectiveOptimizationResult(
        problem=problem,
        pareto_designs=archive_designs,
        pareto_objectives=archive_objectives,
        status=status,
        success=success,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(
            objective=objective_count,
            constraints=constraint_count,
        ),
        final_population=population,
        final_population_objectives=objectives,
        final_population_constraints=constraints,
        initial_feasible_design=problem.initial_design.copy(),
        history=tuple(history),
    )


def nondominated_mask(objectives: object, *, tolerance: float = 0.0) -> np.ndarray:
    """Return the minimization nondominance mask for a sample-major objective matrix.

    Parameters
    ----------
    objectives : object
        Sample-major objective values, one objective per column.
    tolerance : float
        Nonnegative objective-space margin for dominance. Another row must be no
        worse by more than this margin in every objective and better by more
        than the margin in at least one objective to dominate a candidate.

    Returns
    -------
    np.ndarray
        One-dimensional Boolean mask with ``True`` for each nondominated input
        row and ``False`` for each dominated row.

    """

    values = np.asarray(objectives, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("objectives must be a nonempty sample-major matrix.")
    if not np.all(np.isfinite(values)):
        raise ValueError("objectives must contain only finite values.")
    if tolerance < 0.0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and nonnegative.")
    mask = np.ones(values.shape[0], dtype=bool)
    for index, candidate in enumerate(values):
        other = np.arange(values.shape[0]) != index
        # Exact weak dominance keeps the relation acyclic; tolerance only
        # controls how much strict improvement is significant.
        weakly_better = np.all(values[other] <= candidate, axis=1)
        strictly_better = np.any(values[other] < candidate - tolerance, axis=1)
        if np.any(weakly_better & strictly_better):
            mask[index] = False
    return mask


def _initial_population(
    problem: OptimizationProblem, population_size: int, generator: Generator
) -> FloatArray:
    """Construct the initial bounded population from supplied points or sampling."""
    remaining = population_size - problem.initial_design.shape[0]
    sampled = generator.uniform(
        problem.bounds.lower,
        problem.bounds.upper,
        size=(remaining, problem.bounds.dimension),
    )
    return problem.project(np.vstack((problem.initial_design, sampled)))


def _objective_values(problem: OptimizationProblem, points: FloatArray) -> FloatArray:
    """Evaluate and concatenate all objective columns for a population."""
    raw = np.asarray(problem.objective(points), dtype=np.float64)
    if raw.ndim == 1 and points.shape[0] == 1:
        raw = raw.reshape(1, -1)
    if raw.ndim != 2 or raw.shape[0] != points.shape[0]:
        raise ValueError("multiobjective functions must return one objective row per sample.")
    if not np.all(np.isfinite(raw)):
        raise ValueError("multiobjective function returned non-finite values.")
    return raw.copy()


def _constraint_values(problem: OptimizationProblem, points: FloatArray) -> ConstraintValues:
    """Evaluate and concatenate all constraint columns for a population."""
    return (
        ConstraintValues.empty(points.shape[0])
        if problem.constraints is None
        else problem.constraints.evaluate(points)
    )


def _constraint_tolerance(problem: OptimizationProblem) -> float:
    """Resolve the scalar feasibility tolerance from solver options."""
    return 0.0 if problem.constraints is None else problem.constraints.tolerance


def _offspring(
    problem: OptimizationProblem,
    population: FloatArray,
    ranks: np.ndarray,
    crowding: FloatArray,
    offspring_size: int,
    options: ParetoSearchOptions,
    generator: Generator,
) -> FloatArray:
    """Generate bounded offspring through selection, crossover, and mutation."""
    children = np.empty((offspring_size, problem.bounds.dimension), dtype=np.float64)
    for index in range(offspring_size):
        first = _tournament(ranks, crowding, generator)
        second = _tournament(ranks, crowding, generator)
        child = population[first].copy()
        if generator.random() < options.crossover_rate:
            factor = generator.random(problem.bounds.dimension)
            child = factor * population[first] + (1.0 - factor) * population[second]
        mutate = generator.random(problem.bounds.dimension) < options.mutation_rate
        if np.any(mutate):
            child[mutate] += generator.normal(
                0.0,
                options.mutation_scale * problem.bounds.width[mutate],
            )
        children[index] = child
    return problem.project(children)


def _tournament(ranks: np.ndarray, crowding: FloatArray, generator: Generator) -> int:
    """Select a tournament winner by rank and then crowding distance."""
    candidates = generator.integers(0, ranks.size, size=2)
    first, second = int(candidates[0]), int(candidates[1])
    if ranks[first] != ranks[second]:
        return first if ranks[first] < ranks[second] else second
    if crowding[first] != crowding[second]:
        return first if crowding[first] > crowding[second] else second
    return first if generator.random() < 0.5 else second


def _constrained_ranking(
    objectives: FloatArray,
    constraints: ConstraintValues,
    constraint_tolerance: float,
    front_tolerance: float,
) -> tuple[np.ndarray, FloatArray]:
    """Rank feasible points by dominance and infeasible points by violation."""
    feasible = constraints.feasible(constraint_tolerance)
    violation = constraints.violation(constraint_tolerance)
    ranks = np.empty(objectives.shape[0], dtype=np.int64)
    crowding = np.zeros(objectives.shape[0], dtype=np.float64)
    next_rank = 0
    if np.any(feasible):
        feasible_indices = np.flatnonzero(feasible)
        feasible_ranks = _nondominated_ranks(objectives[feasible], front_tolerance)
        ranks[feasible_indices] = feasible_ranks
        for rank in np.unique(feasible_ranks):
            members = feasible_indices[feasible_ranks == rank]
            crowding[members] = _crowding_distance(objectives[members])
        next_rank = int(np.max(feasible_ranks)) + 1
    infeasible_indices = np.flatnonzero(~feasible)
    if infeasible_indices.size:
        order = infeasible_indices[np.argsort(violation[infeasible_indices], kind="stable")]
        dense_rank = next_rank
        previous = -np.inf
        for index in order:
            if previous > -np.inf and not np.isclose(violation[index], previous):
                dense_rank += 1
            ranks[index] = dense_rank
            crowding[index] = -violation[index]
            previous = violation[index]
    return ranks, crowding


def _nondominated_ranks(objectives: FloatArray, tolerance: float) -> np.ndarray:
    """Assign successive Pareto-front ranks to objective rows."""
    remaining = np.arange(objectives.shape[0])
    ranks = np.empty(objectives.shape[0], dtype=np.int64)
    rank = 0
    while remaining.size:
        front = nondominated_mask(objectives[remaining], tolerance=tolerance)
        if not np.any(front):
            raise FloatingPointError("Pareto ranking failed to produce a removable front.")
        ranks[remaining[front]] = rank
        remaining = remaining[~front]
        rank += 1
    return ranks


def _crowding_distance(objectives: FloatArray) -> FloatArray:
    """Compute NSGA-II crowding distances independently within each front."""
    count, objective_count = objectives.shape
    if count <= 2:
        return np.full(count, np.inf, dtype=np.float64)
    distance = np.zeros(count, dtype=np.float64)
    for column in range(objective_count):
        order = np.argsort(objectives[:, column], kind="stable")
        distance[order[[0, -1]]] = np.inf
        span = objectives[order[-1], column] - objectives[order[0], column]
        if span > np.finfo(np.float64).eps:
            interior = order[1:-1]
            distance[interior] += (
                objectives[order[2:], column] - objectives[order[:-2], column]
            ) / span
    return distance


def _update_archive(
    archive_designs: FloatArray,
    archive_objectives: FloatArray,
    new_designs: FloatArray,
    new_objectives: FloatArray,
    new_constraints: ConstraintValues,
    constraint_tolerance: float,
    front_tolerance: float,
    archive_size_limit: int | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Merge candidates into the bounded nondominated archive."""
    feasible = new_constraints.feasible(constraint_tolerance)
    if not np.any(feasible):
        return archive_designs, archive_objectives
    designs = np.vstack((archive_designs, new_designs[feasible]))
    objectives = np.vstack((archive_objectives, new_objectives[feasible]))
    _, unique_indices = np.unique(np.hstack((designs, objectives)), axis=0, return_index=True)
    unique_indices.sort()
    designs = designs[unique_indices]
    objectives = objectives[unique_indices]
    keep = nondominated_mask(objectives, tolerance=front_tolerance)
    selected = np.flatnonzero(keep)
    if archive_size_limit is not None and selected.size > archive_size_limit:
        spacing = _crowding_distance(objectives[selected])
        selected = selected[np.argsort(-spacing, kind="stable")[:archive_size_limit]]
    return designs[selected].copy(), objectives[selected].copy()


def _front_change(previous: FloatArray, current: FloatArray) -> float:
    """Measure convergence from distances between successive Pareto fronts."""
    if previous.shape != current.shape or previous.size == 0:
        return np.inf
    forward = np.max(cKDTree(current).query(previous)[0])
    reverse = np.max(cKDTree(previous).query(current)[0])
    return float(max(forward, reverse))
