# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Build literal optimization records for isolated drawing routine tests.

The records separate rendering behavior from solver execution.
Two controlled population transitions include distinct proposals and survivor masks.
Gradient, constrained, and sparse traces keep known coordinates, vectors, and iteration numbers.
The controlled prediction model returns a known Gaussian predictive mean and standard deviation.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.point.methods.bayesian_optimization import (
    BayesianIteration,
    GaussianProcessPrediction,
)
from designoptpy.point.methods.differential_evolution import DifferentialEvolutionIteration
from designoptpy.point.methods.genetic_algorithm import GeneticIteration
from designoptpy.point.methods.particle_swarm import ParticleSwarmIteration
from designoptpy.point.problem import ConstraintValues, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import (
    BayesianOptimizationResult,
    ConstrainedIteration,
    EvaluationCounts,
    GradientIteration,
    GradientOptimizationResult,
    IterationRecord,
    LineSearchIteration,
    LineSearchResult,
    OptimizationResult,
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
)


def population_stage_result(kind: str, dimension: int = 2) -> PopulationOptimizationResult:
    """Create two explicit transitions with mixed proposal and survivor masks.

    Parameters
    ----------
    kind : str
        Stage type: differential_evolution, genetic_algorithm, or particle_swarm.
    dimension : int
        Positive number of design coordinates; stage drawing tests normally use two
        or three.

    Returns
    -------
    PopulationOptimizationResult
        Literal population transitions with aligned objective values and survivor
        evidence.

    Notes
    -----
    Literal masks distinguish proposed coordinates from the candidates retained by
    each generation.

    The masks are literal drawing evidence, not simulated optimizer decisions. The
    same six members support two distinct transitions and all three supported stage
    families.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        np.full(dimension, 0.5),
        -np.ones(dimension),
        np.ones(dimension),
    )
    initial = np.tile(np.array([[0.8], [0.4], [0.6], [-0.4], [-0.6], [-0.8]]), (1, dimension))
    mask = np.array([True, False, True, False, True, False])
    records = []
    previous = initial
    for iteration in (1, 2):
        population = previous / 2.0
        common = dict(
            iteration=iteration,
            starting_population=previous,
            point=population[1],
            objective_value=float(np.sum(population[1] ** 2)),
            population=population,
            population_objectives=np.sum(population**2, axis=1),
        )
        record: PopulationIteration
        if kind == "differential_evolution":
            # Coordinate mask: every row takes its forced coordinate 0 from the donor.
            coordinate_mask = np.zeros((6, dimension), dtype=bool)
            coordinate_mask[:, 0] = True
            record = DifferentialEvolutionIteration(
                **common,
                donor_indices=np.array(
                    [[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 0], [5, 0, 1], [0, 1, 2]]
                ),
                donor_vectors=previous * 0.75,
                trial_vectors=population,
                recombination_factors=np.where(coordinate_mask, 0.25, 0.75),
                recombination_mask=coordinate_mask,
                forced_coordinates=np.zeros(6, dtype=np.int64),
                accepted=mask,
            )
        elif kind == "genetic_algorithm":
            record = GeneticIteration(
                **common,
                fitness=np.array([0.2, 1.0, 0.6, 1.0, 0.6, 0.2]),
                parent_indices=np.array([[0, 1], [2, 3], [4, 5]]),
                crossover_factors=np.array([0.1, 0.8, 0.2]),
                crossover_is_offspring=np.ones(6, dtype=bool),
                offspring=previous * 0.75,
                mutation_factors=np.array([0.1, 0.8, 0.2, 0.9, 0.3, 0.7]),
                mutation_is_mutated=mask,
                mutated=population,
                evaluation_is_reused=np.zeros(6, dtype=bool),
                survivor_is_new=mask,
                population_age=np.array([1, 2, 1, 2, 1, 2]),
            )
        elif kind == "particle_swarm":
            record = ParticleSwarmIteration(
                **common,
                velocities=population - previous,
                starting_personal_best_positions=previous,
                starting_global_best_position=previous[1],
                personal_best=population,
                personal_best_objectives=np.sum(population**2, axis=1),
                improved=mask,
            )
        else:
            raise ValueError("kind must select a supported stage fixture")
        records.append(record)
        previous = population
    return PopulationOptimizationResult(
        problem=problem,
        point=previous[1],
        objective_value=float(np.sum(previous[1] ** 2)),
        status=OptimizationStatus.MAX_ITERATIONS,
        success=False,
        message="controlled trace",
        n_iterations=2,
        counts=EvaluationCounts(),
        initial_point=initial[1],
        initial_objective_value=float(np.sum(initial[1] ** 2)),
        history=tuple(records),
        initial_population=initial,
        initial_population_objectives=np.sum(initial**2, axis=1),
        final_population=previous,
        final_population_objectives=np.sum(previous**2, axis=1),
    )


class ControlledSurrogate:
    """Return known prediction values for isolated drawing routine traces."""

    def predict(
        self, points: ArrayLike, *, uncertainty_kind: Literal["response", "latent"] = "response"
    ) -> GaussianProcessPrediction:
        """Return zero means and unit deviation aligned with query rows.

        Parameters
        ----------
        points : ArrayLike
            Real query rows, converted to a two-dimensional array. Each row receives one
            predictive mean and deviation.
        uncertainty_kind : {"response", "latent"}, default="response"
            Prediction uncertainty label forwarded unchanged.

        Returns
        -------
        GaussianProcessPrediction
            One zero mean and unit standard deviation per query row, with the requested
            uncertainty label.

        Notes
        -----
        The prediction is deliberately independent of coordinates. Zero mean and unit
        deviation make acquisition and uncertainty artists independently predictable.

        The literal output is ``GaussianProcessPrediction(np.zeros(query.shape[0]),
        np.ones(query.shape[0]), uncertainty_kind=uncertainty_kind)``.
        """
        query = np.atleast_2d(np.asarray(points, dtype=float))
        return GaussianProcessPrediction(
            np.zeros(query.shape[0]), np.ones(query.shape[0]), uncertainty_kind=uncertainty_kind
        )


def bayesian_stage_result() -> BayesianOptimizationResult:
    """Create initial design of experiments (DOE) and two distinct
    acquisition/evaluation trace frames.

    This function takes no arguments.

    Returns
    -------
    BayesianOptimizationResult
        Initial samples and two acquisition/evaluation transitions with their
        controlled prediction models.

    Notes
    -----
    Keep initial samples separate from later evaluations so each acquisition frame
    has an unambiguous model context.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.25) ** 2,
        [[0.0]],
        [-1.0],
        [1.0],
    )
    points = np.array([[-0.5], [0.0], [0.5], [0.25], [0.125]])
    objectives = np.array([0.5625, 0.0625, 0.0625, 0.0, 0.015625])
    model = ControlledSurrogate()
    history = tuple(
        BayesianIteration(
            iteration=iteration,
            point=np.array([0.25]),
            objective_value=0.0,
            exploration=0.2,
            trial_points=np.array([[-0.25], [0.75]]),
            candidate_points=points[offset : offset + 1],
            predicted_improvement=np.array([0.4]),
            evaluated_points=points[offset : offset + 1],
            evaluated_objectives=objectives[offset : offset + 1],
            surrogate=model,
            previous_surrogate=model,
            previous_best_value=0.0625 if iteration == 1 else 0.0,
            evaluation_offset=offset,
        )
        for iteration, offset in ((1, 3), (2, 4))
    )
    return BayesianOptimizationResult(
        problem=problem,
        point=np.array([0.25]),
        objective_value=0.0,
        status=OptimizationStatus.MAX_ITERATIONS,
        success=False,
        message="controlled trace",
        n_iterations=2,
        counts=EvaluationCounts(),
        initial_point=np.array([0.0]),
        initial_objective_value=0.0625,
        history=history,
        evaluated_points=points,
        evaluated_objectives=objectives,
        evaluated_constraints=ConstraintValues.empty(5),
        selected_observation_index=3,
        surrogate=model,
        initial_surrogate=model,
        initial_points=points[:3],
        useful_completion=True,
    )


def quadratic_problem(dimension: int, *, constrained: bool = False) -> OptimizationProblem:
    """Return the sum of squares on [-1, 1] per coordinate, starting at 0.8 in each
    coordinate.

    Parameters
    ----------
    dimension : int
        Positive number of design coordinates; stage drawing tests normally use two
        or three.
    constrained : bool
        True adds x0 + x1 <= 0.75 and x0 = x1; this form requires at least two
        coordinates.

    Returns
    -------
    OptimizationProblem
        Controlled problem with the stated objective, coordinate domain, and
        optional constraints.

    Notes
    -----
    The constrained form adds the inequality x0 + x1 - 0.75 <= 0 and the equality x0
    - x1 = 0.
    """
    constraints = None
    if constrained:
        constraints = NonlinearConstraints(
            inequality=lambda points: points[:, [0]] + points[:, [1]] - 0.75,
            equality=lambda points: points[:, [0]] - points[:, [1]],
        )
    return OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        np.full(dimension, 0.8),
        -np.ones(dimension),
        np.ones(dimension),
        constraints=constraints,
    )


def gradient_trace_result(
    dimension: int = 2, *, unavailable_objective: bool = False
) -> GradientOptimizationResult:
    """Return two gradient steps from 0.8 to 0.5 to 0.2 in every coordinate.

    Parameters
    ----------
    dimension : int
        Positive number of design coordinates; stage drawing tests normally use two
        or three.
    unavailable_objective : bool
        True stores None for the second line-search trial objective to model
        unavailable evidence.

    Returns
    -------
    GradientOptimizationResult
        Literal gradient history with known designs, objective values, and
        derivative evidence.

    Notes
    -----
    Both records keep the same two-trial line search. With
    ``unavailable_objective``, the second trial has no objective value, which
    represents unavailable evidence rather than zero.
    """
    problem = quadratic_problem(dimension)
    initial = np.full(dimension, 0.8)
    first = np.full(dimension, 0.5)
    second = np.full(dimension, 0.2)
    line_iterations = (
        LineSearchIteration(
            iteration=1,
            search_type="Bracketing",
            step_size=0.0,
            point=initial,
            objective=float(np.sum(initial**2)),
            working_interval=(0.0, 1.0),
        ),
        LineSearchIteration(
            iteration=2,
            search_type="Sectioning",
            step_size=0.5,
            point=first,
            objective=None if unavailable_objective else float(np.sum(first**2)),
            working_interval=(0.0, 1.0),
        ),
    )
    line_search = LineSearchResult(step_size=0.5, iterations=line_iterations, converged=True)
    history = (
        GradientIteration(
            iteration=1,
            starting_point=initial,
            point=first,
            objective_value=float(np.sum(first**2)),
            gradient=2.0 * initial,
            search_direction=2.0 * (first - initial),
            step_size=0.5,
            line_search=line_search,
        ),
        GradientIteration(
            iteration=2,
            starting_point=first,
            point=second,
            objective_value=float(np.sum(second**2)),
            gradient=2.0 * first,
            search_direction=2.0 * (second - first),
            step_size=0.5,
            line_search=line_search,
        ),
    )
    return GradientOptimizationResult(
        problem=problem,
        point=second,
        objective_value=float(np.sum(second**2)),
        status=OptimizationStatus.CONVERGED,
        success=True,
        message="fixture",
        n_iterations=2,
        counts=EvaluationCounts(objective=5, gradient=2),
        initial_point=initial,
        initial_objective_value=float(np.sum(initial**2)),
        history=history,
    )


def population_trace_result(dimension: int = 3) -> PopulationOptimizationResult:
    """Return two generations that halve, then quarter, a literal three-member
    population.

    Parameters
    ----------
    dimension : int
        Positive number of design coordinates; stage drawing tests normally use two
        or three.

    Returns
    -------
    PopulationOptimizationResult
        Literal population transitions with aligned objective values and survivor
        evidence.

    Notes
    -----
    The initial three members include the origin. Halving and quartering preserve
    its objective zero, which makes the incumbent independent of the surrounding
    population geometry.
    """

    problem = quadratic_problem(dimension)
    initial = np.vstack(
        (np.linspace(0.2, 0.8, dimension), np.zeros(dimension), np.linspace(-0.6, -0.2, dimension))
    )
    first = 0.5 * initial
    second = 0.25 * initial
    first_objective = np.sum(first**2, axis=1)
    second_objective = np.sum(second**2, axis=1)
    history = (
        PopulationIteration(
            iteration=1,
            point=first[1],
            objective_value=0.0,
            population=first,
            population_objectives=first_objective,
        ),
        PopulationIteration(
            iteration=2,
            point=second[1],
            objective_value=0.0,
            population=second,
            population_objectives=second_objective,
        ),
    )
    return PopulationOptimizationResult(
        problem=problem,
        point=second[1],
        objective_value=0.0,
        status=OptimizationStatus.CONVERGED,
        success=True,
        message="fixture",
        n_iterations=2,
        counts=EvaluationCounts(objective=9),
        initial_point=initial[0],
        initial_objective_value=float(np.sum(initial[0] ** 2)),
        history=history,
        initial_population=initial,
        initial_population_objectives=np.sum(initial**2, axis=1),
        final_population=second,
        final_population_objectives=second_objective,
    )


def constrained_trace_result() -> GradientOptimizationResult:
    """Return the path (0.8, 0.8), (0.5, 0.4), (0.2, 0.2) with literal recorded
    residuals.

    This function takes no arguments.

    Returns
    -------
    GradientOptimizationResult
        Literal gradient history with known designs, objective values, and
        derivative evidence.

    Notes
    -----
    For x0 + x1 - 0.75 <= 0 and x0 - x1 = 0, the intermediate residuals are (0.15,
    0.1); the final residuals are (-0.35, 0).
    """

    problem = quadratic_problem(2, constrained=True)
    initial = np.array([0.8, 0.8])
    first = np.array([0.5, 0.4])
    second = np.array([0.2, 0.2])
    values = (
        ConstraintValues(np.array([[0.15]]), np.array([[0.1]])),
        ConstraintValues(np.array([[-0.35]]), np.array([[0.0]])),
    )
    history = tuple(
        ConstrainedIteration(
            iteration=index,
            point=point,
            objective_value=float(np.sum(point**2)),
            constraints=constraint,
        )
        for index, (point, constraint) in enumerate(
            zip((first, second), values, strict=True), start=1
        )
    )
    return GradientOptimizationResult(
        problem=problem,
        point=second,
        objective_value=float(np.sum(second**2)),
        status=OptimizationStatus.CONVERGED,
        success=True,
        message="fixture",
        n_iterations=2,
        counts=EvaluationCounts(objective=3, constraints=3),
        initial_point=initial,
        initial_objective_value=float(np.sum(initial**2)),
        history=history,
    )


def sparse_gradient_result() -> OptimizationResult:
    """Return quarter steps toward the origin from (2, 1) with retained iterations 1,
    3, and 6.

    This function takes no arguments.

    Returns
    -------
    OptimizationResult
        Controlled solve result with its returned design, objective, termination
        status, and available evidence.

    Notes
    -----
    Each record keeps its own starting point, so a gap in the history does not hide
    an origin. The last record keeps one backtracking line-search trial.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1), [2.0, 1.0], [-3.0, -3.0], [3.0, 3.0]
    )
    final_search = LineSearchResult(
        step_size=0.25,
        converged=True,
        iterations=(
            LineSearchIteration(
                iteration=1,
                search_type="Backtracking",
                step_size=0.25,
                point=np.array([0.375, 0.1875]),
                objective=0.17578125,
                working_interval=(0.0, 0.25),
            ),
        ),
    )
    records = tuple(
        GradientIteration(
            iteration=iteration,
            starting_point=np.array(start),
            point=np.array(end),
            objective_value=value,
            gradient=np.array(start) * 2.0,
            search_direction=-np.array(start),
            step_size=0.25,
            line_search=final_search if iteration == 6 else None,
        )
        for iteration, start, end, value in (
            (1, [2.0, 1.0], [1.5, 0.75], 2.8125),
            (3, [1.0, 0.5], [0.75, 0.375], 0.703125),
            (6, [0.5, 0.25], [0.375, 0.1875], 0.17578125),
        )
    )
    return OptimizationResult(
        problem=problem,
        point=records[-1].point,
        objective_value=0.17578125,
        status=OptimizationStatus.MAX_ITERATIONS,
        success=False,
        message="Recorded controlled transitions",
        n_iterations=6,
        counts=EvaluationCounts(),
        initial_point=np.array([2.0, 1.0]),
        initial_objective_value=5.0,
        history=records,
    )


def two_step_result(problem: OptimizationProblem) -> OptimizationResult:
    """Return two literal records that move the last coordinate to 0.5 without model
    evaluation.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with at least one coordinate and a nonempty initial design; the
        fixture reads its first row without model evaluation.

    Returns
    -------
    OptimizationResult
        Controlled solve result with its returned design, objective, termination
        status, and available evidence.

    Notes
    -----
    Objective values 2, 1, and 0.5 are literal drawing evidence. They need not equal
    the supplied model, which this fixture must not evaluate.
    """
    start = problem.initial_design[0]
    end = start.copy()
    end[-1] = 0.5
    return OptimizationResult(
        problem=problem,
        point=end,
        objective_value=0.5,
        status=OptimizationStatus.CONVERGED,
        success=True,
        message="done",
        n_iterations=2,
        counts=EvaluationCounts(),
        initial_point=start,
        initial_objective_value=2.0,
        history=(
            IterationRecord(iteration=1, point=end, objective_value=1.0),
            IterationRecord(iteration=2, point=end, objective_value=0.5),
        ),
    )


def single_step_result(dimension: int = 1) -> OptimizationResult:
    """Return one retained step, numbered 5, from 0.5 to 0.25 in every coordinate.

    Parameters
    ----------
    dimension : int
        Positive number of design coordinates; stage drawing tests normally use two
        or three.

    Returns
    -------
    OptimizationResult
        Controlled solve result with its returned design, objective, termination
        status, and available evidence.

    Notes
    -----
    The sum-of-squares values are dimension*0.25 initially and dimension*0.0625
    finally. Retained iteration five represents a thinned history, not one completed
    iteration.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        np.full(dimension, 0.5),
        np.zeros(dimension),
        np.ones(dimension),
    )
    return OptimizationResult(
        problem=problem,
        point=np.full(dimension, 0.25),
        objective_value=dimension * 0.0625,
        status=OptimizationStatus.STOPPED,
        success=False,
        message="controlled trace",
        n_iterations=5,
        counts=EvaluationCounts(),
        initial_point=np.full(dimension, 0.5),
        initial_objective_value=dimension * 0.25,
        history=(
            IterationRecord(
                iteration=5, point=np.full(dimension, 0.25), objective_value=dimension * 0.0625
            ),
        ),
    )
