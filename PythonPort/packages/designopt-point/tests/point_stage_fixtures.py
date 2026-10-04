"""Build literal optimization records for isolated drawing routine tests.

Two controlled transitions include distinct proposals and survivor masks.
These controlled records are test fixtures. They separate rendering behavior from solver
execution.
The controlled prediction model returns a known Gaussian predictive mean and standard deviation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.point.methods.bayesian_optimization import (
    BayesianIteration,
    BayesianOptimizationResult,
    GaussianProcessPrediction,
)
from designopt.point.methods.differential_evolution import DifferentialEvolutionIteration
from designopt.point.methods.genetic_algorithm import GeneticIteration
from designopt.point.methods.particle_swarm import ParticleSwarmIteration
from designopt.point.problem import ConstraintValues, OptimizationProblem
from designopt.point.results import (
    EvaluationCounts,
    OptimizationStatus,
    PopulationOptimizationResult,
)


def population_stage_result(kind: str, dimension: int = 2) -> PopulationOptimizationResult:
    """Create two explicit transitions with mixed proposal and survivor masks.

    Literal masks distinguish proposed coordinates from the candidates retained by each
    generation.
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
        if kind == "differential_evolution":
            record = DifferentialEvolutionIteration(
                **common,
                donor_indices=np.array(
                    [[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 0], [5, 0, 1], [0, 1, 2]]
                ),
                donor_vectors=previous * 0.75,
                trial_vectors=population,
                recombination_mask=mask,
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
        self, points: object, *, uncertainty_kind: str = "response"
    ) -> GaussianProcessPrediction:
        """Return zero means and unit deviation aligned with query rows."""
        query = np.atleast_2d(np.asarray(points, dtype=float))
        return GaussianProcessPrediction(
            np.zeros(query.shape[0]), np.ones(query.shape[0]), uncertainty_kind=uncertainty_kind
        )


def bayesian_stage_result() -> BayesianOptimizationResult:
    """Create initial design of experiments (DOE) and two distinct acquisition/evaluation trace
    frames.

    Keep initial samples separate from later evaluations so each acquisition frame has an
    unambiguous model context.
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
