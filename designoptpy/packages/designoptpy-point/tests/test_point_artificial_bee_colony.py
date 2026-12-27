# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect source selection, trial accounting and scout replacement in bee colony search."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import rastrigin
from designoptpy.point.methods.artificial_bee_colony import (
    ArtificialBeeColonyIteration,
    ArtificialBeeColonyOptions,
    artificial_bee_colony,
)
from designoptpy.point.problem import (
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
    PenalizedObjectiveValues,
)
from designoptpy.point.results import IterationRecord, OptimizationStatus


def test_seeded_colony_reaches_rastrigin_minimum_without_claiming_optimality() -> None:
    """The same seed reproduces the search near the reference minimum at the origin."""
    problem = OptimizationProblem.from_bounds(rastrigin, [4.0, 4.0], [-5.0, -5.0], [5.0, 5.0])
    options = ArtificialBeeColonyOptions(population_size=12, max_iterations=80, rng=3)
    result = artificial_bee_colony(problem, options=options)
    replay = artificial_bee_colony(problem, options=options)
    assert_array_equal(result.final_population, replay.final_population)
    assert_allclose(result.point, [0.0, 0.0], atol=1e-5)
    assert result.objective_value == pytest.approx(0.0, abs=1e-8)
    assert result.status == OptimizationStatus.MAX_ITERATIONS
    assert result.budget_exhausted and not result.success


def test_neighbors_change_one_free_coordinate_and_scout_resets_one_counter() -> None:
    """On a plateau every visit fails, including repeated visits to the same source."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.zeros(len(x)),
        [[0, 1, 0], [1, 1, 2], [2, 1, 4], [3, 1, 6]],
        [0, 1, 0],
        [3, 1, 6],
        integer_variables=[2],
    )
    result = artificial_bee_colony(
        problem,
        options=ArtificialBeeColonyOptions(population_size=4, max_iterations=1, limit=1, rng=8),
    )
    cycle = result.history[0]
    assert isinstance(cycle, ArtificialBeeColonyIteration)
    assert not np.any(cycle.employed_accepted | cycle.onlooker_accepted)
    assert_allclose(cycle.onlooker_probabilities, np.full(4, 0.25))
    for trials, parents in (
        (cycle.employed_trials, result.initial_population),
        (cycle.onlooker_trials, result.initial_population[cycle.onlooker_sources]),
    ):
        assert np.all(problem.domain_contains(trials))
        assert np.all(np.count_nonzero(trials != parents, axis=1) <= 1)
    failures = 1 + np.bincount(cycle.onlooker_sources, minlength=4)
    assert cycle.scout_source is not None
    assert failures[cycle.scout_source] == max(failures)
    failures[cycle.scout_source] = 0
    assert_array_equal(cycle.failures, failures)
    assert np.all(problem.domain_contains(cycle.population))
    assert result.counts.objective == 4 + 4 + 4 + 1


def test_onlookers_use_normalized_fitness_after_employed_selection() -> None:
    """Negative and positive objectives use different branches of the fitness rule."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0], [[-1.0], [1.0]], [-1.0], [1.0])
    options = ArtificialBeeColonyOptions(population_size=2, max_iterations=1, limit=10, rng=5)
    result = artificial_bee_colony(problem, options=options)
    cycle = result.history[0]
    assert isinstance(cycle, ArtificialBeeColonyIteration)
    values = np.minimum(result.initial_population[:, 0], cycle.employed_trials[:, 0])
    fitness = np.array([1.0 - f if f < 0.0 else 1.0 / (1.0 + f) for f in values])
    assert_allclose(cycle.onlooker_probabilities, fitness / fitness.sum())


def test_scout_replacing_the_only_feasible_source_preserves_the_incumbent() -> None:
    """The scout can remove the best source from the population without losing its witness."""
    problem = OptimizationProblem.from_bounds(
        lambda x: -x[:, 0],
        [[0.0], [1.0]],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, 0], tolerance=0.0),
    )
    options = ArtificialBeeColonyOptions(population_size=2, max_iterations=1, limit=3, rng=3)
    result = artificial_bee_colony(problem, options=options)
    cycle = result.history[0]
    assert isinstance(cycle, ArtificialBeeColonyIteration)
    assert_allclose(cycle.onlooker_probabilities, [1.0, 0.0])
    assert cycle.scout_source == 0
    assert np.all(result.final_population > 0.0)
    assert_array_equal(result.point, [0.0])
    assert result.feasible and result.final_constraints is not None
    assert_array_equal(result.final_constraints.inequality, [[0.0]])


def test_denied_onlookers_keep_the_employed_bees_constraint_observation() -> None:
    """The incumbent keeps the feasible observation when equal designs have different values."""
    batches: list[int] = []

    def constraint(points: FloatArray) -> FloatArray:
        """Only the second employed trial is feasible."""
        batches.append(len(points))
        return np.array([1.0, -0.5]) if len(batches) == 2 else np.ones(len(points))

    problem = OptimizationProblem.from_bounds(
        lambda x: np.arange(len(x), dtype=float),
        [[0.0], [0.0]],
        [-1.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=constraint),
        evaluation_budget=EvaluationBudget(total=8),
    )
    options = ArtificialBeeColonyOptions(population_size=2, retain_evaluations=True, rng=2)
    result = artificial_bee_colony(problem, options=options)
    assert result.status == OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.n_iterations == 0
    assert result.problem is problem
    assert batches == [2, 2]
    assert result.counts.objective == result.counts.constraints == 4
    assert result.feasible and result.final_constraints is not None
    assert_array_equal(result.final_constraints.inequality, [[-0.5]])
    assert result.final_evaluation is not None
    assert result.final_evaluation.objective == result.objective_value == 1.0


def test_callback_sees_cycles_before_history_thinning() -> None:
    """A callback can stop at an iteration outside the history stride."""
    seen: list[int] = []

    def stop(iteration: IterationRecord) -> bool:
        """Stop after the third complete cycle."""
        seen.append(iteration.iteration)
        return iteration.iteration == 3

    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0], [1.0], [0.0], [1.0])
    options = ArtificialBeeColonyOptions(
        population_size=3, stop_callback=stop, history_stride=4, history_limit=1, rng=9
    )
    result = artificial_bee_colony(problem, options=options)
    assert seen == [1, 2, 3]
    assert result.status == OptimizationStatus.STOPPED
    assert [record.iteration for record in result.history] == [3]


@pytest.mark.parametrize("cap", [0, 1, 2])
def test_one_integer_design_needs_one_row_when_available(cap: int) -> None:
    """The row cap takes precedence over completion of the fixed-domain sweep."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0], [1.0], [0.6], [1.4], integer_variables=[0]
    )
    options = ArtificialBeeColonyOptions(max_evaluations=cap)
    result = artificial_bee_colony(problem, options=options)
    assert result.counts.objective == min(1, cap)
    assert result.n_iterations == 0 and not result.success
    if cap == 0:
        assert np.isnan(result.objective_value) and result.feasible is None
    if cap <= 1:
        assert result.status == OptimizationStatus.MAX_EVALUATIONS
    else:
        assert result.status == OptimizationStatus.EVALUATIONS_COMPLETED
        assert not result.budget_exhausted


def test_no_finite_source_cannot_supply_fitness() -> None:
    """Rejected observations cannot establish convergence or supply onlooker probabilities."""
    problem = OptimizationProblem.from_bounds(
        lambda x: PenalizedObjectiveValues(np.full(len(x), np.inf)), [0.0], [-1.0], [1.0]
    )
    result = artificial_bee_colony(problem, options=ArtificialBeeColonyOptions(rng=9))
    assert result.status == OptimizationStatus.NO_FINITE_CANDIDATE
    assert result.n_iterations == 0 and not result.success


def test_colony_needs_a_distinct_partner_and_a_positive_limit() -> None:
    """Invalid source and failure counts identify the offending control."""
    with pytest.raises(ValueError, match="population_size"):
        ArtificialBeeColonyOptions(population_size=1)
    with pytest.raises(ValueError, match="limit"):
        ArtificialBeeColonyOptions(limit=0)
