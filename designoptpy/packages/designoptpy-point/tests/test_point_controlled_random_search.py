# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check simplex reflection, local mutation and observation accounting."""

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import hock_schittkowski, sphere
from designoptpy.point.methods.controlled_random_search import (
    ControlledRandomSearchIteration,
    ControlledRandomSearchOptions,
    controlled_random_search,
)
from designoptpy.point.problem import EvaluationBudget, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import IterationRecord, OptimizationStatus


def test_seeded_search_approaches_the_reference_minimum_without_certifying_it() -> None:
    """Reaching the Hock-Schittkowski 5 minimum cannot turn a budget stop into success."""
    reference = hock_schittkowski(5)
    options = ControlledRandomSearchOptions(max_iterations=600, history_stride=50, rng=3)
    result = controlled_random_search(reference.problem, options=options)
    assert result.initial_population.shape == (30, 2)
    np.testing.assert_allclose(result.point, reference.design, atol=1e-4)
    assert result.objective_value == pytest.approx(reference.value, abs=1e-8)
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.budget_exhausted and not result.success
    replay = controlled_random_search(reference.problem, options=options)
    assert result.history == replay.history


def test_reflection_uses_the_best_face_and_replaces_only_the_worst() -> None:
    """An improving reflection needs no mutation or second trial evaluation."""
    start = np.array([[0, 0], [1, 0], [3, 0.5]])
    problem = OptimizationProblem.from_bounds(sphere, start, [-4, -4], [4, 4])
    options = ControlledRandomSearchOptions(population_size=3, max_iterations=1, rng=5)
    result = controlled_random_search(problem, options=options)
    step = result.history[0]
    assert isinstance(step, ControlledRandomSearchIteration)
    assert sorted(step.simplex_indices) == [0, 1, 2]
    assert step.simplex_indices[0] == 0
    face = result.initial_population[step.simplex_indices[:-1]]
    vertex = result.initial_population[step.simplex_indices[-1]]
    np.testing.assert_allclose(step.trials[0], 2 * face.mean(axis=0) - vertex)
    assert step.worst_index == 2 and step.accepted
    np.testing.assert_array_equal(result.final_population[2], step.trials[0])
    np.testing.assert_array_equal(result.final_population[:2], result.initial_population[:2])
    assert result.counts.objective == 4


def test_failed_reflection_mutates_back_through_the_best() -> None:
    """A reflection tied with the worst triggers a contracted step on the opposite side."""
    problem = OptimizationProblem.from_bounds(sphere, [[0], [1]], [-2], [2])
    options = ControlledRandomSearchOptions(
        population_size=2, max_iterations=1, rng=4, retain_evaluations=True
    )
    result = controlled_random_search(problem, options=options)
    step = result.history[0]
    assert isinstance(step, ControlledRandomSearchIteration)
    reflection, mutation = step.trials[:, 0]
    assert reflection == -1 and 0 < mutation < 1
    assert step.accepted and result.final_population[1, 0] == mutation
    assert step.population_evaluations is not None
    record = step.population_evaluations[1]
    assert record is not None and record.objective == mutation**2
    assert not step.trials.flags.writeable


@pytest.mark.parametrize("limit, designs", [(0, 0), (1, 0), (3, 1), (7, 3)])
def test_budget_reserves_whole_observations(limit: int, designs: int) -> None:
    """Initialization and a rejected reflection cannot spend half a constrained observation."""
    rows: list[float] = []

    def constraint(points: FloatArray) -> FloatArray:
        rows.extend(points[:, 0])
        return -np.ones(len(points))

    problem = OptimizationProblem.from_bounds(
        sphere,
        [[0], [1]],
        [-2],
        [2],
        constraints=NonlinearConstraints(inequality=constraint),
        evaluation_budget=EvaluationBudget(limit),
    )
    result = controlled_random_search(
        problem, options=ControlledRandomSearchOptions(population_size=2)
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == result.counts.constraints == designs
    assert rows == [0, 1, -1][:designs]
    assert result.n_iterations == 0
    if designs:
        assert result.feasible and result.objective_value == 0
    else:
        assert result.feasible is None and np.isnan(result.objective_value)


def test_best_observation_survives_a_conflicting_repeated_design() -> None:
    """Final qualification uses the accepted residual even if the same design later fails."""
    calls: list[int] = []

    def constraint(points: FloatArray) -> FloatArray:
        calls.append(len(points))
        assert np.all(points == 0)
        return np.full(len(points), -1.0 if len(calls) == 2 else 1.0)

    seen: list[int] = []

    def stop(step: IterationRecord) -> bool:
        seen.append(step.iteration)
        return step.iteration == 3

    problem = OptimizationProblem.from_bounds(
        sphere,
        [[0.1], [0.2]],
        [-0.4],
        [0.4],
        integer_variables=[0],
        constraints=NonlinearConstraints(inequality=constraint),
    )
    options = ControlledRandomSearchOptions(
        population_size=2,
        rng=3,
        max_evaluations=14,
        retain_evaluations=True,
        stop_callback=stop,
        history_limit=1,
    )
    result = controlled_random_search(problem, options=options)
    assert seen == [1, 2, 3] and len(result.history) == 1
    assert calls == [2, 1, 1, 1, 1, 1]
    assert result.feasible and result.status is OptimizationStatus.STOPPED
    assert result.final_constraints is not None and result.final_evaluation is not None
    np.testing.assert_array_equal(result.final_constraints.inequality, [[-1.0]])


def test_population_must_hold_a_full_simplex() -> None:
    """Too few vertices cannot define the reflection in the problem dimension."""
    with pytest.raises(ValueError, match="population_size"):
        ControlledRandomSearchOptions(population_size=1)
    problem = OptimizationProblem.from_bounds(sphere, [0, 0], [-1, -1], [1, 1])
    with pytest.raises(ValueError, match="population_size"):
        controlled_random_search(problem, options=ControlledRandomSearchOptions(population_size=2))
