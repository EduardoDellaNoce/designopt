# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check crossover and survival in the evolutionary strategy with Cauchy distribution (ESCH)."""

from dataclasses import replace

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import mixed_integer_linear, sphere
from designoptpy.point.methods.esch import EschIteration, EschOptions, esch
from designoptpy.point.problem import EvaluationBudget, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import IterationRecord, OptimizationStatus


def test_parent_and_offspring_selection_reaches_the_integer_capacity_minimum() -> None:
    """A cheaper infeasible design must not displace a feasible parent."""
    reference = mixed_integer_linear()
    # The reference solution (1, 3) is also optimal when both variables are integers.
    problem = replace(
        reference.problem,
        initial_design=np.array([[0.2, 0.1], [1.9, 3.8]]),
        integer_variables=np.array([0, 1]),
    )
    options = EschOptions(
        population_size=2, offspring_count=20, mutation_count=25, max_iterations=5, rng=3
    )
    result = esch(problem, options=options)
    assert result.history == esch(problem, options=options).history
    np.testing.assert_array_equal(result.point, reference.design)
    assert result.objective_value == reference.value and result.feasible
    assert result.status is OptimizationStatus.MAX_ITERATIONS and not result.success
    assert result.counts.objective == 102
    for step in result.history:
        assert isinstance(step, EschIteration) and step.starting_population is not None
        parents = step.starting_population
        expected = np.where(
            np.arange(2) < step.crossover_points[:, None],
            parents[step.parent_indices[:, 0]],
            parents[step.parent_indices[:, 1]],
        )
        np.testing.assert_array_equal(step.offspring, expected)
        for (row, column), value in zip(step.mutation_indices, step.mutation_values, strict=True):
            expected[row, column] = value
        np.testing.assert_array_equal(step.mutated, expected)
        assert np.all(problem.domain_contains(step.mutated))
        combined = np.vstack((parents, step.mutated))
        violation = problem.evaluate_constraints(combined).violation(None)
        order = np.lexsort((-1.25 * combined[:, 0] - combined[:, 1], violation))
        np.testing.assert_array_equal(step.survivor_indices, order[:2])
        np.testing.assert_array_equal(step.population, combined[order[:2]])


def test_initial_and_mutation_draws_follow_the_same_truncated_cauchy_law() -> None:
    """Clipping Cauchy tails would put excess probability at both bounds."""
    problem = OptimizationProblem.from_bounds(
        sphere, [0, 1.8], [-5, 1.7], [5, 2.4], integer_variables=[1]
    )
    options = EschOptions(
        population_size=1025, offspring_count=2, mutation_count=1024, max_iterations=1, rng=7
    )
    result = esch(problem, options=options)
    step = result.history[0]
    assert isinstance(step, EschIteration)
    assert np.all(step.mutation_indices[:, 1] == 0)
    assert np.all(result.initial_population[:, 1] == 2)
    # For scale one, P(|X| < 1 given |X| < 5) = atan(1) / atan(5).
    for draws in (result.initial_population[1:, 0], step.mutation_values):
        assert np.all(np.abs(draws) < 5)
        assert np.mean(np.abs(draws) < 1) == pytest.approx(np.arctan(1) / np.arctan(5), abs=0.06)


def test_partial_generation_keeps_the_winning_observation_and_its_witness() -> None:
    """Repeated designs must retain the measured residual of the winning row."""
    objectives: list[float] = []
    residuals: list[float] = []
    seen: list[int] = []

    def objective(points: FloatArray) -> FloatArray:
        values = -np.arange(len(objectives), len(objectives) + len(points), dtype=float)
        objectives.extend(values)
        return values

    def constraint(points: FloatArray) -> FloatArray:
        values = -np.arange(len(residuals), len(residuals) + len(points), dtype=float)
        residuals.extend(values)
        return values

    def observe(step: IterationRecord) -> bool:
        seen.append(step.iteration)
        return False

    problem = OptimizationProblem.from_bounds(
        objective,
        [[0], [0]],
        [0],
        [1],
        constraints=NonlinearConstraints(inequality=constraint),
        evaluation_budget=EvaluationBudget(total=15),
    )
    options = EschOptions(
        population_size=2,
        offspring_count=3,
        mutation_count=0,
        max_evaluations=20,
        retain_evaluations=True,
        history_limit=1,
        stop_callback=observe,
        rng=5,
    )
    result = esch(problem, options=options)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert len(objectives) == result.counts.objective == 7
    assert len(residuals) == result.counts.constraints == 7
    assert seen == [1, 2] and result.n_iterations == 2 and len(result.history) == 1
    step = result.history[0]
    assert isinstance(step, EschIteration) and step.population_evaluations is not None
    assert len(step.parent_indices) == len(step.crossover_points) == len(step.mutated) == 2
    assert step.mutation_indices.shape == (0, 2)
    assert result.objective_value == -6 and result.final_constraints is not None
    np.testing.assert_array_equal(result.final_constraints.inequality, [[-6]])
    assert result.final_evaluation == step.population_evaluations[0] == step.evaluation


def test_row_cap_does_not_change_the_evaluated_prefix() -> None:
    """The last partial selection must preserve the same mutation draws as a full generation."""
    problem = OptimizationProblem.from_bounds(sphere, [1, 0], [-1, -2], [1, 2])
    options = EschOptions(population_size=3, offspring_count=8, mutation_count=24, rng=4)
    stopped = esch(problem, options=replace(options, stop_callback=lambda step: True))
    assert stopped.status is OptimizationStatus.STOPPED and stopped.n_iterations == 1
    full = stopped.history[0]
    short = esch(problem, options=replace(options, max_evaluations=6)).history[0]
    assert isinstance(full, EschIteration) and isinstance(short, EschIteration)
    np.testing.assert_array_equal(short.mutated, full.mutated[:3])
    keep = full.mutation_indices[:, 0] < 3
    np.testing.assert_array_equal(short.mutation_indices, full.mutation_indices[keep])
    np.testing.assert_array_equal(short.mutation_values, full.mutation_values[keep])


def test_fixed_integer_domain_requires_one_complete_observation() -> None:
    """A denied constraint row must prevent the objective call and the feasibility claim."""
    problem = OptimizationProblem.from_bounds(
        sphere,
        [1.8],
        [1.7],
        [2.4],
        integer_variables=[0],
        constraints=NonlinearConstraints(inequality=lambda p: p[:, 0] - 2),
    )
    denied = esch(problem, options=EschOptions(max_evaluations=1))
    assert denied.status is OptimizationStatus.MAX_EVALUATIONS
    assert denied.counts.objective == denied.counts.constraints == 0
    assert np.isnan(denied.objective_value) and denied.feasible is None
    exact = esch(problem, options=EschOptions(max_evaluations=2))
    assert exact.status is OptimizationStatus.MAX_EVALUATIONS
    fixed = esch(problem, options=EschOptions(max_evaluations=3))
    assert fixed.status is OptimizationStatus.EVALUATIONS_COMPLETED and not fixed.success
    assert fixed.counts.objective == fixed.counts.constraints == 1
    assert fixed.n_iterations == 0 and fixed.objective_value == 4 and fixed.feasible


def test_invalid_search_controls_name_the_field() -> None:
    """Reject invalid mutation settings and boxes before any sampling."""
    with pytest.raises(ValueError, match="mutation_count"):
        EschOptions(mutation_count=-1)
    with pytest.raises(ValueError, match="cauchy_scale"):
        EschOptions(cauchy_scale=np.inf)
    with pytest.raises(ValueError, match="finite bounds and widths"):
        esch(OptimizationProblem.from_bounds(sphere, [0], [-1e308], [1e308]))
