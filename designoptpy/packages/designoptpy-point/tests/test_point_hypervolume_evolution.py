# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check steady-state selection, observations and budget stops."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import pareto_reference_front, zdt
from designoptpy.point.methods.hypervolume_evolution import (
    HypervolumeEvolutionIteration,
    HypervolumeEvolutionOptions,
    hypervolume_evolution,
)
from designoptpy.point.problem import EvaluationBudget, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import OptimizationStatus


def test_deletion_uses_only_the_worst_front() -> None:
    """A better front would hide the three distinct exclusive areas."""
    observations = iter(
        (np.array([[0, 0], [2, 6], [3, 3]], dtype=float), np.array([[6, 1]], dtype=float))
    )
    problem = OptimizationProblem.from_bounds(lambda x: next(observations), [0], [0], [1])
    options = HypervolumeEvolutionOptions(
        population_size=3, max_iterations=1, hypervolume_reference_point=np.array([7, 7]), rng=2
    )
    result = hypervolume_evolution(problem, options=options)
    step = result.history[0]
    assert isinstance(step, HypervolumeEvolutionIteration)
    assert_array_equal(step.candidate_indices, [1, 2, 3])
    assert_array_equal(step.contributions, [1, 9, 2])
    assert step.removed_index == 1
    assert_array_equal(result.final_population_objectives, [[0, 0], [3, 3], [6, 1]])
    assert_array_equal(result.pareto_objectives, [[0, 0]])


def test_zdt1_extremes_survive_one_child_at_a_time() -> None:
    """Preserve both ends of the Zitzler-Deb-Thiele front while replacing interior rows."""
    problem = OptimizationProblem.from_bounds(zdt, [[0, 0], [1, 0]], [0, 0], [1, 0])
    options = HypervolumeEvolutionOptions(population_size=6, max_iterations=12, rng=3)
    result = hypervolume_evolution(problem, options=options)
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert not result.success
    assert result.counts.objective == 18
    assert result.counts.objective_batches == 13
    for step in result.history:
        assert step.offspring.shape == (1, 2)
        assert np.all(problem.domain_contains(step.offspring))
        assert_array_equal(np.sort(step.pareto_designs[:, 0])[[0, -1]], [0, 1])
        assert_allclose(
            step.pareto_objectives, pareto_reference_front("ZDT1", step.pareto_designs[:, :1])
        )


def test_violation_precedes_volume_and_a_denied_check_preserves_witnesses() -> None:
    """Retain the feasible child and its residual when the final check cannot run."""
    residuals = iter((np.array([[5.0], [0.2]]), np.array([[0.1]])))
    problem = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((x[:, 0], -x[:, 0])),
        [[0], [1]],
        [0],
        [2],
        integer_variables=[0],
        constraints=NonlinearConstraints(inequality=lambda x: next(residuals), tolerance=0.25),
    )
    options = HypervolumeEvolutionOptions(
        population_size=2, max_iterations=1, max_evaluations=6, rng=4
    )
    result = hypervolume_evolution(problem, options=options)
    assert result.solver_status is OptimizationStatus.MAX_ITERATIONS
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.feasible is None and not result.success
    assert result.counts.objective == result.counts.constraints == 3
    assert np.all(problem.domain_contains(result.final_population))
    assert result.final_population_constraints is not None
    assert_array_equal(result.final_population_constraints.inequality, [[0.2], [0.1]])


@pytest.mark.parametrize(("cap", "rows", "iterations"), [(0, 0, 0), (3, 0, 0), (10, 5, 1)])
def test_problem_and_solver_budgets_cap_whole_batches(cap: int, rows: int, iterations: int) -> None:
    """Deny an incomplete initial batch and never record an unevaluated child."""
    calls: list[int] = []

    def objectives(points: FloatArray) -> FloatArray:
        """Count every objective row."""
        calls.append(len(points))
        return np.column_stack((points[:, 0], -points[:, 0]))

    problem = OptimizationProblem.from_bounds(
        objectives, [0], [0], [1], evaluation_budget=EvaluationBudget(5)
    )
    options = HypervolumeEvolutionOptions(population_size=4, max_evaluations=cap, rng=7)
    result = hypervolume_evolution(problem, options=options)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success
    assert result.counts.objective == sum(calls) == rows
    assert result.n_iterations == iterations


def test_sampled_selection_replays_and_thins_only_retained_records() -> None:
    """Replay sampled contributions and expose every completed generation to the callback."""
    seen: list[HypervolumeEvolutionIteration] = []

    def stop(step: HypervolumeEvolutionIteration) -> bool:
        """Stop after the fourth deletion."""
        seen.append(step)
        return step.iteration == 4

    problem = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((x, 1 - x, x**2, (1 - x) ** 2)), [0.5], [0], [1]
    )
    options = HypervolumeEvolutionOptions(
        population_size=5, monte_carlo_samples=2000, rng=5, history_stride=3, stop_callback=stop
    )
    first = hypervolume_evolution(problem, options=options)
    again = hypervolume_evolution(problem, options=options)
    assert first.status is OptimizationStatus.STOPPED
    assert [step.iteration for step in first.history] == [1, 3, 4]
    assert len(seen) == 8
    for a, b in zip(seen[:4], seen[4:], strict=True):
        assert a.counts.objective == 5 + a.iteration
        assert a.contributions is not None
        assert_array_equal(a.contributions, b.contributions)
    assert_array_equal(first.final_population, again.final_population)


def test_unavailable_contributions_do_not_decide_a_tie() -> None:
    """Stop when the exclusive areas exceed the floating-point range."""
    problem = OptimizationProblem.from_bounds(
        lambda x: 1e200 * np.column_stack((x, 1 - x)), [[0], [0.5], [1]], [0], [1]
    )
    options = HypervolumeEvolutionOptions(
        population_size=3, max_iterations=1, hypervolume_reference_point=np.full(2, 2e200), rng=3
    )
    result = hypervolume_evolution(problem, options=options)
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert result.n_iterations == 0
    assert_array_equal(result.final_population, problem.initial_design)


def test_sample_count_must_be_positive() -> None:
    """An empty Monte Carlo sample cannot rank contributions."""
    with pytest.raises(ValueError, match="monte_carlo_samples"):
        HypervolumeEvolutionOptions(monte_carlo_samples=0)
