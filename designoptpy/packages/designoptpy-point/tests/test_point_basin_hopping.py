# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check basin hopping, local evidence and the combined callback budget."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import rastrigin
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.methods.basin_hopping import BasinHoppingOptions, basin_hopping
from designoptpy.point.methods.limited_memory_bfgs import LimitedMemoryBFGSOptions
from designoptpy.point.problem import (
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
    PenalizedObjectiveValues,
)
from designoptpy.point.results import GradientOptimizationResult, OptimizationStatus


def test_hopping_escapes_a_rastrigin_basin_and_keeps_local_evidence() -> None:
    """The known zero minimum can have local stationarity without a global certificate."""
    problem = OptimizationProblem.from_bounds(rastrigin, [1.8], [-5.12], [5.12])
    options = BasinHoppingOptions(max_iterations=5, step_size=2.0, rng=0)
    result = basin_hopping(problem, options=options)
    assert result.initial_objective_value > 1.0
    assert result.objective_value == pytest.approx(0.0, abs=1e-10)
    np.testing.assert_allclose(result.point, [0.0], atol=1e-6)
    assert result.status == OptimizationStatus.MAX_ITERATIONS
    assert result.budget_exhausted and not result.success
    assert result.best_run_index is not None
    assert result.best_run is result.local_runs[result.best_run_index]
    local = result.best_run.result
    assert isinstance(local, GradientOptimizationResult)
    assert local.converged and local.projected_gradient_norm is not None
    assert result.counts.subproblems == len(result.local_runs) == 6
    assert result.counts.gradient == sum(run.counts.gradient or 0 for run in result.local_runs)
    assert result.history == basin_hopping(problem, options=options).history


def test_metropolis_uses_outer_scores_and_keeps_the_best_after_an_uphill_move() -> None:
    """Opposite local and outer rankings expose comparisons that use the local merit."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((x[:, 0], -x[:, 0])), [0.0], [-1.0], [1.0]
    )
    options = BasinHoppingOptions(
        max_iterations=2,
        step_size=10.0,
        adaptation_interval=1,
        local_options=LimitedMemoryBFGSOptions(
            max_iterations=0, evaluation=EvaluationOptions(scalarizer=lambda f: f[:, 1])
        ),
        evaluation=EvaluationOptions(scalarizer=lambda f: f[:, 0]),
        rng=0,
    )
    warm = basin_hopping(problem, options=options)
    cold = basin_hopping(problem, options=replace(options, temperature=0.0))
    first, second = warm.history
    assert warm.local_runs[1].result.objective_value == -1.0
    assert first.trial_objective_value == first.objective_value == 1.0
    assert first.accepted and first.acceptance_probability == pytest.approx(math.exp(-1))
    assert first.best_run_index == 0
    assert second.step_size > first.step_size
    assert not cold.history[0].accepted and cold.history[0].acceptance_probability == 0.0
    assert cold.history[1].step_size < first.step_size
    assert all(problem.domain_contains(run.start)[0] for run in warm.local_runs)


def test_outer_witness_survives_repeated_observations_and_thinned_history() -> None:
    """Repeated visits to one design must preserve the residual that won the comparison."""
    observed: list[float] = []

    def inequality(points: FloatArray) -> FloatArray:
        """Alternate local and outer residuals to identify each outer observation."""
        value = (10.0, 3.0, 11.0, -1.0, 12.0, 2.0)[len(observed)]
        observed.append(value)
        return np.full(len(points), value)

    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2,
        [0.0],
        [0.0],
        [0.0],
        constraints=NonlinearConstraints(inequality=inequality),
    )
    result = basin_hopping(
        problem,
        options=BasinHoppingOptions(
            local_options=LimitedMemoryBFGSOptions(max_iterations=0),
            history_limit=1,
            retain_evaluations=True,
            stop_callback=lambda hop: hop.iteration == 2,
            rng=0,
        ),
    )
    assert result.status == OptimizationStatus.STOPPED and not result.success
    assert result.n_iterations == 2 and len(result.history) == 1
    assert not result.history[0].accepted
    assert result.history[0].evaluation is not None
    assert result.best_run_index == 1 and result.feasible
    assert result.final_constraints is not None
    np.testing.assert_array_equal(result.final_constraints.inequality, [[-1.0]])
    assert result.counts.constraints == len(observed) == result.counts.objective == 6


@pytest.mark.parametrize("budget", [0, 1, 3])
def test_shared_row_limit_reserves_the_outer_score_and_denies_whole_probes(budget: int) -> None:
    """The local gradient cannot spend the reserved row or split a probe batch."""
    batches: list[int] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record all rows that reach the model."""
        batches.append(len(points))
        return points[:, 0] ** 2

    problem = OptimizationProblem.from_bounds(
        objective, [0.5], [0.0], [1.0], evaluation_budget=EvaluationBudget(total=budget)
    )
    result = basin_hopping(
        problem,
        options=BasinHoppingOptions(
            max_evaluations=4,
            local_options=LimitedMemoryBFGSOptions(evaluation_batch_size=None),
            rng=0,
        ),
    )
    assert result.status == OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == sum(batches) == min(budget, 2)
    assert result.counts.objective_batches == len(batches)
    assert math.isnan(result.objective_value) == (budget == 0)
    if budget < 2:
        assert result.best_run is None and not result.local_runs
    else:
        assert result.best_run is not None
        assert result.best_run.result.status == OptimizationStatus.MAX_EVALUATIONS
        assert result.objective_value == 0.25
        np.testing.assert_allclose(result.best_run.result.merit_function(result.point), [0.25])


def test_rejected_initial_endpoint_cannot_supply_a_best_run() -> None:
    """A rejected local observation must not receive a fresh score or become evidence."""
    problem = OptimizationProblem.from_bounds(
        lambda x: PenalizedObjectiveValues(np.full(len(x), np.inf)), [0.0], [-1.0], [1.0]
    )
    result = basin_hopping(
        problem,
        options=BasinHoppingOptions(local_options=LimitedMemoryBFGSOptions(max_iterations=0)),
    )
    assert result.status == OptimizationStatus.NO_FINITE_CANDIDATE
    assert not result.success and result.feasible is None
    assert result.best_run is None and result.counts.objective == 1
    assert math.isnan(result.objective_value)


def test_hopping_validates_the_adaptation_target_and_local_solver() -> None:
    """An unattainable target or nested global solver must fail before sampling."""
    with pytest.raises(ValueError, match="target_acceptance_rate"):
        BasinHoppingOptions(target_acceptance_rate=1.0)
    with pytest.raises(ValueError, match="local_solver"):
        BasinHoppingOptions(local_solver="sampling")
