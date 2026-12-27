# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Restart policies for covariance matrix adaptation evolution strategy (CMA-ES)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from designoptpy.point import (
    CovarianceMatrixAdaptationIteration,
    CovarianceMatrixAdaptationOptions,
    CovarianceMatrixAdaptationResult,
    EvaluationBudget,
    FeasibleStartOptions,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
    covariance_matrix_adaptation,
    solve,
)


def _sphere() -> OptimizationProblem:
    """Start at the optimum and keep the second coordinate fixed."""
    return OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2,
        initial_design=[0.0, 3.0],
        lower=[-1.0, 3.0],
        upper=[1.0, 3.0],
    )


def test_ipop_doubles_populations_and_preserves_the_incumbent() -> None:
    """Local convergence resets the distribution while the best observation survives."""
    problem = _sphere()
    options = CovarianceMatrixAdaptationOptions(
        restarts="ipop",
        max_restarts=2,
        point_tolerance=10,
        objective_tolerance=1,
        retain_evaluations=True,
        rng=5,
    )
    result = covariance_matrix_adaptation(problem, options=options)
    assert result.status is OptimizationStatus.MAX_ITERATIONS and not result.success
    assert result.objective_value == 0
    assert result.final_evaluation is not None and result.final_evaluation.objective == 0
    assert result.counts.objective == 1 + 4 + 8 + 16
    assert [run.population_size for run in result.restart_summaries] == [4, 8, 16]
    assert [run.evaluations for run in result.restart_summaries] == [5, 8, 16]
    for run, record in zip(result.restart_summaries, result.history, strict=True):
        assert isinstance(record, CovarianceMatrixAdaptationIteration)
        assert run.status is OptimizationStatus.CONVERGED
        assert run.n_iterations == 1
        assert record.starting_step_size == options.initial_step_size
        np.testing.assert_array_equal(record.starting_covariance, [[1.0]])
        assert np.all(problem.bounds.contains(record.population))
        if run.regime != "initial":
            assert run.best_value == np.min(record.population_objectives) > 0


def test_bipop_balances_the_two_restart_budgets() -> None:
    """Two small runs match the eight rows of the first large run before the next doubling."""
    problem = _sphere()
    options = CovarianceMatrixAdaptationOptions(
        restarts="bipop",
        max_restarts=5,
        point_tolerance=10,
        objective_tolerance=1,
        history_limit=1,
        rng=8,
    )
    result = covariance_matrix_adaptation(problem, options=options)
    runs = result.restart_summaries
    assert len(result.history) == 1 and result.history[0].iteration == 6
    assert [run.regime for run in runs] == ["initial", "large", "small", "small", "large", "small"]
    assert [run.population_size for run in runs[:-1]] == [4, 8, 4, 4, 16]
    assert 4 <= runs[-1].population_size <= 8
    assert sum(run.evaluations for run in runs) == result.counts.objective
    for run in runs:
        if run.regime == "small":
            assert (
                0.01 * options.initial_step_size
                <= run.initial_step_size
                < options.initial_step_size
            )
    replay = covariance_matrix_adaptation(problem, options=options)
    np.testing.assert_array_equal(result.final_population, replay.final_population)


def test_small_run_limit_does_not_stop_bipop() -> None:
    """Two capped small runs spend the first large budget without ending the search."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2,
        initial_design=[0.35],
        lower=[-1.0],
        upper=[1.0],
    )
    result = covariance_matrix_adaptation(
        problem, options=CovarianceMatrixAdaptationOptions(restarts="bipop", max_restarts=4, rng=0)
    )
    _, large, first, second, final = result.restart_summaries
    for small in (first, second):
        assert small.regime == "small" and small.status is OptimizationStatus.MAX_EVALUATIONS
        assert small.evaluations * 2 == large.evaluations
    assert final.population_size == 2 * large.population_size
    assert result.objective_value < 1e-10
    assert not result.success


def test_global_stops_apply_across_restarts() -> None:
    """A callback or a global limit prevents further restarts even after local convergence."""
    problem = _sphere()
    options = CovarianceMatrixAdaptationOptions(
        restarts="ipop", point_tolerance=10, objective_tolerance=1, rng=3
    )
    for controls, status in (
        (replace(options, max_evaluations=28), OptimizationStatus.MAX_EVALUATIONS),
        (replace(options, max_iterations=2), OptimizationStatus.MAX_ITERATIONS),
        (
            replace(options, stop_callback=lambda row: row.iteration == 2),
            OptimizationStatus.STOPPED,
        ),
    ):
        result = covariance_matrix_adaptation(problem, options=controls)
        assert result.status is status and not result.success
        assert result.n_iterations == 2 and result.counts.objective == 13
        assert len(result.restart_summaries) == 2
        if status is OptimizationStatus.STOPPED:
            assert result.restart_summaries[-1].status is status


def test_denied_restart_batch_counts_completed_callbacks() -> None:
    """A denied equality batch spends no rows and cannot replace the last complete generation."""
    problem = replace(
        _sphere(),
        constraints=NonlinearConstraints(
            inequality=lambda points: points[:, 0] - 1,
            equality=lambda points: points[:, 1] - 3,
        ),
        evaluation_budget=EvaluationBudget(total=31),
    )
    options = CovarianceMatrixAdaptationOptions(
        restarts="ipop", point_tolerance=10, objective_tolerance=1, rng=8
    )
    result = covariance_matrix_adaptation(problem, options=options)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.n_iterations == 1 and result.final_population.shape == (4, 2)
    assert result.counts.objective == 5 + 8 and result.counts.constraints == 10 + 8
    assert [run.evaluations for run in result.restart_summaries] == [15, 16]
    assert result.restart_summaries[-1].status is OptimizationStatus.MAX_EVALUATIONS
    assert result.final_constraints is not None and result.feasible


def test_denied_restart_excludes_preliminary_feasibility_check() -> None:
    """The workflow counts its initial constraint check outside the restart summaries."""
    problem = replace(
        _sphere(),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 1),
        evaluation_budget=EvaluationBudget(total=26),
    )
    result = solve(
        problem,
        "covariance-matrix-adaptation",
        feasible_start=FeasibleStartOptions(),
        options=CovarianceMatrixAdaptationOptions(
            restarts="ipop", point_tolerance=10, objective_tolerance=1, rng=5
        ),
    )
    assert isinstance(result, CovarianceMatrixAdaptationResult)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.counts.objective == 5 + 8 and result.counts.constraints == 1 + 5
    assert [run.evaluations for run in result.restart_summaries] == [10, 8]


def test_restart_controls() -> None:
    """Invalid policies and counts fail at construction, and zero disables restarts."""
    with pytest.raises(ValueError, match="restarts"):
        CovarianceMatrixAdaptationOptions(restarts="random")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_restarts"):
        CovarianceMatrixAdaptationOptions(max_restarts=-1)
    with pytest.raises(TypeError, match="max_restarts"):
        CovarianceMatrixAdaptationOptions(max_restarts=True)
    problem = _sphere()
    options = CovarianceMatrixAdaptationOptions(rng=7)
    default = covariance_matrix_adaptation(problem, options=options)
    single = covariance_matrix_adaptation(
        problem, options=replace(options, restarts="bipop", max_restarts=0)
    )
    assert default.status is single.status is OptimizationStatus.CONVERGED
    np.testing.assert_array_equal(default.final_population, single.final_population)
