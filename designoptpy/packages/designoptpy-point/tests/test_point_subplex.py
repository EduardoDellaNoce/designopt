# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check bounded Subplex cycles and their observations."""

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import more_garbow_hillstrom, sphere
from designoptpy.point.evaluation import EvaluationOptions, logarithmic_barrier
from designoptpy.point.methods.subplex import SubplexIteration, SubplexOptions, subplex
from designoptpy.point.problem import EvaluationBudget, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import IterationRecord, OptimizationStatus


def test_subplex_rosenbrock_minimum() -> None:
    """The repeated two-coordinate simplex reaches the Moré-Garbow-Hillstrom reference minimum."""
    reference = more_garbow_hillstrom(1)
    problem = OptimizationProblem.from_bounds(
        reference.problem.to_optimization_problem().objective,
        reference.problem.initial_design,
        [-2, -2],
        [2, 2],
    )
    result = subplex(problem)
    assert result.success
    np.testing.assert_allclose(result.point, reference.design, atol=1e-5)
    assert result.objective_value == pytest.approx(reference.value, abs=1e-10)
    last = result.history[-1]
    assert isinstance(last, SubplexIteration)
    assert last.step_norm <= SubplexOptions().step_tolerance


def test_moving_coordinates_regroup_and_reorient_the_steps() -> None:
    """The two exact first-cycle moves determine the next partition and signed scale."""
    target = np.array([0, 0.125, 0, 0, 0, 0, 0.125, 4])
    seen: list[SubplexIteration] = []

    def objective(points: FloatArray) -> FloatArray:
        assert np.all((points[:, :-1] >= 0) & (points[:, :-1] <= 1))
        assert np.all(points[:, -1] == 4)
        return sphere(points - target)

    def stop(record: IterationRecord) -> bool:
        assert isinstance(record, SubplexIteration)
        seen.append(record)
        return record.iteration == 2

    problem = OptimizationProblem.from_bounds(
        objective, [0] * 7 + [4], [0] * 7 + [4], [1] * 7 + [4]
    )
    options = SubplexOptions(
        initial_step=0.125,
        step_tolerance=0.02,
        stop_callback=stop,
        history_limit=1,
        retain_evaluations=True,
    )
    result = subplex(problem, options=options)
    first, second = seen
    assert first.subspaces == ((0, 1), (2, 3, 4, 5, 6))
    assert second.subspaces == ((1, 6), (0, 2), (3, 4, 5))
    assert first.step_norm == 0.125
    np.testing.assert_allclose(second.steps, np.array([-1, 1, -1, -1, -1, -1, 1, 0]) / 28)
    assert not second.steps.flags.writeable
    assert second.step_norm == pytest.approx(1 / 112)
    assert second.evaluation is not None
    np.testing.assert_array_equal(second.evaluation.point, target)
    assert result.history == (second,)
    assert result.counts.subproblems == 5
    assert result.status is OptimizationStatus.STOPPED


def test_budget_stop_keeps_the_best_observation_and_its_witness() -> None:
    """A denied expansion keeps the improving reflection without another constraint query."""
    observations: list[float] = []

    def constraint(points: FloatArray) -> FloatArray:
        observations.extend(points[:, 0])
        return points[:, 0] - 1

    problem = OptimizationProblem.from_bounds(
        lambda points: -points[:, 0],
        [0],
        [0],
        [1],
        constraints=NonlinearConstraints(inequality=constraint),
        evaluation_budget=EvaluationBudget(total=7),
    )
    result = subplex(problem, options=SubplexOptions(initial_step=0.125))
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.n_iterations == 0 and result.counts.subproblems == 1
    assert observations == [0, 0.125, 0.25]
    assert result.counts.objective == result.counts.constraints == 3
    assert result.objective_value == -0.25
    assert result.final_constraints is not None
    np.testing.assert_array_equal(result.final_constraints.inequality, [[-0.75]])
    denied = subplex(problem, options=SubplexOptions(max_evaluations=1))
    assert denied.status is OptimizationStatus.MAX_EVALUATIONS
    assert np.isnan(denied.objective_value) and denied.feasible is None


def test_infinite_barrier_does_not_certify_small_steps() -> None:
    """At the barrier boundary every observation is feasible but has infinite merit."""
    problem = OptimizationProblem.from_bounds(
        sphere,
        [0],
        [-1],
        [1],
        constraints=NonlinearConstraints(inequality=lambda rows: np.zeros(len(rows))),
    )
    evaluation = EvaluationOptions(penalty_constant=1, inequality_barrier=logarithmic_barrier)
    result = subplex(problem, options=SubplexOptions(evaluation=evaluation))
    assert result.feasible and not result.success
    assert result.status is OptimizationStatus.NO_FINITE_CANDIDATE


def test_unrepresentable_offset_does_not_certify_a_zero_step() -> None:
    """A narrow physical interval cannot turn a lost simplex edge into convergence."""
    problem = OptimizationProblem.from_bounds(sphere, [1], [1], [np.nextafter(1.0, 2.0)])
    result = subplex(problem)
    assert result.status is OptimizationStatus.NO_REPRESENTABLE_PROGRESS
    assert not result.success


def test_reduction_factors_must_contract() -> None:
    """The options reject both a nonshrinking simplex and an undefined step ratio."""
    with pytest.raises(ValueError, match="simplex_reduction"):
        SubplexOptions(simplex_reduction=1)
    with pytest.raises(ValueError, match="step_reduction"):
        SubplexOptions(step_reduction=0)
