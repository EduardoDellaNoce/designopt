# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check constrained optimization by quadratic approximations (COBYQA)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    EvaluationBudget,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
)
from designoptpy.point.benchmarks import hock_schittkowski
from designoptpy.point.methods.cobyqa import CobyqaIteration, CobyqaOptions, cobyqa
from designoptpy.point.results import IterationRecord


@pytest.mark.parametrize("number", [6, 14, 71, 76])
def test_reference_minima_with_active_constraints(number: int) -> None:
    """The Hock-Schittkowski examples exercise curved equations, inequalities and bounds."""
    case = hock_schittkowski(number)
    result = cobyqa(case.problem)
    assert result.success and result.feasible
    assert result.objective_value == pytest.approx(case.value, abs=1e-8)
    np.testing.assert_allclose(result.point, case.design, atol=2e-6)
    assert result.final_constraints is not None and result.final_constraints.feasible()[0]
    assert result.stationarity_evidence is None
    assert result.counts.gradient == result.counts.hessian == 0
    last = result.history[-1]
    assert isinstance(last, CobyqaIteration) and last.radius == CobyqaOptions().final_radius
    assert last.model_hessians is None


def test_tangent_releases_a_bound_that_blocks_descent() -> None:
    """The unconstrained minimum crosses both lower bounds, but only the second binds."""
    problem = OptimizationProblem.from_bounds(
        lambda x: (
            0.5 * ((x[:, 0] - 2 * x[:, 1]) ** 2 + x[:, 1] ** 2) - 0.1 * x[:, 0] + 0.3 * x[:, 1]
        ),
        [0, 0],
        [0, 0],
        [np.inf, np.inf],
    )
    result = cobyqa(problem, options=CobyqaOptions(n_interpolation_points=6, final_radius=1.0))
    np.testing.assert_allclose(result.point, [0.1, 0.0], atol=1e-12)
    assert result.objective_value == pytest.approx(-0.005)


def test_normal_step_reduces_violation_at_a_corner() -> None:
    """Clipping the unconstrained least-squares step to the corner would erase descent."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.zeros(len(x)),
        [0, 0],
        [0, 0],
        [np.inf, np.inf],
        linear_constraints=LinearConstraints(
            2,
            equality_matrix=np.array([[1.0, -2.0], [0.0, 1.0]]),
            equality_rhs=np.array([1.0, -1.0]),
        ),
    )
    result = cobyqa(problem, options=CobyqaOptions(initial_radius=10.0, final_radius=10.0))
    assert result.status is OptimizationStatus.INFEASIBLE
    np.testing.assert_allclose(result.point, [1.0, 0.0], atol=1e-12)


def test_full_models_capture_cross_terms_without_moving_fixed_coordinates() -> None:
    """The same bounded samples determine objective and constraint curvature."""
    rows: list[FloatArray] = []

    def objective(x: FloatArray) -> FloatArray:
        rows.extend(x.copy())
        return (x[:, 0] + x[:, 1]) ** 2 + x[:, 1] ** 2

    problem = OptimizationProblem.from_bounds(
        objective,
        [0.0, 0.0, 3.0],
        [0.0, 0.0, 3.0],
        [0.5, 2.0, 3.0],
        constraints=NonlinearConstraints(inequality=lambda x: 0.25 - x[:, 0] * x[:, 1]),
    )
    options = CobyqaOptions(n_interpolation_points=6, retain_model=True)
    result = cobyqa(problem, options=options)
    assert result.success and np.all(problem.bounds.contains(np.array(rows)))
    np.testing.assert_allclose(result.point, [0.5, 0.5, 3.0], atol=1e-6)
    assert result.counts.objective == result.counts.constraints == len(rows)
    steps = [s for s in result.history if isinstance(s, CobyqaIteration)]
    first = steps[0]
    assert first.interpolation_points is not None and first.interpolation_points.shape == (6, 3)
    assert first.model_hessians is not None and not first.model_hessians.flags.writeable
    np.testing.assert_allclose(
        first.model_hessians, [[[2, 2], [2, 4]], [[0, -1], [-1, 0]]], atol=1e-12
    )
    assert result.counts.subproblems == sum(
        (s.normal_step is not None) + (s.step_kind == "geometry") for s in steps
    )
    for record in steps:
        if record.trial_point is not None:
            distance = np.linalg.norm(record.trial_point - record.model_center)
            assert distance <= record.trust_radius + 1e-12


def test_restoration_can_require_an_objective_increase() -> None:
    """The merit penalty must compensate for the cost of satisfying the equation."""
    problem = OptimizationProblem.from_bounds(
        lambda x: -10 * x[:, 0] - x[:, 1],
        [1.0, 0.0],
        [0.0, 0.0],
        [2.0, np.inf],
        constraints=NonlinearConstraints(equality=lambda x: x[:, 0] - 0.25),
        linear_constraints=LinearConstraints(2, np.ones((1, 2)), np.array([0.6])),
    )
    result = cobyqa(problem)
    assert result.success
    np.testing.assert_allclose(result.point, [0.25, 0.35], atol=1e-6)
    last = result.history[-1]
    assert isinstance(last, CobyqaIteration) and last.penalty > 9.0
    assert result.objective_value == pytest.approx(-2.85)


def test_inconsistent_equations_cannot_support_a_success_claim() -> None:
    """The least-squares compromise is infeasible even at the final radius."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.zeros(len(x)),
        [0.0],
        [-2.0],
        [2.0],
        constraints=NonlinearConstraints(equality=lambda x: np.column_stack((x, 2 * x - 1))),
    )
    result = cobyqa(problem)
    assert result.status is OptimizationStatus.INFEASIBLE
    assert not result.success and not result.feasible
    np.testing.assert_allclose(result.point, [0.4], atol=1e-7)
    assert result.constraint_violation == pytest.approx(0.4)


def test_budget_interruption_preserves_the_last_complete_witness() -> None:
    """A denied constraint row cannot change the center or cause a second query."""
    calls = 0

    def residuals(x: FloatArray) -> FloatArray:
        nonlocal calls
        calls += len(x)
        return x[:, 0] - 2 * calls

    problem = OptimizationProblem.from_bounds(
        lambda x: -x[:, 0],
        [0.0],
        [-2.0],
        [3.0],
        constraints=NonlinearConstraints(inequality=residuals),
    )
    denied = cobyqa(replace(problem, evaluation_budget=EvaluationBudget(total=0)))
    assert denied.status is OptimizationStatus.MAX_EVALUATIONS and not denied.success
    assert np.isnan(denied.objective_value) and denied.feasible is None
    assert denied.counts.objective == denied.counts.constraints == calls == 0
    result = cobyqa(problem, options=CobyqaOptions(max_evaluations=5))
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == 3 and result.counts.constraints == calls == 2
    assert result.n_iterations == 0 and result.problem is problem
    np.testing.assert_array_equal(result.point, [1.0])
    assert result.objective_value == -1.0 and result.final_constraints is not None
    np.testing.assert_array_equal(result.final_constraints.inequality, [[-3.0]])


def test_callback_precedes_convergence_with_thinned_history() -> None:
    """The callback can stop on the final step even if only one record stays."""
    iterations: list[int] = []

    def stop(record: IterationRecord) -> bool:
        assert isinstance(record, CobyqaIteration)
        iterations.append(record.iteration)
        return record.step_kind == "converged"

    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0] ** 2, [0], [-1], [1])
    options = CobyqaOptions(history_stride=3, history_limit=1, stop_callback=stop)
    result = cobyqa(problem, options=options)
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert iterations == list(range(1, result.n_iterations + 1))
    assert result.n_iterations > 1 and len(result.history) == 1


def test_fixed_and_unrepresentable_samples_are_distinct() -> None:
    """A fixed box needs no model but rounded duplicate samples cannot establish convergence."""
    fixed = OptimizationProblem.from_bounds(lambda x: x[:, 0], [1], [1], [1])
    result = cobyqa(fixed)
    assert result.success and result.counts.objective == 1 and not result.counts.subproblems
    collapsed = OptimizationProblem.from_bounds(lambda x: x[:, 0], [1e16], [1e16], [1e16 + 2])
    failure = cobyqa(collapsed)
    assert failure.status is OptimizationStatus.NO_REPRESENTABLE_PROGRESS and not failure.success


def test_radius_and_model_domains() -> None:
    """Reject invalid radii, evaluation caps and sample counts before model fitting."""
    with pytest.raises(ValueError, match="initial_radius"):
        CobyqaOptions(initial_radius=np.inf)
    with pytest.raises(ValueError, match="final_radius"):
        CobyqaOptions(initial_radius=0.1, final_radius=0.5)
    with pytest.raises(ValueError, match="max_evaluations"):
        CobyqaOptions(max_evaluations=0)
    with pytest.raises(ValueError, match="n_interpolation_points"):
        cobyqa(hock_schittkowski(6).problem, options=CobyqaOptions(n_interpolation_points=7))
