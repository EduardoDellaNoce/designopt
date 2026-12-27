# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check working sets, merit descent and elastic recovery in reduced-Hessian SQP."""

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    DerivativePolicy,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
)
from designoptpy.point.benchmarks import hock_schittkowski
from designoptpy.point.methods.reduced_hessian_sqp import (
    ReducedHessianSqpIteration,
    ReducedHessianSqpOptions,
    reduced_hessian_sqp,
)


@pytest.mark.parametrize("number", [14, 22, 26, 28, 71, 72, 76, 100, 106])
def test_reference_minimum_and_working_set(number: int) -> None:
    """The optimality test must survive changing bounds, negative curvature and row scales."""
    case = hock_schittkowski(number)
    result = reduced_hessian_sqp(case.problem)
    assert result.success and result.feasible
    assert result.stationarity_evidence is not None and result.stationarity_evidence.stationary
    assert result.objective_value == pytest.approx(case.value, abs=1e-6)
    # The quartic term of problem 26 is flat at the solution.
    np.testing.assert_allclose(result.point, case.design, atol=1e-3 if number == 26 else 1e-5)
    assert result.final_constraints is not None
    m = result.final_constraints.inequality.shape[1]
    n = result.point.size
    last = result.history[-1]
    assert isinstance(last, ReducedHessianSqpIteration)
    assert last.optimality_residual is not None
    assert last.optimality_residual <= ReducedHessianSqpOptions().tolerance
    assert not last.elastic_variables.size
    partition = np.concatenate((last.basic, last.superbasic, last.nonbasic))
    np.testing.assert_array_equal(np.sort(partition), np.arange(n + m))
    active = {f"g{i + 1}" for i in np.flatnonzero(last.multipliers[:m] > 1e-6)}
    assert active == {name for name in case.active_set if name.startswith("g")}


def test_descent_penalty_has_minimum_norm() -> None:
    """The first merit update must weight squared residuals in the correct proportions."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.zeros(len(x)),
        [0, 0],
        [-10, -10],
        [10, 10],
        linear_constraints=LinearConstraints(
            2, equality_matrix=np.eye(2), equality_rhs=np.array([1.0, 2.0])
        ),
    )
    result = reduced_hessian_sqp(problem)
    assert result.success
    first = result.history[0]
    assert isinstance(first, ReducedHessianSqpIteration)
    # The unpenalized slope is 5. The required slope is -5/2.
    # The shortest penalty vector satisfies rho[0] + 4*rho[1] = 7.5.
    np.testing.assert_allclose(first.penalties, 7.5 * np.array([1.0, 4.0]) / 17.0)
    assert first.step_length == 1.0


@pytest.mark.parametrize("scale", [1.0, 1e4])
def test_infeasible_linearization_uses_elastic_allowances_then_recovers(scale: float) -> None:
    """A stationary elastic model must retry before abandoning a recoverable start."""
    problem = OptimizationProblem.from_bounds(
        lambda x: scale * x[:, 0] ** 2,
        [0.1],
        [0.0],
        [1.5],
        constraints=NonlinearConstraints(equality=lambda x: 1 - x[:, 0] ** 2),
    )
    result = reduced_hessian_sqp(
        problem,
        gradient_function=lambda _, x: 2 * scale * x,
        jacobian_function=lambda _, x: (np.empty((0, 1)), -2 * x[None, :]),
    )
    first, last = result.history[0], result.history[-1]
    assert isinstance(first, ReducedHessianSqpIteration)
    assert isinstance(last, ReducedHessianSqpIteration)
    # The linearization needs a displacement of 4.95. The box permits only 1.4.
    np.testing.assert_allclose(first.elastic_variables, [0.99 - 0.2 * 1.4, 0.0])
    assert first.optimality_residual is None and not last.elastic_variables.size
    assert result.success and result.point[0] == pytest.approx(1.0)
    # At equal objective and violation weights the elastic objective is constant.
    expected = [1e4] if scale == 1.0 else [1e4, 1e5]
    np.testing.assert_array_equal(first.elastic_weights, expected)
    assert not last.elastic_weights.size
    assert result.counts.subproblems == result.n_iterations + len(expected)


def test_conflicting_constraints_never_pass_on_elastic_variables() -> None:
    """A positive elastic allowance is neither feasibility nor a nonlinear certificate."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2,
        [0.0],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(
            inequality=lambda x: np.column_stack((x[:, 0], 1.0 - x[:, 0]))
        ),
    )
    result = reduced_hessian_sqp(
        problem,
        jacobian_function=lambda _, x: (np.array([[1.0], [-1.0]]), np.empty((0, 1))),
    )
    assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
    last = result.history[-1]
    assert isinstance(last, ReducedHessianSqpIteration)
    np.testing.assert_array_equal(last.elastic_weights, [1e4, 1e5, 1e7, 1e10])
    assert result.counts.subproblems == 1 + last.elastic_weights.size
    assert not result.feasible and not result.success and result.stationarity_evidence is None
    assert result.final_constraints is not None
    np.testing.assert_allclose(result.final_constraints.inequality, [[0.0, 1.0]])


def test_interrupted_trial_keeps_the_accepted_observation() -> None:
    """The budget includes the trial objective even when it denies the constraint row."""
    objectives: list[float] = []
    constraints: list[float] = []

    def objective(x: FloatArray) -> FloatArray:
        objectives.extend(x[:, 0])
        return -x[:, 0]

    def inequality(x: FloatArray) -> FloatArray:
        constraints.extend(x[:, 0])
        return x[:, 0] - 0.5

    problem = OptimizationProblem.from_bounds(
        objective, [0.2], [0.0], [1.0], constraints=NonlinearConstraints(inequality=inequality)
    )
    result = reduced_hessian_sqp(
        problem,
        options=ReducedHessianSqpOptions(max_evaluations=3),
        gradient_function=lambda _, x: np.array([-1.0]),
        jacobian_function=lambda _, x: (np.ones((1, 1)), np.empty((0, 1))),
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.problem is problem and result.point[0] == 0.2
    assert result.final_constraints is not None
    assert result.final_constraints.inequality[0, 0] == pytest.approx(-0.3)
    assert len(objectives) == result.counts.objective == 2
    assert len(constraints) == result.counts.constraints == 1
    assert all(0 <= x <= 1 for x in objectives + constraints)


def test_stationarity_verification_cannot_be_bypassed() -> None:
    """A loose native test cannot excuse failed or missing independent evidence."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0], [0.0], [-1.0], [1.0])
    failed = reduced_hessian_sqp(problem, options=ReducedHessianSqpOptions(tolerance=1.1))
    assert failed.status is OptimizationStatus.STALLED and not failed.success
    assert failed.stationarity_evidence is not None
    assert failed.stationarity_evidence.measure == pytest.approx(1.0)
    denied = reduced_hessian_sqp(
        problem,
        options=ReducedHessianSqpOptions(
            tolerance=1.1,
            max_evaluations=2,
            derivative_policy=DerivativePolicy(first_derivative_stencil="two-point"),
        ),
    )
    assert denied.status is OptimizationStatus.MAX_EVALUATIONS and not denied.success
    assert denied.stationarity_evidence is None


def test_callback_precedes_convergence_without_history() -> None:
    """Disabling history must preserve callback priority on the last iteration."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0], [0.0], [0.0], [1.0])
    result = reduced_hessian_sqp(
        problem,
        options=ReducedHessianSqpOptions(
            history_limit=0,
            stop_callback=lambda _: True,
        ),
    )
    assert result.status is OptimizationStatus.STOPPED and result.n_iterations == 1
    assert not result.history and result.stationarity_evidence is None


def test_invalid_memory_and_elastic_weight_raise() -> None:
    """A missing secant history or an infinite elastic weight makes the model invalid."""
    with pytest.raises(ValueError, match="memory"):
        ReducedHessianSqpOptions(memory=0)
    with pytest.raises(ValueError, match="elastic_weight"):
        ReducedHessianSqpOptions(elastic_weight=np.inf)
