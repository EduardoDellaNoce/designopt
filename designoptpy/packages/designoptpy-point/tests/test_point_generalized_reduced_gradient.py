# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Verify reduced-gradient optimality, restoration and accounting."""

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
from designoptpy.point.methods.generalized_reduced_gradient import (
    GeneralizedReducedGradientIteration,
    GeneralizedReducedGradientOptions,
    generalized_reduced_gradient,
)


@pytest.mark.parametrize("number", [6, 12, 14, 15, 28])
def test_restored_steps_reach_the_reference_minimum(number: int) -> None:
    """Every accepted design meets the equations and the original source tolerances."""
    case = hock_schittkowski(number)
    options = GeneralizedReducedGradientOptions()
    result = generalized_reduced_gradient(case.problem, options=options)
    assert result.success and result.feasible
    np.testing.assert_allclose(result.point, case.design, atol=2e-6)
    assert result.objective_value == pytest.approx(case.value, abs=1e-8)
    assert result.stationarity_evidence is not None and result.stationarity_evidence.stationary
    assert result.final_constraints is not None and result.final_constraints.feasible()[0]
    for step in result.history:
        assert isinstance(step, GeneralizedReducedGradientIteration)
        assert case.problem.domain_contains(step.point)[0]
        values = case.problem.evaluate_constraints(step.point)
        assert values.feasible()[0]
        assert np.all(step.slacks >= 0)
        np.testing.assert_allclose(
            values.inequality[0] + step.slacks, 0, atol=options.newton_tolerance
        )
        np.testing.assert_allclose(values.equality[0], 0, atol=options.newton_tolerance)
    last = result.history[-1]
    assert isinstance(last, GeneralizedReducedGradientIteration)
    assert (
        last.reduced_gradient_norm is not None and last.reduced_gradient_norm <= options.tolerance
    )


def test_heat_balance_slacks_allow_descent_from_the_published_start() -> None:
    """Residuals in different units must not stall the HS106 search at a feasible point."""
    case = hock_schittkowski(106)
    result = generalized_reduced_gradient(case.problem)
    assert result.success and result.feasible
    assert result.stationarity_evidence is not None and result.stationarity_evidence.stationary
    assert result.objective_value == pytest.approx(case.value, abs=1e-6)


def test_large_blocked_column_does_not_hide_a_feasible_descent_direction() -> None:
    """At x = 0 the other variables can move along y = -z despite the large coefficient."""
    problem = OptimizationProblem.from_bounds(
        lambda x: -2 * x[:, 1] - x[:, 2],
        [0, 0, 0],
        [0, -1, -1],
        [1, 1, 1],
        linear_constraints=LinearConstraints(
            3, equality_matrix=np.array([[1e8, 1, 1]]), equality_rhs=np.zeros(1)
        ),
    )
    result = generalized_reduced_gradient(problem)
    assert result.success and result.feasible
    np.testing.assert_allclose(result.point, [0, 1, -1], atol=1e-8)
    assert result.objective_value == pytest.approx(-1)


@pytest.mark.parametrize("limit", [1.0, 32.0])
def test_roundoff_in_an_initial_slack_does_not_block_another_variable(limit: float) -> None:
    """A nearly active inequality on x must still allow descent in y."""
    problem = OptimizationProblem.from_bounds(
        lambda x: -x[:, 0] - x[:, 1],
        [np.nextafter(limit, 0.0), 100],
        [0, 0],
        [limit + 1, 102],
        linear_constraints=LinearConstraints(2, np.array([[1, 0]]), np.array([limit])),
    )
    result = generalized_reduced_gradient(problem, gradient_function=lambda _, x: -np.ones(2))
    assert result.success and result.feasible
    np.testing.assert_allclose(result.point, [limit, 102], atol=1e-12)
    assert result.objective_value == pytest.approx(-limit - 102)


def test_fixed_coefficients_do_not_scale_the_superbasic_slack() -> None:
    """A large coefficient of a fixed variable must not magnify a feasible descent step."""
    problem = OptimizationProblem.from_bounds(
        lambda x: (x[:, 1] + 1) ** 2,
        [0, 0],
        [0, -np.inf],
        [0, np.inf],
        linear_constraints=LinearConstraints(2, np.array([[1e8, 1]]), np.zeros(1)),
    )
    result = generalized_reduced_gradient(
        problem, gradient_function=lambda _, x: np.array([0, 2 * (x[1] + 1)])
    )
    assert result.success and result.feasible
    np.testing.assert_allclose(result.point, [0, -1], atol=1e-12)
    assert result.objective_value == pytest.approx(0)


def test_infeasible_start_needs_newton_corrections_before_descent() -> None:
    """A failed Newton solve cannot produce a feasible iteration or an infeasibility proof."""
    problem = hock_schittkowski(6).problem
    failed = generalized_reduced_gradient(
        problem, options=GeneralizedReducedGradientOptions(max_restorations=0)
    )
    assert failed.status is OptimizationStatus.NO_FEASIBLE_STEP
    assert not failed.history and not failed.success and not failed.feasible
    recovered = generalized_reduced_gradient(
        problem, options=GeneralizedReducedGradientOptions(max_iterations=1)
    )
    assert recovered.status is OptimizationStatus.MAX_ITERATIONS
    first = recovered.history[0]
    assert isinstance(first, GeneralizedReducedGradientIteration)
    assert first.newton_iterations > 0 and first.reduced_gradient_norm is None
    assert recovered.feasible


def test_newton_damping_recovers_a_start_with_no_alternative_basis() -> None:
    """A small derivative can require many halvings before an equation error decreases."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [0.001],
        [0],
        [np.inf],
        constraints=NonlinearConstraints(equality=lambda x: x[:, 0] ** 2 - 1),
    )
    result = generalized_reduced_gradient(problem)
    assert result.success
    assert result.point[0] == pytest.approx(1.0)


def test_rank_loss_is_not_a_zero_reduced_gradient() -> None:
    """A singular Jacobian cannot certify stationarity even at a feasible start."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [0],
        [-1],
        [1],
        constraints=NonlinearConstraints(equality=lambda x: x[:, 0] ** 2),
    )
    result = generalized_reduced_gradient(problem)
    assert result.status is OptimizationStatus.NUMERICAL_ERROR and not result.success
    assert result.feasible and result.stationarity_evidence is None


def test_zero_slack_leaves_the_basis_and_stops_descent() -> None:
    """An active inequality can stop a nonzero objective gradient after a basis exchange."""
    problem = OptimizationProblem.from_bounds(
        lambda rows: -rows[:, 1],
        [4, 0],
        [4, 0],
        [4, 1],
        constraints=NonlinearConstraints(inequality=lambda rows: rows[:, 1] - 0.5),
    )
    result = generalized_reduced_gradient(problem)
    assert result.success
    np.testing.assert_allclose(result.point, [4, 0.5], atol=1e-9)
    last = result.history[-1]
    assert isinstance(last, GeneralizedReducedGradientIteration)
    assert last.basis_changes > 0 and last.slacks[0] == 0.0
    assert last.reduced_gradient_norm == 0.0


def test_objective_denial_keeps_the_accepted_constraint_witness() -> None:
    """An interrupted trial must not replace the incumbent or escape the callback budget."""
    objectives: list[float] = []
    constraints: list[float] = []

    def objective(rows: FloatArray) -> FloatArray:
        objectives.extend(rows[:, 0])
        return -rows[:, 0]

    def inequality(rows: FloatArray) -> FloatArray:
        constraints.extend(rows[:, 0])
        return rows[:, 0] - 0.5

    problem = OptimizationProblem.from_bounds(
        objective, [0.2], [0], [1], constraints=NonlinearConstraints(inequality=inequality)
    )
    result = generalized_reduced_gradient(
        problem,
        options=GeneralizedReducedGradientOptions(max_evaluations=3),
        gradient_function=lambda _, x: np.array([-1.0]),
        jacobian_function=lambda _, x: (np.ones((1, 1)), np.empty((0, 1))),
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.problem is problem and result.point[0] == 0.2
    assert result.final_constraints is not None
    assert result.final_constraints.inequality[0, 0] == pytest.approx(-0.3)
    assert len(objectives) == result.counts.objective == 1
    assert len(constraints) == result.counts.constraints == 2
    assert all(0 <= x <= 1 for x in objectives + constraints)


def test_native_stop_needs_independent_stationarity_evidence() -> None:
    """A loose native tolerance cannot turn a failed or denied check into success."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0], [0], [-1], [1])
    failed = generalized_reduced_gradient(
        problem, options=GeneralizedReducedGradientOptions(tolerance=1.1)
    )
    assert failed.status is OptimizationStatus.STALLED and not failed.success
    assert failed.stationarity_evidence is not None
    assert failed.stationarity_evidence.measure == pytest.approx(1.0)
    denied = generalized_reduced_gradient(
        problem,
        options=GeneralizedReducedGradientOptions(
            tolerance=1.1,
            max_evaluations=2,
            derivative_policy=DerivativePolicy(first_derivative_stencil="two-point"),
        ),
    )
    assert denied.status is OptimizationStatus.MAX_EVALUATIONS and not denied.success
    assert denied.stationarity_evidence is None


def test_callback_precedes_verification_without_history() -> None:
    """A callback stop at a stationary point survives history thinning."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0], [0], [0], [1])
    options = GeneralizedReducedGradientOptions(history_limit=0, stop_callback=lambda _: True)
    result = generalized_reduced_gradient(problem, options=options)
    assert result.status is OptimizationStatus.STOPPED and result.n_iterations == 1
    assert not result.history and result.stationarity_evidence is None


def test_invalid_newton_controls_are_rejected() -> None:
    """A nonfinite tolerance must not bypass feasibility restoration."""
    with pytest.raises(ValueError, match="newton_tolerance"):
        GeneralizedReducedGradientOptions(newton_tolerance=np.inf)
    with pytest.raises(ValueError, match="max_restorations"):
        GeneralizedReducedGradientOptions(max_restorations=-1)
