# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check square-system observations, counted work, and qualification of equation results."""

from time import perf_counter

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.equations import (
    EquationOptions,
    EquationProblem,
    EquationResult,
    _EquationEvaluator,
)
from designoptpy.point.problem import Bounds, EvaluationBudget
from designoptpy.point.results import EvaluationBudgetExceededError, OptimizationStatus


def _result(
    evaluator: _EquationEvaluator,
    point: FloatArray,
    residuals: FloatArray | None,
    status: OptimizationStatus,
) -> EquationResult:
    """Request a qualification without running a particular equation algorithm."""
    return evaluator.result(
        point=point,
        residuals=residuals,
        initial_value=float("nan") if residuals is None else float(np.max(np.abs(residuals))),
        status=status,
        message=status.value,
        n_iterations=0,
        history=[],
        started=perf_counter(),
    )


def test_equations_check_square_shape_and_box_before_accepting_observations() -> None:
    """A known empty shape needs no call, and a rectangular residual cannot enter a run."""
    calls: list[int] = []

    def residual(points: FloatArray) -> FloatArray:
        calls.append(len(points))
        return points[:, :1]

    problem = EquationProblem(residual, np.zeros((1, 2)), bounds=Bounds(np.zeros(2), np.ones(2)))
    assert problem.evaluate_residuals(np.empty((0, 2))).shape == (0, 2)
    with pytest.raises(ValueError, match="bounds"):
        problem.evaluate_residuals([[2.0, 0.0]])
    assert calls == []
    with pytest.raises(ValueError, match="one residual per design variable"):
        _EquationEvaluator(problem, EquationOptions()).residual(problem.initial_design)
    assert calls == [1]


def test_root_check_uses_each_component_and_keeps_callback_priority() -> None:
    """Two components at tolerance pass the root test, unless the callback stopped the run."""
    problem = EquationProblem(lambda points: points[0], np.array([-0.5, 0.5]))
    evaluator = _EquationEvaluator(problem, EquationOptions(residual_tolerance=0.5))
    point = problem.initial_design
    residuals = evaluator.residual(point)
    result = _result(evaluator, point, residuals, OptimizationStatus.CONVERGED)
    assert result.success and result.residual_norm == result.objective_value == 0.5
    assert result.counts.objective == 1 and result.counts.gradient == 0
    np.testing.assert_array_equal(result.merit_function(point), [0.5])
    stopped = _result(evaluator, point, residuals, OptimizationStatus.STOPPED)
    assert stopped.status is OptimizationStatus.STOPPED and not stopped.success
    residuals[:] = 0.0
    assert not _result(evaluator, point, residuals, OptimizationStatus.CONVERGED).success
    np.testing.assert_array_equal(result.final_residuals, [-0.5, 0.5])


def test_stationary_nonroot_requires_a_checked_gradient_at_the_returned_point() -> None:
    """The bound blocks descent at zero, and this gradient gives no evidence at one."""
    problem = EquationProblem(
        lambda x: x + 1.0,
        np.zeros(1),
        jacobian=lambda x: np.ones((1, 1)),
        bounds=Bounds(np.zeros(1), np.ones(1)),
    )
    evaluator = _EquationEvaluator(problem, EquationOptions())
    point = problem.initial_design
    residuals = evaluator.residual(point)
    evaluator.jacobian(point, residuals)
    stationary = OptimizationStatus.RESIDUAL_STATIONARY
    result = _result(evaluator, point, residuals, stationary)
    assert result.status is stationary and not result.success
    assert result.gradient_norm == 0.0 and result.residual_norm == 1.0
    assert result.counts.objective == result.counts.gradient == 1
    other = np.ones(1)
    stale = _result(evaluator, other, evaluator.residual(other), stationary)
    assert stale.status is OptimizationStatus.STALLED and stale.gradient_norm is None


@pytest.mark.parametrize(
    ("terms", "expected"),
    [
        ([1e16, 1.0, -1e16], 1.0),
        ([1e-8, 2.0**-82], np.nextafter(1e-8, np.inf)),
        ([2.0**180, 2.0**120, 2.0**60, 1.0, 1.0, -(2.0**180), -(2.0**120), -(2.0**60)], 2.0),
    ],
)
def test_roundoff_cannot_certify_a_nonstationary_residual(
    terms: list[float], expected: float
) -> None:
    """Cancellation and rounding ties must preserve the stationarity verdict."""
    matrix = np.zeros((len(terms), len(terms)))
    matrix[:, 0] = terms
    problem = EquationProblem(
        lambda x: x @ matrix.T + 1.0,
        np.zeros(len(terms)),
        jacobian=lambda x: matrix,
    )
    evaluator = _EquationEvaluator(problem, EquationOptions())
    point = problem.initial_design
    residuals = evaluator.residual(point)
    _, norm = evaluator.jacobian(point, residuals)
    assert norm == expected
    result = _result(evaluator, point, residuals, OptimizationStatus.RESIDUAL_STATIONARY)
    assert result.status is OptimizationStatus.STALLED


def test_overflow_is_unavailable_even_when_the_box_blocks_descent() -> None:
    """Projection cannot hide an overflow in the gradient of the squared residual."""
    problem = EquationProblem(
        lambda x: 1e200 * (1.0 + x),
        np.zeros(1),
        jacobian=lambda x: np.full((1, 1), 1e200),
        bounds=Bounds(np.zeros(1), np.ones(1)),
    )
    evaluator = _EquationEvaluator(problem, EquationOptions())
    point = problem.initial_design
    residuals = evaluator.residual(point)
    _, norm = evaluator.jacobian(point, residuals)
    assert norm is None
    result = _result(evaluator, point, residuals, OptimizationStatus.NUMERICAL_ERROR)
    assert result.gradient_norm is None and result.residual_norm == 1e200
    assert result.status is OptimizationStatus.NUMERICAL_ERROR and not result.success


@pytest.mark.parametrize(("budget", "cap"), [(3, 5), (5, 3)])
def test_numerical_restart_counts_probes_and_denies_an_entire_batch(budget: int, cap: int) -> None:
    """The smaller cap admits one two-row restart and rejects a second before the call."""
    calls: list[int] = []

    def residual(points: FloatArray) -> FloatArray:
        calls.append(len(points))
        assert np.all(points >= 0.0)
        return 2.0 * points + 3.0

    def analytic(point: FloatArray) -> FloatArray:
        raise AssertionError("A numerical restart must use residual probes.")

    problem = EquationProblem(
        residual,
        np.zeros(1),
        jacobian=analytic,
        bounds=Bounds(np.zeros(1), np.ones(1)),
        evaluation_budget=EvaluationBudget(budget),
    )
    options = EquationOptions(max_evaluations=cap, evaluation_batch_size=None)
    evaluator = _EquationEvaluator(problem, options)
    point = problem.initial_design
    residuals = evaluator.residual(point)
    jacobian, norm = evaluator.jacobian(point, residuals, force_numerical=True)
    np.testing.assert_allclose(jacobian, [[2.0]])
    assert norm == 0.0
    with pytest.raises(EvaluationBudgetExceededError):
        evaluator.jacobian(point, residuals, force_numerical=True)
    result = _result(evaluator, point, residuals, OptimizationStatus.MAX_EVALUATIONS)
    assert calls == [1, 2]
    assert result.counts.objective == 3 and result.counts.objective_batches == 2
    assert result.counts.gradient == 2 and result.gradient_norm is None
    assert result.budget_exhausted and not result.success
