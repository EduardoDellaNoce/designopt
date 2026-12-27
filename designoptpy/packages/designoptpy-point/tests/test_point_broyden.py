# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check secant equations, line search decisions and evidence for Broyden's methods."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point import Bounds, EvaluationBudget, OptimizationStatus
from designoptpy.point.benchmarks import more_garbow_hillstrom
from designoptpy.point.equations import EquationProblem
from designoptpy.point.methods.broyden import BroydenIteration, BroydenOptions, broyden


@pytest.mark.parametrize("number", [7, 13, 30, 31])
@pytest.mark.parametrize("update", ["good", "bad"])
def test_reference_roots(number: int, update: str) -> None:
    """Both secant methods reach the Moré-Garbow-Hillstrom roots."""
    case = more_garbow_hillstrom(number)
    system = EquationProblem(case.problem.residual, case.problem.initial_design)
    options = BroydenOptions(update=update, retain_derivatives=False, history_limit=1)
    result = broyden(system, options=options)
    assert result.success and result.status is OptimizationStatus.CONVERGED
    # Powell singular has quadratic residuals along the null space at the root.
    assert_allclose(result.point, case.design, atol=1e-4 if number == 13 else 1e-7)
    assert_allclose(system.evaluate_residuals(result.point), 0.0, atol=options.residual_tolerance)
    assert len(result.history) == 1
    last = result.history[0]
    assert isinstance(last, BroydenIteration)
    assert last.model.size == 0
    assert last.objective_value == result.residual_norm


@pytest.mark.parametrize(("update", "second_x"), [("good", 3 / 5), ("bad", 8 / 13)])
def test_rank_one_correction(update: str, second_x: float) -> None:
    """The first step (1, 1) changes F by (3/2, 1), giving different second steps."""
    system = EquationProblem(
        lambda x: x - 1 + np.array([0.5, 0.0]) * x**2,
        np.zeros(2),
        jacobian=lambda x: np.diag([1 + x[0], 1.0]),
    )
    result = broyden(system, options=BroydenOptions(update=update, max_iterations=2))
    assert result.counts.gradient == 1
    assert_allclose(result.point, [second_x, 1.0])


def test_nonmonotone_allowance_and_step_penalty() -> None:
    """The full step raises the norm by 5% and passes only with enough allowance."""
    system = EquationProblem(
        lambda x: x - 1 + 1.05 * x**2, np.zeros(1), jacobian=lambda x: np.diag(1 + 2.1 * x)
    )
    options = BroydenOptions(max_iterations=1, initial_allowance=0.1)
    full = broyden(system, options=options)
    assert full.objective_value == pytest.approx(1.05)
    for strict in (
        replace(options, initial_allowance=0.04),
        replace(options, sufficient_decrease=0.1),
    ):
        shorter = broyden(system, options=strict)
        assert_array_equal(shorter.point, [0.5])


def test_restart_replaces_the_secant_with_numerical_probes() -> None:
    """A misleading secant slope of -0.05 needs a fresh slope of -1.1 at x = 1."""
    system = EquationProblem(
        lambda x: x - 1 - 1.05 * x**2, np.zeros(1), jacobian=lambda x: np.diag(1 - 2.1 * x)
    )
    options = BroydenOptions(max_backtracks=0, max_iterations=4)
    result = broyden(system, options=options)
    last = result.history[-1]
    assert isinstance(last, BroydenIteration) and last.restarted
    assert_allclose(last.point, [1 / 22])
    assert result.counts.gradient == 2
    assert result.counts.objective == 7  # Initial row, four trials and two probes.
    interrupted = broyden(system, options=replace(options, max_evaluations=5))
    assert interrupted.status is OptimizationStatus.MAX_EVALUATIONS and not interrupted.success
    assert interrupted.n_iterations == 3
    assert interrupted.counts.objective == 5
    assert interrupted.gradient_norm is None
    assert_array_equal(interrupted.point, [1.0])


def test_small_denominator_keeps_the_model() -> None:
    """A small relative displacement cannot overwrite the Jacobian model."""
    system = EquationProblem(
        lambda x: x**2 - 99, np.array([10.0]), jacobian=lambda x: np.diag(2 * x)
    )
    result = broyden(system, options=BroydenOptions(max_iterations=2, update_tolerance=1e-4))
    first, second = result.history
    assert isinstance(first, BroydenIteration) and not first.updated
    assert isinstance(second, BroydenIteration)
    assert_array_equal(second.model, [[20.0]])


def test_stationary_nonroot_requires_a_fresh_check_inside_the_box() -> None:
    """A bound blocks descent at a non-root after a step from the interior."""
    bounds = Bounds(np.zeros(1), np.array([2.0]))
    rows = 0

    def residual(points: FloatArray) -> FloatArray:
        nonlocal rows
        assert np.all(bounds.contains(points))
        rows += len(points)
        return points + 1

    system = EquationProblem(residual, np.ones(1), bounds=bounds)
    result = broyden(system)
    assert result.status is OptimizationStatus.RESIDUAL_STATIONARY and not result.success
    assert result.gradient_norm == 0 and result.residual_norm == 1
    assert result.counts.gradient is not None and result.counts.gradient >= 2
    assert result.counts.objective == rows


def test_nonzero_minimum_uses_the_true_derivative() -> None:
    """At x = 0 the true derivative vanishes while the last secant slope is one."""
    system = EquationProblem(lambda x: x**2 + 1, np.ones(1), jacobian=lambda x: np.diag(2 * x))
    result = broyden(system, options=BroydenOptions(max_backtracks=0))
    assert result.status is OptimizationStatus.RESIDUAL_STATIONARY and not result.success
    assert result.gradient_norm == 0 and result.residual_norm == 1
    assert_array_equal(result.point, [0.0])


def test_budget_during_search_keeps_only_completed_iterations() -> None:
    """The denied second trial cannot change the point or call the stop rule."""
    system = EquationProblem(
        lambda x: x**2 - 4,
        np.array([0.1]),
        jacobian=lambda x: np.diag(2 * x),
        evaluation_budget=EvaluationBudget(total=2),
    )
    result = broyden(system, options=BroydenOptions(stop_callback=lambda record: True))
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.counts.objective == 2 and result.counts.subproblems == 1
    assert result.n_iterations == 0 and not result.history
    assert_array_equal(result.point, system.initial_design)


def test_callback_precedes_root_test() -> None:
    """A stop on the exact root keeps the observation without a success flag."""
    system = EquationProblem(lambda x: x, np.ones(1), jacobian=lambda x: np.eye(1))
    result = broyden(system, options=BroydenOptions(stop_callback=lambda record: True))
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert result.residual_norm == 0


def test_unrepresentable_gradient_is_unavailable() -> None:
    """Overflow in the fresh gradient cannot establish stationarity."""
    system = EquationProblem(lambda x: x * 1e200, np.ones(1), jacobian=lambda x: np.eye(1) * 1e200)
    result = broyden(system)
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert result.gradient_norm is None and not result.success


def test_invalid_update_fails_before_evaluation() -> None:
    """Unknown model choices name the option that needs correction."""
    with pytest.raises(ValueError, match="update"):
        BroydenOptions(update="inverse")
