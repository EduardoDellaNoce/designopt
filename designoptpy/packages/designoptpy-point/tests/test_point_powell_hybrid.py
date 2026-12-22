# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Powell hybrid steps, Jacobian refreshes and root evidence."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point import Bounds, OptimizationStatus
from designoptpy.point.benchmarks import more_garbow_hillstrom
from designoptpy.point.equations import EquationProblem
from designoptpy.point.methods.powell_hybrid import (
    PowellHybridIteration,
    PowellHybridOptions,
    powell_hybrid,
)


@pytest.mark.parametrize("number", [7, 13], ids=["helical-valley", "powell-singular"])
def test_reference_roots_with_numerical_jacobians(number: int) -> None:
    """A small model gradient near a singular root must not stop productive steps."""
    reference = more_garbow_hillstrom(number)
    model = reference.problem
    rows = 0

    def residual(points: FloatArray) -> FloatArray:
        nonlocal rows
        rows += len(points)
        return model.residual(points)

    result = powell_hybrid(EquationProblem(residual, model.initial_design))
    assert result.success and result.status is OptimizationStatus.CONVERGED
    assert result.residual_norm is not None and result.residual_norm <= 1e-8
    assert_allclose(result.point, reference.design, atol=1e-4)
    assert result.counts.objective == rows
    assert result.counts.gradient is not None and result.counts.gradient < result.n_iterations


def test_second_leg_meets_the_scaled_sphere() -> None:
    """The radius places the trial halfway from the Cauchy point to the Newton point."""
    matrix = np.array([[3.0, 4.0], [0.0, 3.0]])
    problem = EquationProblem(
        lambda points: points @ matrix.T + np.array([-1.0, 4.0 / 3.0]),
        np.zeros(2),
        jacobian=lambda point: matrix,
    )
    options = PowellHybridOptions(initial_radius=np.sqrt(389) / 9, max_iterations=1)
    result = powell_hybrid(problem, options=options)
    # In scaled coordinates the two endpoints are (1, 0) and (25/9, -20/9).
    assert_allclose(result.point * [3, 5], [17 / 9, -10 / 9])
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.counts.subproblems == 1


def test_rejections_supply_a_secant_then_force_a_restart() -> None:
    """Two rejected steps at x=1/4 replace a misleading secant with the true slope."""
    problem = EquationProblem(
        lambda points: 1.0 + points**2,
        np.array([0.25]),
        jacobian=lambda point: np.array([2 * point]),
    )
    result = powell_hybrid(problem, options=PowellHybridOptions(max_iterations=3))
    first, second, third = result.history
    assert isinstance(first, PowellHybridIteration)
    assert isinstance(second, PowellHybridIteration)
    assert isinstance(third, PowellHybridIteration)
    assert not first.step_accepted and not second.step_accepted
    assert second.jacobian is not None and not second.jacobian_refreshed
    assert_allclose(
        second.jacobian @ (first.trial_point - first.starting_point),
        first.trial_residuals - first.residuals,
    )
    assert third.jacobian_refreshed and result.counts.gradient == 2
    assert_array_equal(third.jacobian, [[0.5]])


@pytest.mark.parametrize("analytic", [True, False])
def test_stationary_nonroot_survives_roundoff_in_the_residual(analytic: bool) -> None:
    """Identical rounded residuals near zero can hide a decrease in 1 + x²."""
    checked: list[FloatArray] = []

    def jacobian(point: FloatArray) -> FloatArray:
        checked.append(point.copy())
        return np.array([2 * point])

    problem = EquationProblem(
        lambda points: 1.0 + points**2,
        np.array([0.1]),
        jacobian=jacobian if analytic else None,
    )
    result = powell_hybrid(problem)
    assert result.status is OptimizationStatus.RESIDUAL_STATIONARY and not result.success
    assert result.residual_norm == pytest.approx(1.0)
    assert result.gradient_norm is not None and result.gradient_norm <= 1e-8
    if analytic:
        assert_array_equal(checked[-1], result.point)
        assert result.counts.gradient == len(checked)
        assert result.gradient_norm == pytest.approx(abs(2 * result.point[0]))


@pytest.mark.parametrize("limit", [4, 6])
def test_projected_stationarity_needs_a_fresh_jacobian(limit: int) -> None:
    """The budget can deny a check at a bound that excludes the root."""
    bounds = Bounds(np.zeros(1), np.array([0.25]))

    def residual(points: FloatArray) -> FloatArray:
        assert np.all(bounds.contains(points))
        return points - 1.0

    problem = EquationProblem(residual, np.zeros(1), bounds=bounds)
    result = powell_hybrid(problem, options=PowellHybridOptions(max_evaluations=limit))
    assert not result.success and result.counts.objective == limit
    assert result.n_iterations == result.counts.subproblems == 1
    assert_array_equal(result.point, [0.25])
    if limit == 4:
        assert result.status is OptimizationStatus.MAX_EVALUATIONS
        assert result.gradient_norm is None
    else:
        assert result.status is OptimizationStatus.RESIDUAL_STATIONARY
        assert result.gradient_norm == 0.0


def test_callback_precedes_root_and_iteration_limit() -> None:
    """Stopping at an exact root keeps the observation and the callback status."""
    problem = EquationProblem(
        lambda points: points - 1.0, np.zeros(1), jacobian=lambda point: np.eye(1)
    )
    options = PowellHybridOptions(
        stop_callback=lambda record: True, max_iterations=1, retain_derivatives=False
    )
    result = powell_hybrid(problem, options=options)
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert result.residual_norm == 0.0
    trial = result.history[0]
    assert isinstance(trial, PowellHybridIteration) and trial.jacobian is None


def test_unrepresentable_gradient_is_unavailable() -> None:
    """Finite inputs can overflow the stationarity check before any trial."""
    problem = EquationProblem(
        lambda points: 2.0 + 1e308 * points, np.zeros(1), jacobian=lambda point: np.array([[1e308]])
    )
    result = powell_hybrid(problem)
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert not result.success and result.gradient_norm is None


def test_invalid_radius_and_restart_controls() -> None:
    """The initial scale and refresh interval must both permit a step."""
    with pytest.raises(ValueError, match="initial_radius"):
        PowellHybridOptions(initial_radius=np.inf)
    with pytest.raises(ValueError, match="restart_after"):
        PowellHybridOptions(restart_after=0)
