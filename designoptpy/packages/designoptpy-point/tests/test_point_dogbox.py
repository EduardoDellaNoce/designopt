# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check rectangular dogleg geometry, stationarity and residual accounting."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point import Bounds, EvaluationBudget, LeastSquaresProblem, OptimizationStatus
from designoptpy.point.benchmarks import more_garbow_hillstrom
from designoptpy.point.methods.dogbox import DogboxIteration, DogboxOptions, dogbox


def test_second_leg_can_leave_the_first_face_of_the_trust_box() -> None:
    """The clipped Cauchy point (1, 5/6) permits a turn toward (0.9, 3)."""
    matrix = np.diag([2.0, 1.0])
    problem = LeastSquaresProblem(
        lambda points: points @ matrix - np.array([1.8, 3.0]),
        np.zeros(2),
        jacobian=lambda point: matrix,
    )
    result = dogbox(problem, options=DogboxOptions(stop_callback=lambda record: True))
    assert result.status is OptimizationStatus.STOPPED
    assert result.gradient_norm is None
    trial = result.history[0]
    assert isinstance(trial, DogboxIteration)
    # The second leg reaches y = 1 after 1/13 of the remaining displacement.
    assert_allclose(result.point, [129 / 130, 1.0])
    assert trial.agreement_ratio == pytest.approx(1.0)
    assert trial.next_trust_radius == 2.0


def test_blocked_coordinate_can_leave_a_bound_after_the_gradient_changes_sign() -> None:
    """The first step frees x, the second blocks y, and the fixed variable never moves."""
    matrix = np.array([[1.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    problem = LeastSquaresProblem(
        lambda points: points @ matrix.T + np.array([0.5, -0.75, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        jacobian=lambda point: matrix,
        bounds=Bounds(np.array([0.0, -np.inf, 1.0]), np.array([np.inf, 0.7, 1.0])),
    )
    result = dogbox(problem)
    assert result.success
    first = result.history[0]
    assert isinstance(first, DogboxIteration)
    assert_array_equal(first.free_variables, [False, True, False])
    assert_allclose(first.point, [0.0, 0.625, 1.0])
    assert_allclose(result.point, [0.2, 0.7, 1.0])
    assert result.gradient_norm == pytest.approx(0.0, abs=1e-14)
    assert result.objective_value == pytest.approx((1.0 + 0.05**2) / 2)


def test_bounded_rosenbrock_reuses_the_model_after_rejection() -> None:
    """Rosenbrock reaches its published minimum with one Jacobian per accepted design."""
    case = more_garbow_hillstrom(1)
    bounds = Bounds(np.full(2, -2.0), np.full(2, 2.0))
    rows = 0

    def residual(points: FloatArray) -> FloatArray:
        nonlocal rows
        assert np.all(bounds.contains(points))
        rows += len(points)
        return case.problem.residual(points)

    result = dogbox(
        replace(case.problem, residual=residual, bounds=bounds),
        options=DogboxOptions(retain_derivative_records=True, evaluation_batch_size=None),
    )
    assert result.success
    assert_allclose(result.point, case.design, atol=1e-7)
    assert result.objective_value == pytest.approx(case.value, abs=1e-14)
    assert result.counts.objective == rows
    assert result.counts.subproblems == result.n_iterations
    fresh = True
    evaluations = 1  # Final stationarity check.
    for trial in result.history:
        assert isinstance(trial, DogboxIteration)
        assert (trial.jacobian_record is not None) == fresh
        evaluations += int(fresh)
        fresh = trial.step_accepted
    assert result.counts.gradient == evaluations


def test_denied_stationarity_check_after_small_step_cannot_claim_success() -> None:
    """The last permitted trial exhausts the row budget before the new Jacobian."""
    problem = LeastSquaresProblem(
        lambda points: points - 0.25,
        np.zeros(1),
        evaluation_budget=EvaluationBudget(total=4),
    )
    result = dogbox(problem, options=DogboxOptions(max_iterations=1, step_tolerance=1.0))
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success and result.gradient_norm is None
    assert_allclose(result.point, [0.25])
    assert result.counts.objective == 4


def test_nonfinite_cost_gradient_cannot_establish_stationarity() -> None:
    """A finite residual and Jacobian can have an overflowing product."""
    problem = LeastSquaresProblem(
        lambda points: 2.0 + 1e308 * points, np.zeros(1), jacobian=lambda point: np.array([[1e308]])
    )
    result = dogbox(problem)
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert not result.success and result.gradient_norm is None


def test_dogbox_rejects_an_invalid_trust_box() -> None:
    """Radius and acceptance controls must permit a smaller box after rejection."""
    with pytest.raises(ValueError, match="initial_radius"):
        DogboxOptions(initial_radius=0.0)
    with pytest.raises(ValueError, match="maximum_radius"):
        DogboxOptions(maximum_radius=0.5)
    with pytest.raises(ValueError, match="acceptance_threshold"):
        DogboxOptions(acceptance_threshold=0.25)
