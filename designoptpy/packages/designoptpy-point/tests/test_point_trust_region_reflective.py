# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check reflective steps, strict bounds and scaled stationarity of nonlinear fits."""

from dataclasses import replace
from typing import Literal

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import more_garbow_hillstrom
from designoptpy.point.least_squares import LeastSquaresProblem
from designoptpy.point.methods.trust_region_reflective import (
    TrustRegionReflectiveIteration,
    TrustRegionReflectiveOptions,
    trust_region_reflective,
)
from designoptpy.point.problem import Bounds, EvaluationBudget
from designoptpy.point.results import OptimizationStatus


@pytest.mark.parametrize("number", [21, 5])
@pytest.mark.parametrize("subproblem", ["exact", "two-dimensional"])
def test_reference_fit_stays_inside_box(
    number: int, subproblem: Literal["exact", "two-dimensional"]
) -> None:
    """Recover the extended Rosenbrock and Beale minima without evaluating on a free bound."""
    case = more_garbow_hillstrom(number)
    box = Bounds(np.full(len(case.design), -1.2), np.full(len(case.design), 4.0))
    rows = 0

    def residual(points: FloatArray) -> FloatArray:
        nonlocal rows
        rows += len(points)
        assert np.all(points > box.lower) and np.all(points < box.upper)
        return case.problem.evaluate_residuals(points)

    fit = trust_region_reflective(
        replace(case.problem, residual=residual, bounds=box),
        options=TrustRegionReflectiveOptions(subproblem=subproblem, evaluation_batch_size=None),
    )
    assert fit.status == OptimizationStatus.CONVERGED
    assert_allclose(fit.point, case.design, atol=1e-5)
    assert_allclose(fit.objective_value, case.value, atol=1e-10)
    assert fit.counts.objective == rows
    assert fit.counts.subproblems == fit.n_iterations


@pytest.mark.parametrize("target", [1.0, 2.0])
def test_small_singular_direction_can_supply_all_descent(target: float) -> None:
    """A large unrelated singular value must not suppress the only useful step."""
    matrix = np.diag([1e16, 1.0])
    problem = LeastSquaresProblem(
        lambda x: x @ matrix - np.array([0.0, target]),
        np.zeros(2),
        jacobian=lambda x: matrix,
    )
    fit = trust_region_reflective(problem)
    assert fit.success
    assert_allclose(fit.point, [0.0, target])


@pytest.mark.parametrize("target", [0.5, 1.0])
def test_radius_limits_an_unrepresentable_unshifted_step(target: float) -> None:
    """An overflowing free step must not prevent progress in the well-scaled direction."""
    matrix = np.diag([1.0, 1e-309])
    problem = LeastSquaresProblem(
        lambda x: x @ matrix - np.array([target, 1.0]),
        np.zeros(2),
        jacobian=lambda x: matrix,
    )
    fit = trust_region_reflective(problem)
    assert fit.success
    assert_allclose(fit.point, [target, np.sqrt(1 - target**2)], atol=1e-12)
    assert fit.objective_value == pytest.approx(0.5)


def test_exact_step_on_the_trust_sphere() -> None:
    """A unit shift of the diagonal normal matrix puts the step on the sphere."""
    matrix = np.diag([1.0, 2.0, 3.0])
    problem = LeastSquaresProblem(
        lambda x: x @ matrix - np.array([2.0, 2.5, 10.0 / 3.0]),
        np.zeros(3),
        jacobian=lambda x: matrix,
    )
    fit = trust_region_reflective(
        problem, options=TrustRegionReflectiveOptions(initial_radius=np.sqrt(3), max_iterations=1)
    )
    assert_allclose(fit.point, np.ones(3))
    assert fit.status == OptimizationStatus.MAX_ITERATIONS
    assert fit.gradient_norm is None


def test_reflection_beats_stopping_at_the_face() -> None:
    """Reverse only the blocked component when the coupled step hits the lower bound."""
    matrix = np.array([[1.0, 1.0], [0.0, 1.0]])
    problem = LeastSquaresProblem(
        lambda x: x @ matrix.T - np.array([1.0, 2.0]),
        np.zeros(2),
        jacobian=lambda x: matrix,
        bounds=Bounds(np.array([-0.1, -np.inf]), np.full(2, np.inf)),
    )
    fit = trust_region_reflective(
        problem,
        options=TrustRegionReflectiveOptions(initial_radius=3.0, stop_callback=lambda _: True),
    )
    first = fit.history[0]
    assert isinstance(first, TrustRegionReflectiveIteration)
    assert first.step_kind == "reflected"
    # The free step (-1, 2) hits (-0.1, 0.2). The ray (1, 2) has slope -6.3 and curvature 13.
    assert_allclose(fit.point, np.array([-0.1, 0.2]) + (6.3 / 13.0) * np.array([1.0, 2.0]))
    assert fit.status == OptimizationStatus.STOPPED
    assert fit.gradient_norm is None


def test_fixed_variables_do_not_enter_the_scaled_gradient() -> None:
    """A fixed variable has no stationarity condition, even with a large residual."""
    box = Bounds(np.array([2.0, 0.0]), np.array([2.0, 1.0]))
    problem = LeastSquaresProblem(
        lambda x: x - np.array([12.0, 3.0]),
        np.array([2.0, 0.0]),
        bounds=box,
        jacobian=lambda x: np.eye(2),
    )
    fit = trust_region_reflective(problem, options=TrustRegionReflectiveOptions(loss="huber"))
    assert fit.success
    assert np.all(fit.point_history[:, 0] == 2.0)
    assert 0.0 < fit.initial_point[1] < fit.point[1] < 1.0
    assert fit.gradient_norm == pytest.approx(1.0 - fit.point[1])
    assert fit.objective_value == pytest.approx(11.0)
    assert fit.outlier_count == 2


def test_adjacent_bounds_are_not_a_fixed_variable() -> None:
    """An empty open interval in floating point cannot certify stationarity."""
    problem = LeastSquaresProblem(
        lambda x: x,
        np.ones(1),
        bounds=Bounds(np.ones(1), np.array([np.nextafter(1.0, 2.0)])),
    )
    fit = trust_region_reflective(problem)
    assert fit.status == OptimizationStatus.NUMERICAL_ERROR
    assert not fit.success and fit.gradient_norm is None
    assert fit.counts.objective == 0


def test_single_interior_float_requires_derivative_evidence() -> None:
    """A missing probe cannot silently zero a free derivative."""
    box = Bounds(np.array([np.nextafter(1.0, 0.0)]), np.array([np.nextafter(1.0, 2.0)]))
    problem = LeastSquaresProblem(lambda x: x - 1.0, box.lower, bounds=box)
    fit = trust_region_reflective(problem)
    assert fit.status == OptimizationStatus.NUMERICAL_ERROR
    analytic = trust_region_reflective(replace(problem, jacobian=lambda x: np.eye(1)))
    assert analytic.success and analytic.point[0] == 1.0


def test_denied_stationarity_pass_clears_previous_evidence() -> None:
    """A final accepted step cannot reuse the previous scaled gradient after budget denial."""
    problem = LeastSquaresProblem(
        lambda x: x - 1.0, np.zeros(1), evaluation_budget=EvaluationBudget(total=4)
    )
    fit = trust_region_reflective(
        problem, options=TrustRegionReflectiveOptions(max_iterations=1, step_tolerance=2.0)
    )
    assert fit.status == OptimizationStatus.MAX_EVALUATIONS
    assert fit.gradient_norm is None and not fit.success
    assert fit.counts.objective == 4 and fit.counts.subproblems == 1


def test_overflowed_distance_is_unavailable() -> None:
    """An unrepresentable finite-bound distance gives no convergence evidence."""
    problem = LeastSquaresProblem(
        lambda x: -np.ones_like(x),
        np.array([-1e308]),
        jacobian=lambda x: np.eye(1),
        bounds=Bounds(np.array([-np.inf]), np.array([1e308])),
    )
    fit = trust_region_reflective(problem)
    assert fit.status == OptimizationStatus.NUMERICAL_ERROR
    assert fit.gradient_norm is None and not fit.success
