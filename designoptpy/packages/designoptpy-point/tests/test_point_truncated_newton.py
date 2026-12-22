# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Behavior of bounded line-search Newton steps from conjugate gradients."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    LeastSquaresProblem,
    OptimizationProblem,
    OptimizationStatus,
    strong_wolfe_search,
)
from designoptpy.point.benchmarks import more_garbow_hillstrom
from designoptpy.point.methods.truncated_newton import (
    TruncatedNewtonIteration,
    TruncatedNewtonOptions,
    truncated_newton,
)
from designoptpy.point.problem import PenalizedObjectiveValues


def test_extended_rosenbrock_twenty_variables() -> None:
    """Numerical derivatives reach the Moré-Garbow-Hillstrom problem 21 minimum."""
    # The published extension repeats problem 1 in independent variable pairs.
    pair = more_garbow_hillstrom(1)
    problem = LeastSquaresProblem(
        residual=lambda rows: pair.problem.residual(rows.reshape(-1, 2)).reshape(rows.shape),
        initial_design=np.tile(pair.problem.initial_design, 10),
    ).to_optimization_problem()
    result = truncated_newton(
        problem, options=TruncatedNewtonOptions(gradient_tolerance=1e-9, evaluation_batch_size=None)
    )
    assert result.success
    np.testing.assert_allclose(result.point, np.tile(pair.design, 10), atol=1e-6)
    assert result.objective_value == pytest.approx(10 * pair.value, abs=1e-12)


def _saddle(start: tuple[float, float]) -> OptimizationProblem:
    return OptimizationProblem.from_bounds(
        objective=lambda x: x[:, 0] ** 2 - x[:, 1] ** 2,
        initial_design=start,
        lower=[-100, -100],
        upper=[100, 100],
    )


def test_negative_curvature_at_first_pass_uses_projected_gradient() -> None:
    """A concave search ray needs the gradient fallback before any Newton step exists."""
    result = truncated_newton(
        _saddle((0, 1)),
        gradient_function=lambda f, x: x * [2, -2],
        options=TruncatedNewtonOptions(history_stride=3),
    )
    first = result.history[0]
    assert isinstance(first, TruncatedNewtonIteration)
    assert first.inner_exit == "negative_curvature" and first.inner_iterations == 1
    assert first.descent_fallback
    np.testing.assert_array_equal(first.search_direction, [0, 2])
    np.testing.assert_array_equal(result.point, [0, 100])
    assert result.success and result.projected_gradient_norm == 0
    assert result.counts.hessian_vector_products == result.n_iterations
    assert result.counts.gradient == 2 * result.n_iterations + 1


def test_later_negative_curvature_keeps_previous_iterate() -> None:
    """A nonpositive second curvature must preserve the first CG minimizer."""
    result = truncated_newton(
        _saddle((1, 0.5)),
        gradient_function=lambda f, x: x * [2, -2],
        hessian_vector_function=lambda x, v: v * [2, -2],
        options=TruncatedNewtonOptions(stop_callback=lambda record: True),
    )
    assert result.status is OptimizationStatus.STOPPED
    step = result.history[0]
    assert isinstance(step, TruncatedNewtonIteration)
    assert step.inner_exit == "negative_curvature" and step.inner_iterations == 2
    assert not step.descent_fallback
    np.testing.assert_allclose(step.search_direction, [-5 / 3, 5 / 6])


def test_stationary_saddle_skips_inner_solve() -> None:
    """The first-order test can pass at a saddle before testing curvature."""
    result = truncated_newton(_saddle((0, 0)))
    assert result.status is OptimizationStatus.CONVERGED
    assert result.projected_gradient_norm == 0
    assert (
        result.n_iterations
        == result.counts.subproblems
        == result.counts.hessian_vector_products
        == 0
    )


def test_free_diagonal_preconditioning_and_wolfe_gradient_reuse() -> None:
    """Coupling to held variables must not enter the free equations or diagonal probes."""
    matrix = np.array([[2.0, 0, 1, -1], [0, 1, 3, 1], [1, 3, 1, 0], [-1, 1, 0, 8]])
    linear = np.array([0.0, 1, -1, -1])
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: 0.5 * ((x @ matrix) * x).sum(axis=1) + x @ linear,
        initial_design=np.zeros(4),
        lower=[0, 0, -2, -2],
        upper=[0, 2, 2, 2],
    )
    products = 0

    def product(point: FloatArray, vector: FloatArray) -> FloatArray:
        nonlocal products
        products += 1
        np.testing.assert_array_equal(vector[:2], [0, 0])
        return matrix @ vector

    result = truncated_newton(
        problem,
        options=TruncatedNewtonOptions(preconditioner="diagonal", max_iterations=1),
        gradient_function=lambda f, x: matrix @ x + linear,
        hessian_vector_function=product,
        line_search=strong_wolfe_search,
    )
    assert result.success
    np.testing.assert_allclose(result.point, [0, 0, 1, 0.125])
    step = result.history[0]
    assert isinstance(step, TruncatedNewtonIteration)
    assert step.inner_iterations == 1 and step.inner_exit == "residual"
    assert step.line_search and step.line_search.acceptance_condition == "strong-wolfe"
    assert step.hessian_vector_products == products == result.counts.hessian_vector_products == 3
    assert result.counts.gradient == result.counts.objective == 2


@pytest.mark.parametrize(
    ("forcing", "a", "reason"),
    [
        ("superlinear", 0.12, "residual"),
        ("superlinear", 0.01, "limit"),
        ("quadratic", 0.12, "limit"),
        ("constant", 0.01, "residual"),
    ],
)
def test_forcing_target_uses_relative_residual(
    forcing: Literal["superlinear", "quadratic", "constant"],
    a: float,
    reason: str,
) -> None:
    """The first CG residual is one third of the original for this diagonal quadratic."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: x[:, 0] ** 2 / 2 + x[:, 1] ** 2,
        initial_design=[a, a / 2],
        lower=[-1, -1],
        upper=[1, 1],
    )
    result = truncated_newton(
        problem,
        options=TruncatedNewtonOptions(forcing=forcing, max_iterations=1, max_inner_iterations=1),
        gradient_function=lambda f, x: x * [1, 2],
        hessian_vector_function=lambda x, v: v * [1, 2],
    )
    step = result.history[0]
    assert isinstance(step, TruncatedNewtonIteration)
    assert step.inner_exit == reason
    assert result.status is OptimizationStatus.MAX_ITERATIONS


def test_budget_interruption_during_central_product() -> None:
    """A denied second probe counts gradient calls but leaves the product incomplete."""

    def gradient(scalar: Callable[[FloatArray], float], x: FloatArray) -> FloatArray:
        scalar(x)
        return x * [2, -2]

    problem = _saddle((0, 1))
    result = truncated_newton(
        problem,
        gradient_function=gradient,
        options=TruncatedNewtonOptions(max_evaluations=3, hessian_vector_difference="central"),
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.problem is problem
    assert result.counts.objective == result.counts.gradient == 3
    assert result.counts.subproblems == 1
    assert result.counts.hessian_vector_products == result.n_iterations == 0
    np.testing.assert_array_equal(result.point, [0, 1])


def test_invalid_inner_limit() -> None:
    """The inner iteration limit must permit at least one product."""
    with pytest.raises(ValueError, match="max_inner_iterations"):
        TruncatedNewtonOptions(max_inner_iterations=0)


def test_infinite_merit_cannot_certify_stationarity() -> None:
    """A rejected design cannot pass the stationarity test with a zero gradient."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda rows: PenalizedObjectiveValues(np.full(len(rows), np.inf)),
        initial_design=[0],
        lower=[-1],
        upper=[1],
    )
    result = truncated_newton(problem, gradient_function=lambda f, x: np.zeros_like(x))
    assert result.status is OptimizationStatus.NO_FINITE_CANDIDATE
    assert not result.success and result.projected_gradient_norm is None
