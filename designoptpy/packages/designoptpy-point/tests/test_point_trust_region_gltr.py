# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check generalized Lanczos trust-region (GLTR) steps and their evidence."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point import EvaluationBudget, OptimizationProblem, OptimizationStatus
from designoptpy.point.benchmarks import more_garbow_hillstrom
from designoptpy.point.methods.trust_region import (
    TrustRegionIteration,
    TrustRegionOptions,
    trust_region,
)


def test_rosenbrock_minimum() -> None:
    """Dense Lanczos solves reach the Moré-Garbow-Hillstrom Rosenbrock minimum."""
    case = more_garbow_hillstrom(1)
    result = trust_region(
        case.problem.to_optimization_problem(),
        options=TrustRegionOptions(
            subproblem="gltr", gradient_tolerance=1e-9, evaluation_batch_size=None
        ),
    )
    assert result.success
    assert_allclose(result.point, case.design, atol=1e-6)
    assert result.objective_value == pytest.approx(case.value, abs=1e-12)


def test_improvement_after_negative_curvature() -> None:
    """Lanczos must continue past the first boundary hit without a dense Hessian."""
    # The shifted Hessian with λ = 3 is positive definite on the free face.
    # Its solution (0.8, -0.6) has unit length.
    diagonal = np.array([1.0, -2.0, 0.0])
    linear = np.array([1.0, -0.8, 1.8])
    problem = OptimizationProblem.from_bounds(
        lambda x: x @ linear + (x**2 @ diagonal) / 2, [0, 0, 0], [0, -2, -2], [2, 2, 2]
    )
    directions: list[FloatArray] = []

    def product(x: FloatArray, v: FloatArray) -> FloatArray:
        directions.append(v)
        return diagonal * v

    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: linear + diagonal * x,
        hessian_vector_function=product,
        options=TrustRegionOptions(subproblem="gltr", stop_callback=lambda trial: True),
    )
    trial = result.history[0]
    assert isinstance(trial, TrustRegionIteration)
    assert_allclose(trial.trial_point, [0, 0.8, -0.6], atol=1e-14)
    assert trial.predicted_reduction == pytest.approx(2.36)
    assert trial.subspace_converged and trial.ball_optimal is None
    assert trial.gltr_stop_reason == "dimension_limit" and trial.cg_iterations == 0
    assert result.counts.hessian_vector_products == len(directions) == trial.gltr_iterations == 2
    assert all(v[0] == 0 for v in directions)
    assert result.counts.hessian == 0 and result.counts.subproblems == 1
    assert result.status is OptimizationStatus.STOPPED and result.counts.gradient == 1


def test_invariant_subspace_misses_negative_curvature() -> None:
    """Breakdown at a stationary step cannot certify the full ball solution."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] + x[:, 0] ** 2 / 2 - x[:, 1] ** 2, [0, 0], [-2, -2], [2, 2]
    )
    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: np.array([1 + x[0], -2 * x[1]]),
        options=TrustRegionOptions(subproblem="gltr", hessian_vector_difference="central"),
    )
    trial = result.history[0]
    assert isinstance(trial, TrustRegionIteration)
    assert_allclose(trial.trial_point, [-1, 0])
    assert trial.gltr_stop_reason == "breakdown" and trial.subspace_converged
    assert trial.ball_optimal is None and trial.lambda_ is None
    assert result.counts.hessian_vector_products == trial.gltr_iterations == 1
    assert result.success and result.counts.gradient == 4


def test_residual_stop_before_box_truncation() -> None:
    """The residual describes the subspace solution even if the box shortens the step."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] + x[:, 0] * x[:, 1] / 8, [0, 0], [-0.5, -2], [2, 2]
    )
    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: np.array([1 + x[1] / 8, x[0] / 8]),
        hessian_vector_function=lambda x, v: v[::-1] / 8,
        options=TrustRegionOptions(subproblem="gltr", max_iterations=1, gltr_tolerance=0.2),
    )
    trial = result.history[0]
    assert isinstance(trial, TrustRegionIteration)
    assert_allclose(trial.trial_point, [-0.5, 0])
    assert trial.gltr_stop_reason == "residual_tolerance" and trial.subspace_converged
    assert trial.ball_optimal is None and not result.success
    assert result.counts.hessian_vector_products == 1
    with pytest.raises(ValueError, match="gltr_tolerance"):
        TrustRegionOptions(subproblem="gltr", gltr_tolerance=np.nan)


def test_trial_budget_after_lanczos() -> None:
    """A denied trial keeps the product count without claiming outer convergence."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2, [1], [-2], [2], evaluation_budget=EvaluationBudget(total=1)
    )
    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: 2 * x,
        hessian_vector_function=lambda x, v: 2 * v,
        options=TrustRegionOptions(subproblem="gltr"),
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.subproblems == result.counts.hessian_vector_products == 1
    assert not result.history


def test_tiny_gradient_preserves_the_radius() -> None:
    """Rounding a subnormal gradient norm must not enlarge the trust ball."""
    tiny = np.nextafter(0.0, 1.0)
    problem = OptimizationProblem.from_bounds(
        lambda x: tiny * x.sum(axis=1), [0, 0], [-2, -2], [2, 2]
    )
    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: np.full(2, tiny),
        hessian_vector_function=lambda x, v: np.zeros(2),
        options=TrustRegionOptions(subproblem="gltr", max_iterations=1, gradient_tolerance=0),
    )
    trial = result.history[0]
    assert isinstance(trial, TrustRegionIteration)
    assert_allclose(trial.trial_point, np.full(2, -1 / np.sqrt(2)))
