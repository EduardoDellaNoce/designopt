# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check symmetric rank-one (SR1) and Broyden-Fletcher-Goldfarb-Shanno (BFGS) models."""

from collections.abc import Callable
from typing import Literal

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    EvaluationBudget,
    OptimizationProblem,
    OptimizationStatus,
    TrustRegionIteration,
    TrustRegionOptions,
    trust_region,
)


def test_sr1_recovers_quadratic_after_two_independent_steps() -> None:
    """The second update must preserve the secant equation of the first step."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2 + 2 * x[:, 1] ** 2, [1, 1], [-5, -5], [5, 5]
    )
    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: x * [2, 4],
        options=TrustRegionOptions(hessian="sr1", initial_radius=0.25, cg_tolerance=1e-8),
    )
    first, second, third = result.history
    assert isinstance(third, TrustRegionIteration)
    assert np.linalg.matrix_rank([first.search_direction, second.search_direction]) == 2
    assert_allclose(third.hessian, np.diag([2, 4]), atol=1e-12)
    assert result.success
    assert_allclose(result.point, [0, 0], atol=1e-12)


def test_rejected_step_updates_only_the_model() -> None:
    """A rejected step must change the SR1 model while preserving the base gradient."""
    problem = OptimizationProblem.from_bounds(lambda x: 5 * x[:, 0] ** 2, [1], [-5], [5])
    probes: list[FloatArray] = []
    buffer = np.empty(1)

    def gradient(scalar: Callable[[FloatArray], float], x: FloatArray) -> FloatArray:
        probes.append(x)
        buffer[:] = 10 * x
        return buffer

    result = trust_region(
        problem,
        gradient_function=gradient,
        options=TrustRegionOptions(hessian="sr1", initial_radius=3),
    )
    first, second = result.history[:2]
    assert isinstance(first, TrustRegionIteration) and isinstance(second, TrustRegionIteration)
    assert not first.step_accepted and first.hessian_update_skipped is False
    assert_array_equal(second.starting_point, [1])
    assert_array_equal(second.gradient, [10])
    assert_array_equal(second.hessian, [[10]])
    assert second.hessian_update_skipped is True  # The residual is exactly zero.
    assert result.counts.gradient == len(probes) == result.counts.objective
    assert result.counts.hessian == 0 and result.success


@pytest.mark.parametrize("delta", [0.0, 1e-10])
def test_sr1_skips_nearly_orthogonal_residual(delta: float) -> None:
    """A step (1, 0) and residual (delta, 1) must leave the identity unchanged."""
    problem = OptimizationProblem.from_bounds(
        lambda x: (1 + delta) * x[:, 0] ** 2 / 2 + x[:, 0] * (x[:, 1] - 1),
        [0, 0],
        [-2, -2],
        [2, 2],
    )
    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: np.array([(1 + delta) * x[0] + x[1] - 1, x[0]]),
        options=TrustRegionOptions(hessian="sr1", stop_callback=lambda trial: True),
    )
    assert result.status is OptimizationStatus.STOPPED
    trial = result.history[0]
    assert isinstance(trial, TrustRegionIteration)
    assert trial.hessian_update_skipped is True
    assert result.projected_gradient_norm == 1


@pytest.mark.parametrize(("method", "curvature"), [("sr1", -1.0), ("bfgs", 0.2)])
def test_negative_curvature_model(method: Literal["sr1", "bfgs"], curvature: float) -> None:
    """SR1 follows negative curvature while Powell damping keeps BFGS positive definite."""
    problem = OptimizationProblem.from_bounds(lambda x: -(x[:, 0] ** 2) / 2, [1], [-5], [5])
    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: -x,
        options=TrustRegionOptions(hessian=method),
    )
    trial = result.history[1]
    assert isinstance(trial, TrustRegionIteration)
    assert_allclose(trial.hessian, [[curvature]])
    assert trial.hessian_inertia == ((0, 1, 0) if method == "sr1" else (1, 0, 0))
    assert result.success
    assert_array_equal(result.point, [5])


def test_denied_gradient_keeps_accepted_trial_without_stationarity() -> None:
    """The last objective row can pay for a trial but leave no row for its gradient."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2, [1], [-2], [2], evaluation_budget=EvaluationBudget(total=4)
    )
    result = trust_region(
        problem,
        options=TrustRegionOptions(
            hessian="sr1",
            retain_derivatives=False,
            stop_callback=lambda trial: pytest.fail("The budget interrupted the gradient update."),
        ),
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == 4 and result.counts.gradient == 1
    assert_array_equal(result.point, [0])
    assert result.projected_gradient_norm is None
    trial = result.history[0]
    assert isinstance(trial, TrustRegionIteration)
    assert trial.hessian_update_skipped is True and trial.hessian_inertia is None


def test_quasi_newton_models_exclude_hessian_sources() -> None:
    """Conflicting model choices must fail before the first objective evaluation."""
    with pytest.raises(ValueError, match="hessian_vector_difference"):
        TrustRegionOptions(hessian="sr1", hessian_vector_difference="central")
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0] ** 2, [1], [-2], [2])
    with pytest.raises(ValueError, match="hessian_vector_function"):
        trust_region(
            problem,
            options=TrustRegionOptions(hessian="bfgs"),
            hessian_vector_function=lambda x, v: 2 * v,
        )
