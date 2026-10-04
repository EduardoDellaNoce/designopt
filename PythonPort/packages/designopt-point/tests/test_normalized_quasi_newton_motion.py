"""Check objective scaling, representable movement, and bounded quasi-Newton stopping.

Analytic gradients isolate direction normalization from derivative sampling.
Controlled line searches select manually calculated endpoints without asserting internal calls.
Extreme finite scales expose norm overflow and underflow in the previous normalization order.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import numpy as np
import pytest

from designopt.point.methods._gradient import _is_descent_direction, _normalize_if_requested
from designopt.point.methods.quasi_newton import quasi_newton
from designopt.point.options import LocalOptions
from designopt.point.problem import OptimizationProblem
from designopt.point.results import LineSearchResult, OptimizationStatus


@pytest.mark.parametrize("scale", [1.0, 1e-16, 1e-200, 1e150])
def test_positive_objective_scale_preserves_normalized_motion(scale: float) -> None:
    """Multiplying x squared by a positive constant preserves the normalized half-unit move."""
    problem = OptimizationProblem.from_bounds(
        lambda points: scale * points[:, 0] ** 2, [1.0], [-2.0], [2.0]
    )
    result = quasi_newton(
        problem,
        options=LocalOptions(max_iterations=1, normalize_direction=True),
        gradient_function=lambda objective, point, step: 2.0 * scale * point,
        line_search=lambda objective, point, direction, maximum: LineSearchResult(
            step_size=0.5, iterations=(), converged=True
        ),
    )
    np.testing.assert_allclose(result.point, [0.5], atol=1e-12)
    assert result.objective_value / scale == pytest.approx(0.25, abs=1e-12)


@pytest.mark.parametrize("scale", [1e-300, 1.0, 1e300])
def test_normalizer_preserves_finite_nonzero_direction_at_extreme_scales(scale: float) -> None:
    """A scaled three-four-five direction retains its analytic unit components."""
    direction = scale * np.array([-3.0, -4.0])
    np.testing.assert_allclose(_normalize_if_requested(direction, True), [-0.6, -0.8], atol=1e-12)
    assert _is_descent_direction(direction, -direction)
    assert not _is_descent_direction(direction, direction)


def test_accepted_unrepresentable_step_does_not_certify_convergence() -> None:
    """A positive accepted multiplier that cannot change x=1 reports stalled coordinate progress."""
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [1.0], [-2.0], [2.0]
    )
    result = quasi_newton(
        problem,
        options=LocalOptions(normalize_direction=True),
        gradient_function=lambda objective, point, step: 2.0 * point,
        line_search=lambda objective, point, direction, maximum: LineSearchResult(
            step_size=1e-30, iterations=(), converged=True
        ),
    )
    np.testing.assert_allclose(result.point, [1.0], atol=1e-12)
    assert result.objective_value == pytest.approx(1.0, abs=1e-12)
    assert result.status is OptimizationStatus.NO_REPRESENTABLE_PROGRESS
    assert not result.success
    assert not result.converged
    assert not result.budget_exhausted


def test_rejected_small_scale_step_does_not_certify_convergence() -> None:
    """An unchanged tiny objective cannot turn a rejected line search into successful stopping."""
    problem = OptimizationProblem.from_bounds(
        lambda points: 1e-200 * points[:, 0] ** 2, [1.0], [-2.0], [2.0]
    )
    result = quasi_newton(
        problem,
        options=LocalOptions(normalize_direction=True),
        gradient_function=lambda objective, point, step: 2e-200 * point,
        line_search=lambda objective, point, direction, maximum: LineSearchResult(
            step_size=0.0, iterations=(), converged=False
        ),
    )
    assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
    assert not result.success


@pytest.mark.parametrize("stationary", [True, False])
def test_stationary_and_bound_minima_stop_without_search(stationary: bool) -> None:
    """Exact stationarity and an outward gradient at the constrained minimum retain x=0."""
    shift = 0.0 if stationary else 1.0
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] + shift) ** 2, [0.0], [0.0], [2.0]
    )

    def unexpected_search(*args: object) -> LineSearchResult:
        """Reject a line search when no projected descent direction exists."""
        raise AssertionError("A stationary bound-feasible design needs no line search.")

    result = quasi_newton(
        problem,
        options=LocalOptions(normalize_direction=True),
        line_search=unexpected_search,
        gradient_function=lambda objective, point, step: 2.0 * (point + shift),
    )
    np.testing.assert_allclose(result.point, [0.0], atol=1e-12)
    assert result.success
    assert result.feasible is True
