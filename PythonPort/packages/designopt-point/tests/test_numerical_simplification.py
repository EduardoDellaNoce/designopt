"""Check history retention, mapped scores, and finite-difference Hessians.

Literal checkpoint sequences test retention independently of optimization algorithms.
Formula-based quadratics provide diagonal and mixed second derivatives.
Bounded callbacks detect invalid probes. Large coordinates expose overflow and subnormal rounding.

Subnormal values are representable numbers smaller than the smallest normal positive magnitude.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.point.differentiation import finite_difference_hessian
from designopt.point.problem import Bounds
from designopt.point.results import IterationRecord, _retain_history
from designopt.point.workflow_mapping import _deficit_score


@pytest.mark.parametrize(
    ("count", "stride", "expected"),
    [(0, 3, []), (1, 3, [1]), (5, 3, [1, 3, 5]), (6, 3, [1, 3, 6]), (4, 9, [1, 4])],
)
def test_history_retains_first_checkpoints_and_last(
    count: int, stride: int, expected: list[int]
) -> None:
    """Retention keeps final iterations even between checkpoint boundaries."""
    history: list[IterationRecord] = []
    for iteration in range(1, count + 1):
        history.append(
            IterationRecord(iteration=iteration, point=np.array([0.0]), objective_value=0.0)
        )
        _retain_history(history, stride)
    assert [record.iteration for record in history] == expected


def test_default_mapped_score_preserves_weights_and_infinite_margins() -> None:
    """Mapped scoring accepts flattened weights and ignores satisfied infinite margins."""
    deficits = np.array([[3.0, 4.0], [-4.0, -9.0], [-np.inf, -9.0]])
    scores = _deficit_score(deficits, np.ones((1, 1, 2)))
    np.testing.assert_allclose(scores, [5.0, -6.0, -9.0], atol=1e-12)
    weighted_deficits = np.array([[3.0, 8.0], [-1.0, -8.0], [-np.inf, -9.0]])
    weighted_scores = _deficit_score(weighted_deficits, np.array([[[2.0, 1.0]]]))
    np.testing.assert_allclose(weighted_scores, [10.0, -2.0, -9.0], atol=1e-12)


def test_default_mapped_score_keeps_empty_requirement_rejection() -> None:
    """The mapped workflow retains its existing rejection of absent performance columns."""
    with pytest.raises(ValueError):
        _deficit_score(np.empty((1, 0)), 1.0)


@pytest.mark.parametrize("bounds", [None, Bounds([-2.0, -2.0], [2.0, 2.0])])
def test_hessian_recovers_cross_derivative_with_or_without_bounds(bounds: Bounds | None) -> None:
    """Both domain routes recover a formula-based quadratic Hessian."""

    def objective(point: np.ndarray) -> float:
        """Return a quadratic whose mixed derivative is three."""
        return float(2.0 * point[0] ** 2 + 3.0 * point[0] * point[1] + 4.0 * point[1] ** 2)

    actual = finite_difference_hessian(objective, [0.25, -0.5], relative_step=1e-3, bounds=bounds)
    np.testing.assert_allclose(actual, [[4.0, 3.0], [3.0, 8.0]], atol=1e-8)


@pytest.mark.parametrize("point", [[0.0, 0.0], [1.0, 1.0]])
def test_hessian_one_sided_stencils_respect_domain(point: list[float]) -> None:
    """Lower and upper endpoints never evaluate outside the callback domain."""

    def objective(value: np.ndarray) -> float:
        """Reject out-of-domain probes and return a formula-based quadratic."""
        assert np.all(value >= 0.0) and np.all(value <= 1.0)
        return float(value[0] ** 2 + 2.0 * value[0] * value[1] + 3.0 * value[1] ** 2)

    actual = finite_difference_hessian(
        objective, point, relative_step=1e-3, bounds=Bounds([0.0, 0.0], [1.0, 1.0])
    )
    np.testing.assert_allclose(actual, [[2.0, 2.0], [2.0, 6.0]], atol=1e-8)


@pytest.mark.parametrize("bounds", [None, Bounds([0.0, 0.0], [2e160, 2e160])])
def test_hessian_large_coordinates_avoid_squared_step_overflow(bounds: Bounds | None) -> None:
    """A large finite coordinate preserves its representable subnormal curvature.

    Rescaling separates representable curvature from products that would overflow the step
    denominator. Subnormal values are representable numbers smaller than the smallest normal
    positive magnitude.
    """
    scale = 1e160

    def objective(point: np.ndarray) -> float:
        """Return a quadratic with nonzero diagonal and mixed scaled curvature."""
        x, y = point / scale
        return float(x**2 + 3.0 * x * y + 2.0 * y**2)

    actual = finite_difference_hessian(
        objective,
        [scale, scale],
        relative_step=1e-3,
        bounds=bounds,
    )
    assert np.all(np.isfinite(actual))
    # This subnormal derivative has spacing of roughly 5e-324.
    # Rescaling changes the spacing to 5e-4. The absolute tolerance allows these discrete rounding
    # intervals.
    np.testing.assert_allclose(actual * scale * scale, [[2.0, 3.0], [3.0, 4.0]], atol=2e-3)
