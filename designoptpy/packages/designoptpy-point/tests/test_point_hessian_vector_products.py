# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check directional Hessian products and their use in trust-region trials."""

from collections.abc import Callable
from typing import Literal

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    Bounds,
    EvaluationBudget,
    OptimizationProblem,
    OptimizationStatus,
    TrustRegionIteration,
    TrustRegionOptions,
    hessian_vector_product,
    trust_region,
)


def test_zero_direction_needs_no_callback() -> None:
    """A zero direction must not divide by zero or evaluate a gradient or product."""

    def unexpected(*args: FloatArray) -> FloatArray:
        raise AssertionError("A zero direction requires no callback.")

    assert_array_equal(hessian_vector_product([1], [0], gradient=unexpected), [0])
    assert_array_equal(hessian_vector_product([1], [0], hessian_vector_function=unexpected), [0])


def test_one_sided_product_preserves_direction_and_bounds() -> None:
    """A central stencil at an upper bound must reverse without clipping the direction."""
    matrix = np.array([[2.0, 3.0], [3.0, 5.0]])
    point = np.array([1.0, 0.5])
    direction = np.array([3.0, -2.0])
    probes: list[FloatArray] = []

    def gradient(x: FloatArray) -> FloatArray:
        probes.append(x)
        return matrix @ x

    product = hessian_vector_product(
        point,
        direction,
        gradient=gradient,
        gradient_at_point=matrix @ point,
        bounds=Bounds(np.zeros(2), np.ones(2)),
        difference="central",
    )
    assert len(probes) == 1
    assert 0 < probes[0][0] < 1 and 0.5 < probes[0][1] < 1
    assert_allclose(product, matrix @ direction, atol=1e-7)


def test_shorter_reverse_probe_preserves_the_requested_direction() -> None:
    """A forward probe can lose a component to rounding while a reverse probe still fits."""
    delta = np.spacing(1.0)
    bounds = Bounds([1 - delta, 0], [1 + 3 * delta, 2])
    product = hessian_vector_product([1, 1], [1, 0.5], gradient=lambda x: x, bounds=bounds)
    assert_array_equal(product, [1, 0.5])


def test_large_point_allows_a_finite_probe() -> None:
    """An overflowing point norm must not hide a representable scaled step."""
    product = hessian_vector_product([1.3e308, 1.3e308], [1, 1], gradient=lambda x: x)
    assert_allclose(product, [1, 1])


def test_blocked_direction_needs_an_analytic_product() -> None:
    """Neither sign enters the box at this corner. A clipped probe gives a wrong product."""
    box = Bounds(np.zeros(2), np.ones(2))
    with pytest.raises(ValueError, match="hessian_vector_function"):
        hessian_vector_product([0, 0], [1, -1], gradient=lambda x: x, bounds=box)
    product = hessian_vector_product(
        [0, 0], [1, -1], hessian_vector_function=lambda x, v: v, bounds=box
    )
    assert_array_equal(product, [1, -1])


@pytest.mark.parametrize("difference", [None, "one-sided", "central"])
def test_matrix_free_trial_counts_only_actual_calls(
    difference: Literal["one-sided", "central"] | None,
) -> None:
    """A quadratic on a face needs no dense Hessian or probes through the face."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: x[:, 0] + x[:, 1] ** 2 / 2 + 2 * x[:, 2] ** 2,
        initial_design=[0.0, 2.0, 1.0],
        lower=[0.0, -5.0, -5.0],
        upper=[5.0, 5.0, 5.0],
    )
    gradients: list[FloatArray] = []
    products: list[FloatArray] = []
    buffer = np.empty(3)

    def gradient(scalar: Callable[[FloatArray], float], x: FloatArray) -> FloatArray:
        gradients.append(x)
        buffer[:] = [1.0, x[1], 4 * x[2]]
        return buffer

    def product(x: FloatArray, v: FloatArray) -> FloatArray:
        products.append(v)
        return v * [0.0, 1.0, 4.0]

    result = trust_region(
        problem,
        options=TrustRegionOptions(
            initial_radius=5,
            max_iterations=1,
            cg_tolerance=1e-8,
            hessian_vector_difference=difference,
        ),
        gradient_function=gradient,
        hessian_vector_function=product if difference is None else None,
    )
    assert result.status is OptimizationStatus.CONVERGED
    assert_allclose(result.point, [0, 0, 0], atol=1e-6)
    trial = result.history[0]
    assert isinstance(trial, TrustRegionIteration)
    assert trial.predicted_reduction == pytest.approx(4.0)
    assert trial.hessian.shape == (0, 0)
    assert result.counts.objective == 2 and result.counts.hessian == 0
    count = result.counts.hessian_vector_products
    assert count >= trial.cg_iterations
    assert len(products) == (count if difference is None else 0)
    probes = {None: 0, "one-sided": 1, "central": 2}
    assert result.counts.gradient == len(gradients) == 2 + count * probes[difference]
    assert all(v[0] == 0 for v in products + gradients)


def test_product_model_uses_the_displacement_after_bound_snapping() -> None:
    """One spacing at a large bound can change the model decrease by a full term."""
    origin = np.array([2.0**52, 0.0])
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: np.sum((x - origin) ** 2, axis=1) / 2,
        initial_design=origin + 1.0,
        lower=[origin[0], -2.0],
        upper=[np.inf, 2.0],
    )
    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: x - origin,
        hessian_vector_function=lambda x, v: v,
    )
    trial = result.history[0]
    assert isinstance(trial, TrustRegionIteration)
    assert_array_equal(trial.trial_point, origin)
    assert trial.predicted_reduction == trial.actual_reduction == 1.0


def test_budget_interrupted_product_retains_the_probe_count() -> None:
    """A denied second probe must not count a completed product or erase gradient calls."""
    problem = OptimizationProblem(
        lambda x: x[:, 0] ** 2,
        np.array([[1.0]]),
        Bounds(np.array([-2.0]), np.array([2.0])),
        evaluation_budget=EvaluationBudget(total=3),
    )
    calls = 0

    def gradient(scalar: Callable[[FloatArray], float], x: FloatArray) -> FloatArray:
        nonlocal calls
        calls += 1
        scalar(x)
        return 2 * x

    result = trust_region(
        problem,
        options=TrustRegionOptions(hessian_vector_difference="central"),
        gradient_function=gradient,
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == 3
    assert result.counts.gradient == calls == 3
    assert result.counts.hessian_vector_products == 0
    assert_array_equal(result.point, [1.0])
