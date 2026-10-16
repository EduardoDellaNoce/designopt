"""Check results that must not change under offsets, coordinate units, or retention options.

A first-order filter is linear and starts from the first sample, so an additive offset passes
through unchanged. An affine signal has a constant exact derivative at any time spacing.
Normalized distances do not depend on coordinate units. Trace retention only stores evaluation
points, so it cannot change derivative values.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from designopt.core.numdiff import hessian
from designopt.core.regions import select_max_distance, sort_min_distance
from designopt.core.signal import derivative_with_low_pass_filter, low_pass_filter_first_order


def test_filter_preserves_an_additive_offset() -> None:
    """The step 0, 5, 5 filters to 0, 1, 2.6; the offset step 7, 12, 12 adds 7 to each value."""
    assert_allclose(
        low_pass_filter_first_order([7, 12, 12], [0, 0.1, 0.2], 0.2), [7, 8, 9.6], atol=1e-12
    )


def test_derivative_filter_preserves_affine_irregular_signal() -> None:
    """Verify that an irregular-time affine input (a weighted sum plus a constant) has its exact
    derivative throughout."""
    assert_allclose(derivative_with_low_pass_filter([7, 9, 13, 19], [0, 1, 3, 6]), 2, atol=1e-12)


def test_distance_ordering_is_invariant_to_coordinate_units() -> None:
    """Verify that enabled normalization preserves selections and segment lengths across units."""
    points = np.array([[0.9, 0, 3], [0.5, 0.8, 3], [0.1, 0.4, 3]])
    reference = np.array([[0, 0, 3]])
    scale = [1000, 0.01, 5]
    assert_array_equal(
        select_max_distance(reference, points),
        select_max_distance(reference * scale, points * scale),
    )
    order, length = sort_min_distance(points)
    changed_order, changed_length = sort_min_distance(points * scale)
    assert_array_equal(order, changed_order)
    assert_allclose(length, changed_length, atol=1e-12)


def test_hessian_without_trace_keeps_the_gradient_values() -> None:
    """The quadratic x1**2 + x2**2 has gradient (2, 4) at (1, 2) and Hessian 2*I."""
    result = hessian(lambda x: np.sum(x * x, axis=1), [[1.0, 2.0]], retain_evaluation_trace=False)
    assert_allclose(result.values[0, 0], [[2, 0], [0, 2]], atol=1e-6)
    assert_allclose(result.gradient_values[0, 0], [2, 4], atol=1e-8)
    assert result.evaluation_points.size == 0
