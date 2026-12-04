# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check results that must not change under additive offsets or coordinate units."""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.regions import select_max_distance, sort_min_distance
from designoptpy.core.signal import derivative_with_low_pass_filter, low_pass_filter_first_order


def test_filter_preserves_an_additive_offset() -> None:
    """First-order low-pass filtering passes an additive signal offset through unchanged."""
    # The step 0, 5, 5 filters to 0, 1, 2.6, so the offset step 7, 12, 12 gives 7, 8, 9.6.
    assert_allclose(
        low_pass_filter_first_order([7, 12, 12], [0, 0.1, 0.2], 0.2), [7, 8, 9.6], atol=1e-12
    )


def test_derivative_filter_preserves_affine_irregular_signal() -> None:
    """The filtered derivative of an affine signal is its exact slope at irregular spacing."""
    # The signal is 7 + 2t, so its derivative is 2 at every sample.
    assert_allclose(derivative_with_low_pass_filter([7, 9, 13, 19], [0, 1, 3, 6]), 2, atol=1e-12)


def test_distance_ordering_is_invariant_to_coordinate_units() -> None:
    """Normalized distance selection and path ordering do not depend on coordinate units."""
    points = np.array([[0.9, 0, 3], [0.5, 0.8, 3], [0.1, 0.4, 3]])
    reference = np.array([[0, 0, 3]])
    # Range normalization cancels each scale; the fixed third coordinate adds no distance.
    scale = [1000, 0.01, 5]
    assert_array_equal(
        select_max_distance(reference, points),
        select_max_distance(reference * scale, points * scale),
    )
    order, length = sort_min_distance(points)
    changed_order, changed_length = sort_min_distance(points * scale)
    assert_array_equal(order, changed_order)
    assert_allclose(length, changed_length, atol=1e-12)
