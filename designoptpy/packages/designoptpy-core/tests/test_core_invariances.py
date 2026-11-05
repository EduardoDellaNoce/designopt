# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check results that must not change under additive offsets or coordinate units.

A first-order filter is linear and starts from the first sample, so an additive offset passes
through unchanged. An affine signal has a constant exact derivative at any time spacing.
Normalized distances do not depend on coordinate units.
"""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.regions import select_max_distance, sort_min_distance
from designoptpy.core.signal import derivative_with_low_pass_filter, low_pass_filter_first_order


def test_filter_preserves_an_additive_offset() -> None:
    """Check filter preserves an additive offset.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The step 0, 5, 5 filters to 0, 1, 2.6; the offset step 7, 12, 12 adds 7 to each value.

    Regression: Low-pass filtering must preserve an additive signal offset.
    """
    assert_allclose(
        low_pass_filter_first_order([7, 12, 12], [0, 0.1, 0.2], 0.2), [7, 8, 9.6], atol=1e-12
    )


def test_derivative_filter_preserves_affine_irregular_signal() -> None:
    """Check derivative filter preserves affine irregular signal.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Verify that an irregular-time affine input (a weighted sum plus a constant) has its exact
    derivative throughout.

    The signal equals 7+2t, so its filtered derivative is two at every sample when initialized from
    that slope.

    Regression: Irregular time spacing must not change the exact slope of an affine filtered signal.
    """
    assert_allclose(derivative_with_low_pass_filter([7, 9, 13, 19], [0, 1, 3, 6]), 2, atol=1e-12)


def test_distance_ordering_is_invariant_to_coordinate_units() -> None:
    """Check distance ordering is invariant to coordinate units.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Verify that enabled normalization preserves selections and segment lengths across units.

    Rescaling each nonfixed dimension cancels in range normalization. The fixed third coordinate
    contributes no distance.

    Regression: Normalized distance selection and paths must not depend on coordinate units.
    """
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
