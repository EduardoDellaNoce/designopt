# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the public tube section properties: area, second moment of area, and wall deficit."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.truss import tube_section_properties

# Twelve (radius, thickness) cases: valid tubes, a solid bar, a wall thicker than the radius,
# and invalid primitive dimensions (zero, negative, NaN, and infinite values).
_RADIUS = [0.03, 0.03, 0.03, 0.03, -0.01, 0.0, np.nan, np.inf, 0.05, 1.0, 2.0, 0.03]
_THICKNESS = [0.003, 0.03, 0.04, 0.0, 0.002, 0.001, 0.001, 0.001, np.nan, 0.5, 3.5, -0.001]
# Expected values: A = pi t (2 r - t) and I = A (r**2 + (r - t)**2) / 4. A solid bar
# (t == r) has zero deficit, a wall thicker than the radius keeps the deficit t - r, and
# a radius or thickness that is not positive and finite gets the +inf deficit.
_AREA = [
    5.372123437638545e-4,
    2.8274333882308137e-3,
    *[np.nan] * 7,
    2.356194490192345,
    np.nan,
    np.nan,
]
_INERTIA = [
    2.1877972699782974e-7,
    6.36172512351933e-7,
    *[np.nan] * 7,
    0.7363107781851077,
    np.nan,
    np.nan,
]
_DEFICIT = [
    -0.027,
    0.0,
    0.010000000000000002,
    *[np.inf] * 6,
    -0.5,
    1.5,
    np.inf,
]


def test_tube_sections_give_annulus_properties_and_wall_deficits() -> None:
    """Tube sections give annulus properties, wall deficits, and keep the input shape."""
    shape = (3, 4)
    sections = tube_section_properties(np.reshape(_RADIUS, shape), np.reshape(_THICKNESS, shape))
    for values in (sections.area, sections.moment_of_inertia, sections.geometry_deficit):
        assert values.shape == shape
    # assert_allclose compares NaN positions as equal and infinities exactly.
    assert_allclose(sections.area, np.reshape(_AREA, shape), rtol=1e-15, atol=0.0)
    assert_allclose(sections.moment_of_inertia, np.reshape(_INERTIA, shape), rtol=1e-15, atol=0.0)
    assert_allclose(sections.geometry_deficit, np.reshape(_DEFICIT, shape), rtol=1e-15, atol=0.0)


def test_tube_section_overflow_raises_instead_of_infinite_inertia() -> None:
    """An overflowing second moment of area raises ValueError instead of a false safe signal."""
    # The area pi t (2 r - t) is about 2 pi, but r**2 overflows to an infinite inertia.
    with pytest.raises(ValueError, match="second moment of area"):
        tube_section_properties(1e155, 1e-155)


@pytest.mark.parametrize(
    ("radius", "thickness"),
    [
        ([0.03, 0.03, 0.03], [0.003, 0.003]),
        ([0.03 + 0.0j], [0.003]),
    ],
    ids=["mismatched-shapes", "complex-radius"],
)
def test_tube_sections_reject_mismatched_or_complex_inputs(
    radius: list[float] | list[complex], thickness: list[float]
) -> None:
    """Mismatched shapes and complex values raise ValueError."""
    with pytest.raises(ValueError, match="radius"):
        tube_section_properties(radius, thickness)
