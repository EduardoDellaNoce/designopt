"""Check ellipse scores and center distances against formula-based geometry.

Use known centers, rotated axes, and a three-four-five triangle to verify values and
input
validation.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import numpy as np
import pytest

from examples.simple_examples.geometric_models import (
    distance_to_centers,
    two_ellipses_requirement_space,
)


def test_ellipse_centers_have_zero_corresponding_score() -> None:
    """Each default ellipse accepts its own center with zero normalized score."""

    performance, feasibility = two_ellipses_requirement_space([[11.0, 5.0], [5.0, 6.0]])
    np.testing.assert_allclose([performance[0], feasibility[1]], [0.0, 0.0], atol=1e-12)
    # A right-angle rotation of unequal axes gives analytic points in the original coordinate
    # system.
    parameters = [[0, 0, 2, 1, np.pi / 2], [3, 4, 3, 1, 0]]
    performance, feasibility = two_ellipses_requirement_space(
        [[0, 2], [6, 4]],
        parameters,
    )
    np.testing.assert_allclose(performance, [1, 40], atol=1e-12)
    np.testing.assert_allclose(feasibility, [5, 1], atol=1e-12)


def test_distances_measure_each_design_from_each_center() -> None:
    """A 3-4-5 triangle gives hand-computed distances to two reference points."""

    result = distance_to_centers([[0.0, 0.0], [3.0, 4.0]], [[0.0, 0.0], [3.0, 0.0]])
    np.testing.assert_allclose(result, [[0.0, 3.0], [5.0, 4.0]], atol=1e-12)


def test_distances_default_to_the_origin() -> None:
    """Omitting centers measures radius for sphere and hollow-sphere requirements."""

    np.testing.assert_allclose(
        distance_to_centers([[0.0, 0.0], [3.0, 4.0]]), [[0.0], [5.0]], atol=1e-12
    )


@pytest.mark.parametrize("designs", [[1.0, 2.0], [[1.0, 2.0, 3.0]], [[np.nan, 0.0]]])
def test_ellipses_reject_invalid_design_coordinates(designs: object) -> None:
    """Ellipse inputs must contain finite two-dimensional design rows."""

    with pytest.raises(ValueError, match="designs"):
        two_ellipses_requirement_space(designs)


@pytest.mark.parametrize("centers", [[[0.0]], [[np.inf, 0.0]]])
def test_distances_reject_incompatible_centers(centers: object) -> None:
    """Centers must be finite and have the same dimension as the designs."""

    with pytest.raises(ValueError, match="centers"):
        distance_to_centers([[3.0, 4.0]], centers)
