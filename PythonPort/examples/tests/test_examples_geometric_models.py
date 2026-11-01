# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check ellipse scores and center distances against formula-based geometry.

The tests use known centers, rotated axes, and a three-four-five triangle to verify
values and input validation.

pytest.mark.parametrize runs a test once for each specified input case.
"""

import numpy as np
import pytest

from examples.simple_examples.geometric_models import (
    distance_to_centers,
    two_ellipses_requirement_space,
)


def test_ellipse_centers_have_zero_corresponding_score() -> None:
    """Each default ellipse accepts its own center with zero normalized score.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Rotating into ellipse axes makes the score the sum of squared normalized coordinates.

    Regression: ellipse translation or rotation changing analytic center and boundary scores.
    """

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
    """A 3-4-5 triangle gives hand-computed distances to two reference points.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Euclidean distance is sqrt(sum((design-center)**2)). Distinct references expose
    transposed or incorrectly paired result columns.

    Regression: distance batches swapping design rows and reference-center columns.
    """

    result = distance_to_centers([[0.0, 0.0], [3.0, 4.0]], [[0.0, 0.0], [3.0, 0.0]])
    np.testing.assert_allclose(result, [[0.0, 3.0], [5.0, 4.0]], atol=1e-12)


def test_distances_default_to_the_origin() -> None:
    """Omitting centers measures radius for sphere and hollow-sphere requirements.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Distance to the origin is the coordinate-vector norm. The row [3,4] therefore has radius
    five.

    Regression: omitted centers producing distances from a point other than the origin.
    """

    np.testing.assert_allclose(
        distance_to_centers([[0.0, 0.0], [3.0, 4.0]]), [[0.0], [5.0]], atol=1e-12
    )


@pytest.mark.parametrize("designs", [[1.0, 2.0], [[1.0, 2.0, 3.0]], [[np.nan, 0.0]]])
def test_ellipses_reject_invalid_design_coordinates(
    designs: list[float] | list[list[float]],
) -> None:
    """Ellipse inputs must contain finite two-dimensional design rows.

    Parameters
    ----------
    designs : list[float] | list[list[float]]
        Invalid ellipse designs: a vector, a three-coordinate row, or a row containing NaN.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Ellipse designs require a finite matrix with exactly two columns.

    Regression: malformed or nonfinite ellipse design coordinates reaching geometry calculations.
    """

    with pytest.raises(ValueError, match="designs"):
        two_ellipses_requirement_space(designs)


@pytest.mark.parametrize("centers", [[[0.0]], [[np.inf, 0.0]]])
def test_distances_reject_incompatible_centers(centers: list[list[float]]) -> None:
    """Centers must be finite and have the same dimension as the designs.

    Parameters
    ----------
    centers : list[list[float]]
        Invalid center rows with a wrong coordinate dimension or a nonfinite coordinate.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Every center must share the finite coordinate dimension of the design rows.

    Regression: nonfinite or wrong-dimensional reference centers reaching distance calculations.
    """

    with pytest.raises(ValueError, match="centers"):
        distance_to_centers([[3.0, 4.0]], centers)
