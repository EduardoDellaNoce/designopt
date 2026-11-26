# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check ellipse scores and center distances against formula-based geometry.

The tests use known centers, rotated axes, and a three-four-five triangle to verify
values and input validation.

pytest.mark.parametrize runs a test once for each specified input case.
The call of the example entry ``run`` passes a temporary results folder, so it writes no file
into the repository.
"""

import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from examples.simple_examples.geometric_models import (
    dimension_scaled_sphere,
    distance_to_centers,
    run,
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


def test_run_records_the_center_scores_and_origin_distances_it_prints(tmp_path: Path) -> None:
    """The example entry returns the analytic values and records its printed values.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that receives the run folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each default ellipse accepts its own center with the score zero, and the row [3, 4] has
    radius five. The dimension-scaled sphere of radius ``sqrt(3) / 2`` gives
    ``sqrt(0.35) - sqrt(3) / 2`` for ``[0.5, 0.3, 0.1]``, ``sqrt(14) - sqrt(3) / 2`` for
    ``[2, 3, 1]``, and zero for the box corner ``[0.5, 0.5, 0.5]``. The run folder must hold the
    printed distances and sphere values.

    Regression: the entry changing its analytic values, or printing outside the run folder.
    """
    performance, feasibility, distances, sphere_values = run(results_folder=tmp_path)
    np.testing.assert_allclose([performance[0], feasibility[1]], [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(distances, [[0.0], [5.0]], atol=1e-12)
    np.testing.assert_allclose(
        sphere_values,
        [math.sqrt(0.35) - math.sqrt(3.0) / 2.0, math.sqrt(14.0) - math.sqrt(3.0) / 2.0, 0.0],
        atol=1e-12,
    )
    (run_folder,) = (tmp_path / "geometric_models").iterdir()
    log = (run_folder / "Console Output.txt").read_text(encoding="utf-8")
    assert "distances to the origin:" in log
    assert "dimension-scaled sphere values:" in log


@pytest.mark.parametrize("dimension", [1, 2, 3, 4, 5, 6])
def test_dimension_scaled_sphere_places_the_unit_box_corners_on_its_boundary(
    dimension: int,
) -> None:
    """Every corner of the unit-width cube lies on the dimension-scaled sphere.

    Parameters
    ----------
    dimension : int
        Number of variables ``n``.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The radius ``sqrt(n) / 2`` equals the distance of each corner of ``[-0.5, 0.5]^n`` from the
    origin, so every corner gives zero, and the origin gives ``-sqrt(n) / 2``.

    Regression: a radius that does not scale with the dimension, which would break the
    unit-box reference.
    """
    corners = np.array(list(itertools.product((-0.5, 0.5), repeat=dimension)))
    np.testing.assert_allclose(dimension_scaled_sphere(corners), 0.0, atol=1e-15)
    np.testing.assert_allclose(
        dimension_scaled_sphere(np.zeros((1, dimension))), [-math.sqrt(dimension) / 2.0]
    )
