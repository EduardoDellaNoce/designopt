# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check ellipse scores, center distances, and the dimension-scaled sphere against formulas."""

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
    """Ellipse scores are zero at the default centers and analytic at points of rotated axes."""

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
    """A 3-4-5 triangle gives hand-computed distances, one column per center."""

    # Distinct centers expose transposed or wrongly paired result columns.
    result = distance_to_centers([[0.0, 0.0], [3.0, 4.0]], [[0.0, 0.0], [3.0, 0.0]])
    np.testing.assert_allclose(result, [[0.0, 3.0], [5.0, 4.0]], atol=1e-12)


def test_distances_default_to_the_origin() -> None:
    """Distances without centers measure from the origin."""

    np.testing.assert_allclose(
        distance_to_centers([[0.0, 0.0], [3.0, 4.0]]), [[0.0], [5.0]], atol=1e-12
    )


@pytest.mark.parametrize("designs", [[1.0, 2.0], [[1.0, 2.0, 3.0]], [[np.nan, 0.0]]])
def test_ellipses_reject_invalid_design_coordinates(
    designs: list[float] | list[list[float]],
) -> None:
    """Ellipse designs that are not finite two-column rows raise ``ValueError``."""

    with pytest.raises(ValueError, match="designs"):
        two_ellipses_requirement_space(designs)


@pytest.mark.parametrize("centers", [[[0.0]], [[np.inf, 0.0]]])
def test_distances_reject_incompatible_centers(centers: list[list[float]]) -> None:
    """Nonfinite centers or centers of another dimension than the designs raise ``ValueError``."""

    with pytest.raises(ValueError, match="centers"):
        distance_to_centers([[3.0, 4.0]], centers)


def test_run_records_the_center_scores_and_origin_distances_it_prints(tmp_path: Path) -> None:
    """The example entry returns the analytic values and records its printed values."""
    performance, feasibility, distances, sphere_values = run(results_folder=tmp_path)
    np.testing.assert_allclose([performance[0], feasibility[1]], [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(distances, [[0.0], [5.0]], atol=1e-12)
    # The radius sqrt(3)/2 gives these values at [0.5, 0.3, 0.1], [2, 3, 1], and a box corner.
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
    """Every corner of the unit-width cube lies on the dimension-scaled sphere."""
    # The radius sqrt(n)/2 is the distance of each corner of [-0.5, 0.5]^n from the origin.
    corners = np.array(list(itertools.product((-0.5, 0.5), repeat=dimension)))
    np.testing.assert_allclose(dimension_scaled_sphere(corners), 0.0, atol=1e-15)
    np.testing.assert_allclose(
        dimension_scaled_sphere(np.zeros((1, dimension))), [-math.sqrt(dimension) / 2.0]
    )
