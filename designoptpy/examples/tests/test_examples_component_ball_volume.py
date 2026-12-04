# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the ball volume fractions of component products against closed forms."""

from __future__ import annotations

import math

import numpy as np
import pytest

from examples.research_studies.component_ball_volume_fraction import (
    component_volume_fraction,
    run,
)


# Square of side 2/sqrt(2) in the unit disk: 2/pi. Cube of side 2/sqrt(3) in the unit ball:
# (2/sqrt(3))^3/(4 pi/3). Two disks of radius 1/sqrt(2) in 4-D: (pi/2)^2/(pi^2/2) = 0.5.
# The 4-D box: 1/(pi^2/2). Three disks of radius 1/sqrt(3) in 6-D: (pi/3)^3/(pi^3/6) = 2/9.
@pytest.mark.parametrize(
    ("dimension", "n_components", "expected"),
    [
        (1, 1, 1.0),
        (2, 2, 2.0 / math.pi),
        (3, 3, (2.0 / math.sqrt(3.0)) ** 3 / (4.0 * math.pi / 3.0)),
        (4, 2, 0.5),
        (4, 4, 2.0 / math.pi**2),
        (6, 3, 2.0 / 9.0),
    ],
)
def test_component_volume_fractions_match_closed_forms(
    dimension: int, n_components: int, expected: float
) -> None:
    """The log-space fraction equals the closed form ``V_k(R / sqrt(c))^c / V_d(R)``."""
    np.testing.assert_allclose(
        component_volume_fraction(dimension, n_components), expected, rtol=1e-12
    )


def test_box_components_keep_the_smallest_fraction() -> None:
    """The ratio table divides every fraction by the smallest, box fraction of its dimension."""
    study = run(maximum_dimension=12, results_folder=None, show_figures=False)
    for dimension in range(1, 13):
        column = study.ratio_to_smallest[:, dimension - 1]
        # The box (c = d) keeps the smallest fraction, so its ratio is exactly 1.
        assert column[dimension - 1] == 1.0
        assert np.all(column[np.isfinite(column)] >= 1.0)


def test_component_count_must_divide_the_dimension() -> None:
    """An inadmissible component count or a non-integer dimension is rejected."""
    with pytest.raises(ValueError, match="n_components must divide dimension"):
        component_volume_fraction(5, 2)
    with pytest.raises(TypeError, match="dimension"):
        component_volume_fraction(4.0, 2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_components"):
        component_volume_fraction(4, 0)
