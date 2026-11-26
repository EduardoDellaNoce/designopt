# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the ball volume fractions of component products against closed forms.

The study ``research_studies/component_ball_volume_fraction.py`` computes, in log space, the
fraction of a ball that a product of equal component balls keeps. The tests compare the
fractions with hand-derived closed forms, check that the box keeps the smallest fraction, and
check the input domain. The call of ``run`` passes ``results_folder=None`` and
``show_figures=False``, so it writes no file and shows no window.

pytest.mark.parametrize runs a test once for each specified input case.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from examples.research_studies.component_ball_volume_fraction import (
    component_volume_fraction,
    run,
)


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
    """The log-space fraction equals the closed form of small dimensions.

    Parameters
    ----------
    dimension : int
        Dimension ``d`` of the complete ball.
    n_components : int
        Number of equal components ``c``.
    expected : float
        Closed-form fraction ``V_k(R / sqrt(c))^c / V_d(R)``.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The square of side ``2 / sqrt(2)`` inside the unit disk keeps ``2 / pi``; the cube of side
    ``2 / sqrt(3)`` inside the unit ball keeps ``(2 / sqrt(3))^3 / (4 pi / 3)``. Two disks of
    radius ``1 / sqrt(2)`` keep ``(pi / 2)^2 / (pi^2 / 2) = 0.5`` of the four-dimensional ball;
    the four-dimensional box keeps ``1 / (pi^2 / 2) = 2 / pi^2``. Three disks of radius
    ``1 / sqrt(3)`` keep ``(pi / 3)^3 / (pi^3 / 6) = 2 / 9`` of the six-dimensional ball.

    Regression: a wrong Gamma argument, radius, or exponent in the log-space formula.
    """
    np.testing.assert_allclose(
        component_volume_fraction(dimension, n_components), expected, rtol=1e-12
    )


def test_box_components_keep_the_smallest_fraction() -> None:
    """The ratio table divides every fraction by the box fraction of its dimension.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The box (``c = d``) keeps the smallest fraction of each dimension, so its ratio is exactly
    1 and every other admissible ratio of the column is at least 1.

    Regression: the ratio figure is normalized by another count than the box.
    """
    study = run(maximum_dimension=12, results_folder=None, show_figures=False)
    for dimension in range(1, 13):
        column = study.ratio_to_smallest[:, dimension - 1]
        assert column[dimension - 1] == 1.0
        assert np.all(column[np.isfinite(column)] >= 1.0)


def test_component_count_must_divide_the_dimension() -> None:
    """An inadmissible component count or a non-integer dimension is rejected.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Two equal components cannot split five variables, a float is not a dimension, and a
    product needs at least one component.

    Regression: an inadmissible count returns a meaningless number.
    """
    with pytest.raises(ValueError, match="n_components must divide dimension"):
        component_volume_fraction(5, 2)
    with pytest.raises(TypeError, match="dimension"):
        component_volume_fraction(4.0, 2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_components"):
        component_volume_fraction(4, 0)
