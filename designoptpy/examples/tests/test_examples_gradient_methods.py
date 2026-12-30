# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the first change in direction and the solutions of the curved valley."""

import numpy as np
from numpy.testing import assert_allclose

from examples.optimization_algorithms.tier_02_gradient_methods import (
    conjugate_gradient,
    modified_newton,
    quasi_newton,
)


def test_conjugate_direction_preserves_the_first_line_minimum() -> None:
    """The second move must retain conjugacy on the elliptical bowl."""
    result = conjugate_gradient.run(results_folder=None, show_figures=False)
    first, second = result.history[:2]
    d1 = first.point - np.array([-3.0, 1.0])
    d2 = second.point - first.point
    assert_allclose(d1 @ np.diag([2.0, 8.0]) @ d2, 0.0, atol=1e-6)
    assert result.success
    assert_allclose(result.point, [1.0, 2.0], atol=1e-5)


def test_curvature_lessons_follow_the_valley_to_its_minimum() -> None:
    """The full runs must solve the curved problem after the bowl demonstration."""
    for lesson in (modified_newton, quasi_newton):
        result = lesson.run(results_folder=None, show_figures=False)
        assert result.success
        assert_allclose(result.point, [1.0, 1.0], atol=1e-5)
        assert abs(result.objective_value) < 1e-9
