# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check normal boundary intersection through the Python extension."""

import unittest

import designoptrs as opt
import numpy as np
from numpy.typing import NDArray


class NormalBoundaryIntersection(unittest.TestCase):
    """Keep the original callback width and signed line coordinate distinct."""

    def test_signed_step(self) -> None:
        """A negative step reaches the midpoint intersection beyond the payoff segment."""
        scalar = opt.normal_boundary_intersection_problem([[0, 1], [1, 0]], [0.5, 0.5])

        def objectives(x: NDArray[np.float64]) -> NDArray[np.float64]:
            self.assertEqual(x.shape, (2, 1))
            return np.column_stack((x, 1 - x)) + 3 * x * (1 - x)

        values = scalar.evaluate(
            objectives,
            [0.5],
            opt.PointBounds([0], [1]),
            [[0.5, -0.75], [0.5, 0]],
            vectorized=True,
        )
        np.testing.assert_array_equal(values["objective"], [0.75, 0])
        np.testing.assert_array_equal(values["equality"], [[0, 0], [0.75, 0.75]])
        np.testing.assert_array_equal(values["initial_point"], [0.5, 0])

    def test_invalid_line(self) -> None:
        """Keep invalid simplex weights distinct from a zero direction."""
        with self.assertRaisesRegex(ValueError, "beta"):
            opt.normal_boundary_intersection_problem([[0, 1], [1, 0]], [1.5, -0.5])
        with self.assertRaisesRegex(RuntimeError, "payoff_table"):
            opt.normal_boundary_intersection_problem([[0, 1], [0, 1]], [0.5, 0.5])
