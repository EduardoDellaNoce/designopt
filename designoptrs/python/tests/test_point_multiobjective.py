# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check multiobjective argument and result conversion in the Python extension."""

import unittest

import designoptrs as opt
import numpy as np


class Multiobjective(unittest.TestCase):
    """Keep row order, optional sampling and unavailable volume signals across the binding."""

    def test_reference_geometry(self) -> None:
        """Return vectors and matrices of the expected ranks for the two-layer lattice."""
        rows = opt.reference_directions(2, 1, inner_partitions=1)
        self.assertEqual(rows.shape, (4, 2))
        target = opt.ideal_point(rows)
        weights = opt.nadir_estimate(rows)
        np.testing.assert_array_equal(target, [0, 0])
        np.testing.assert_array_equal(weights, [1, 1])
        np.testing.assert_allclose(opt.normalize_by_intercepts(rows), rows)
        scores = opt.achievement_scalarizing_function(
            rows, target, weights, augmentation=0.5
        )
        np.testing.assert_array_equal(scores, [1.5, 1.5, 1.25, 1.25])

    def test_contributions(self) -> None:
        """Preserve unavailable results and seed handling without rounding large integer data."""
        front = [[1, 3], [2, 1]]
        np.testing.assert_array_equal(
            opt.hypervolume_contributions(front, [4, 4]), [1, 4]
        )
        self.assertIsNone(opt.hypervolume_contributions([[0, 0]], [1e-200, 1e-200]))
        first = opt.hypervolume_contributions(
            front, [4, 4], monte_carlo_samples=50, rng=3
        )
        second = opt.hypervolume_contributions(
            front, [4, 4], monte_carlo_samples=50, rng=3
        )
        np.testing.assert_array_equal(first, second)
        with self.assertRaisesRegex(ValueError, "rng"):
            opt.hypervolume_contributions(front, [4, 4], rng=3)
        with self.assertRaisesRegex(ValueError, "reference"):
            opt.hypervolume_contributions(front, [2**53 + 1, 4])
