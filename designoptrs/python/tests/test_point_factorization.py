# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that the bindings preserve factor and solution shapes."""

import unittest

import designoptrs as opt
import numpy as np


class PointFactorization(unittest.TestCase):
    """Check that the factor object preserves native evidence and solution shapes."""

    def test_factor_object_solves_vectors_and_matrices(self) -> None:
        """Preserve both right-hand side ranks and detach array properties from solver state."""
        matrix = np.array([[0.0, 0.0, 2.0], [0.0, -1.0, 1.0], [2.0, 1.0, 0.0]])
        factors = opt.bunch_kaufman(matrix)
        self.assertIsInstance(factors, opt.BunchKaufmanFactorization)
        self.assertEqual(factors.inertia, (1, 2, 0))
        p = factors.permutation
        np.testing.assert_allclose(
            factors.lower @ factors.block_diagonal @ factors.lower.T, matrix[np.ix_(p, p)]
        )
        factors.lower.fill(0.0)
        np.testing.assert_allclose(factors.solve(matrix), np.eye(3))
        np.testing.assert_allclose(factors.solve(matrix[:, 0]), [1.0, 0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "rhs"):
            factors.solve(np.ones((3, 1, 1)))

    def test_secular_equation_returns_the_residual_and_derivative(self) -> None:
        """The shift derivative must reach Python after the residual."""
        pair = opt.trust_region_secular_equation([1.0], [[2.0]], 0.5)
        self.assertEqual(pair, (-1.0, 0.25))
