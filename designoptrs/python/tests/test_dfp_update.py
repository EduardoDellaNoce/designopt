# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Exercise the Davidon-Fletcher-Powell (DFP) update and method selection in the native binding."""

import unittest

import numpy as np

from designoptrs import DesignBox, dfp_inverse_update, optimize_gradient


class DfpUpdate(unittest.TestCase):
    """Check that the binding routes both the arithmetic choice and the solver update."""

    def test_dfp_returns_matrix_and_skip_decision(self) -> None:
        """Both arithmetic forms return the secant matrix or a copy on a failed curvature guard."""
        for form in ("product", "rank-two"):
            matrix, applied = dfp_inverse_update(np.eye(2), [1, 1], [0, 1], form=form)
            self.assertTrue(applied)
            np.testing.assert_array_equal(matrix, [[2, 1], [1, 1]])
        matrix, applied = dfp_inverse_update(np.eye(2), [1, 1], [0, -1])
        self.assertFalse(applied)
        np.testing.assert_array_equal(matrix, np.eye(2))
        with self.assertRaisesRegex(ValueError, "form"):
            dfp_inverse_update(np.eye(2), [1, 1], [0, 1], form="unknown")  # type: ignore[arg-type]

    def test_solver_records_the_dfp_matrix(self) -> None:
        """The quasi-Newton history contains the requested DFP estimate after the first step."""
        result = optimize_gradient(
            "quasi-newton",
            lambda x: float(0.5 * x[0] ** 2 + x[1] ** 2),
            [2.0, 1.0],
            DesignBox([-3.0, -3.0], [3.0, 3.0]),
            gradient=lambda x: x * [1.0, 2.0],
            options={"max_iterations": 2, "update": "dfp", "inverse_update_form": "rank-two"},
        )
        self.assertTrue(result["history"][1]["update_applied"])
        expected = np.array([[17.0, -1.0], [-1.0, 8.0]]) / 15
        estimate = result["history"][1]["inverse_hessian"]
        assert estimate is not None
        np.testing.assert_allclose(estimate, expected, rtol=0.0, atol=1e-14)
