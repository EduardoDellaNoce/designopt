"""Check quadratic model selection and callback evidence for the method of moving asymptotes."""

# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

import unittest
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

from designoptrs import (
    ConstraintResiduals,
    DesignBox,
    PointBounds,
    optimize_constrained,
)
from designoptrs.contracts import FloatArray


class QuadraticMmaTests(unittest.TestCase):
    """Check the constrained Python interface to the native quadratic approximation."""

    def test_quadratic_callback_receives_centered_rows(self) -> None:
        """The custom solver sees the same curvature in both model rows."""

        def propose(
            objective: Callable[[ArrayLike], FloatArray],
            start: FloatArray,
            bounds: PointBounds,
            constraints: Callable[[ArrayLike], FloatArray],
        ) -> tuple[FloatArray, bool]:
            """Verify model values at the center and at a step of one quarter."""
            np.testing.assert_array_equal(start, [0.25, 0.0])
            self.assertTrue(np.isposinf(bounds.upper[1]))
            rows = np.stack((start, [0.5, 0.0]))
            correction = 0.5 * 0.25**2 / 2
            np.testing.assert_allclose(objective(rows), [-0.25, -0.5 + correction])
            np.testing.assert_allclose(
                constraints(rows), [[-0.65], [-0.4 + correction]]
            )
            return rows[1], True

        result = optimize_constrained(
            "mma",
            lambda x: float(-x[0]),
            lambda x: ConstraintResiduals([x[0] - 0.9]),
            [0.25],
            DesignBox([0.0], [1.0]),
            options={
                "common": {"max_iterations": 1},
                "globalization": "conservative",
                "approximation": "quadratic",
                "raa0": 0.5,
            },
            callbacks={"mma_solver": propose},
        )
        step = result["history"][0]["moving_asymptotes"]
        assert step is not None
        self.assertIsNone(step["positive_coefficients"])
        self.assertIsNone(step["negative_coefficients"])
        np.testing.assert_allclose(step["constant"], [-0.25, -0.65])
        self.assertTrue(step["monotonicity_verified"])

    def test_quadratic_requires_conservative_globalization(self) -> None:
        """The option reader must reject a quadratic model without its acceptance test."""
        with self.assertRaisesRegex(ValueError, "globalization"):
            optimize_constrained(
                "mma",
                lambda x: float(-x[0]),
                lambda x: ConstraintResiduals([x[0] - 0.9]),
                [0.25],
                DesignBox([0.0], [1.0]),
                options={"approximation": "quadratic"},
            )
