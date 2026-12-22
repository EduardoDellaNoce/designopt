# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check conjugate-gradient options and custom coefficients at the native Python boundary."""

import unittest

import numpy as np

from designoptrs import (
    PointBounds,
    dai_yuan_coefficient,
    hager_zhang_coefficient,
    hestenes_stiefel_coefficient,
    optimize_gradient,
    polak_ribiere_plus_coefficient,
)
from designoptrs.contracts import CustomLineSearchChoice, FloatArray


class ConjugateGradient(unittest.TestCase):
    """Check that the binding preserves the previous direction and the restart decision."""

    def test_public_coefficients_use_three_vectors(self) -> None:
        """A nonorthogonal gradient pair distinguishes all four formulas."""
        for coefficient, expected in (
            (polak_ribiere_plus_coefficient, 2 / 5),
            (hestenes_stiefel_coefficient, 4 / 9),
            (dai_yuan_coefficient, 5 / 9),
            (hager_zhang_coefficient, 62 / 81),
        ):
            self.assertAlmostEqual(coefficient([1, 2], [3, -1], [-3, 1]), expected)

    def test_powell_restart_preserves_the_raw_coefficient(self) -> None:
        """A strong Wolfe trial triggers Powell's test after one accepted step."""
        result = optimize_gradient(
            "conjugate-gradient",
            lambda x: float(0.25 * x[0] ** 2 + x[1] ** 2),
            [2.0, 0.5],
            PointBounds([-5.0, -5.0], [5.0, 5.0]),
            gradient=lambda x: x * np.array([0.5, 2.0]),
            options={
                "max_iterations": 2,
                "beta": "dai-yuan",
                "restart": "powell",
                "line_search": {"kind": "strong-wolfe-search"},
                "retain_line_search": False,
            },
        )
        step = result["history"][1]
        self.assertTrue(step["restarted"])
        self.assertEqual(step["conjugacy_coefficient"], 0.5)
        self.assertEqual(step["effective_coefficient"], 0.0)
        self.assertEqual(step["line_search_name"], "strong_wolfe_search")
        self.assertIsNone(step["line_search"])

    def test_coefficient_receives_the_unnormalized_direction(self) -> None:
        """Only the line search sees the normalized direction."""
        directions: list[FloatArray] = []

        def weight(current: FloatArray, previous: FloatArray, direction: FloatArray) -> float:
            """Record the previous direction and take a steepest descent step."""
            directions.append(direction)
            return 0.0

        def quarter_step(x: FloatArray, d: FloatArray, maximum: float) -> CustomLineSearchChoice:
            """Accept a displacement of one quarter within the bounds."""
            return {"step_size": min(0.25, maximum), "converged": True}

        result = optimize_gradient(
            "conjugate-gradient",
            lambda x: float(x @ x),
            [2.0],
            PointBounds([-5.0], [5.0]),
            gradient=lambda x: 2 * x,
            options={"max_iterations": 2, "normalize_direction": True},
            line_search=quarter_step,
            conjugacy_coefficient=weight,
        )
        np.testing.assert_array_equal(directions, [[0.0], [-4.0]])
        self.assertEqual(result["history"][1]["line_search_name"], "quarter_step")

    def test_conflicting_coefficient_raises_before_evaluation(self) -> None:
        """A callback cannot replace an explicitly selected alternative formula."""
        with self.assertRaisesRegex(ValueError, "beta"):
            optimize_gradient(
                "conjugate-gradient",
                lambda x: float(x @ x),
                [1.0],
                PointBounds([-5.0], [5.0]),
                options={"beta": "dai-yuan"},
                conjugacy_coefficient=hager_zhang_coefficient,
            )
