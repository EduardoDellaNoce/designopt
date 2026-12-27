# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check bounded Newton callbacks and retained observations through the Python binding."""

from __future__ import annotations

import unittest

import numpy as np

from designoptrs import ConstraintResiduals, DesignBox, truncated_newton
from designoptrs.contracts import TruncatedNewtonIteration


class TruncatedNewtonTests(unittest.TestCase):
    """Cover callback precedence and diagnostic conversion."""

    def test_curvature_exit_in_progress_and_history(self) -> None:
        """Both records keep the direction and value at a bound after negative curvature."""
        seen: list[TruncatedNewtonIteration] = []

        def observe(step: TruncatedNewtonIteration) -> bool:
            """Collect each search for comparison with the retained history."""
            seen.append(step)
            return False

        result = truncated_newton(
            lambda x: -float(x @ x),
            [1.0],
            DesignBox([-2.0], [2.0]),
            options={"forcing": "constant", "preconditioner": "diagonal"},
            gradient=lambda x: -2.0 * x,
            hessian_vector_function=lambda x, v: -2.0 * v,
            constraints=lambda x: ConstraintResiduals(inequality=[x[0] - 2.0]),
            progress=observe,
        )
        self.assertTrue(result["success"])
        self.assertEqual(result["counts"]["hessian_vector_products"], 2)
        for step in (seen[0], result["history"][0]):
            self.assertEqual(step["inner_exit"], "negative_curvature")
            self.assertTrue(step["descent_fallback"])
            np.testing.assert_array_equal(step["search_direction"], [2.0])
            evaluation = step["evaluation"]
            line = step["line_search"]
            if evaluation is None or line is None:
                self.fail("Missing retained merit or search evidence")
            self.assertEqual(evaluation["objective"], -4.0)
            self.assertIsInstance(evaluation["constraints"], ConstraintResiduals)
            self.assertEqual(line["step_size"], 0.5)

    def test_stop_after_custom_search_rejection(self) -> None:
        """A true progress reply takes precedence over a rejected custom search."""
        result = truncated_newton(
            lambda rows: np.sum(rows**2, axis=1),
            [1.0],
            DesignBox([-2.0], [2.0]),
            vectorized=True,
            options={
                "first_derivative_stencil": "two-point",
                "hessian_vector_difference": "central",
                "retain_derivative_records": True,
                "retain_evaluations": False,
            },
            line_search=lambda x, d, maximum: {"step_size": 0.0, "converged": False},
            progress=lambda step: True,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertIsNone(result["history"][0]["evaluation"])
        self.assertIsNotNone(result["history"][0]["gradient_record"])

    def test_conflicting_product_sources(self) -> None:
        """An explicit stencil excludes a Hessian-vector callback before model work."""
        with self.assertRaisesRegex(ValueError, "hessian_vector_difference"):
            truncated_newton(
                lambda x: self.fail("unexpected objective call"),
                [1.0],
                DesignBox([-2.0], [2.0]),
                options={"hessian_vector_difference": "central"},
                hessian_vector_function=lambda x, v: v,
            )
