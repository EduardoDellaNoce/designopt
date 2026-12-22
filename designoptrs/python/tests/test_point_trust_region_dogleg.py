# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check dogleg options and evidence through the Python binding."""

import unittest

from designoptrs import DesignBox, trust_region


class TrustRegionDoglegTests(unittest.TestCase):
    """Cover subproblem selection and diagnostics in native trust-region calls."""

    def test_dogleg_fallback(self) -> None:
        """A concave quadratic must trigger the Cauchy fallback only for dogleg."""
        for method in ("steihaug-cg", "dogleg"):
            result = trust_region(
                lambda x: -float(x @ x),
                [1.0],
                DesignBox([-2.0], [2.0]),
                options={"subproblem": method},
            )
            trial = result["history"][0]
            self.assertEqual(trial["subproblem_fallback"], method == "dogleg")
            self.assertEqual(trial["cg_stop_reason"] == "not_run", method == "dogleg")
            self.assertEqual(result["counts"]["subproblems"], 1)

    def test_dogleg_excludes_product_callbacks(self) -> None:
        """A product callback must fail before the solver evaluates the objective."""
        with self.assertRaisesRegex(ValueError, "hessian_vector_function"):
            trust_region(
                lambda x: self.fail("unexpected objective call"),
                [1.0],
                DesignBox([-2.0], [2.0]),
                options={"subproblem": "dogleg"},
                hessian_vector_function=lambda x, v: v,
            )
