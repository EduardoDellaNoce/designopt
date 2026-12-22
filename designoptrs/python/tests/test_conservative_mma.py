"""Check conservative globalization of the method of moving asymptotes (MMA)."""

# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

import unittest

from designoptrs import ConstraintResiduals, DesignBox, optimize_constrained


class ConservativeMmaTests(unittest.TestCase):
    """Check the Python binding for the native trial acceptance rule."""

    def test_retry_limit_and_record(self) -> None:
        """A zero cap rejects the initial underestimate and a larger cap exposes the retry."""
        for limit in (0, 30):
            result = optimize_constrained(
                "mma",
                lambda x: float((x[0] - 0.3) ** 2),
                lambda x: ConstraintResiduals([x[0] - 0.9]),
                [0.8],
                DesignBox([0.0], [1.0]),
                inequality_tolerances=[1e-6],
                options={
                    "common": {"max_iterations": 1},
                    "globalization": "conservative",
                    "max_inner_iterations": limit,
                },
            )
            self.assertEqual(result["status"], "max_iterations")
            if limit == 0:
                self.assertEqual(result["n_iterations"], 0)
                self.assertEqual(result["point"][0], 0.8)
                continue
            step = result["history"][0]["moving_asymptotes"]
            assert step is not None and step["rho"] is not None
            self.assertGreater(step["inner_iterations"], 0)
            self.assertEqual(step["rho"].shape, (step["inner_iterations"] + 1, 2))
            self.assertGreater(step["rho"][-1, 0], step["rho"][0, 0])
            self.assertLess(step["objective_change"], 0)
            self.assertTrue(step["feasible"])
            self.assertIs(step["monotonicity_verified"], False)
