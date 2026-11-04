"""Protect native measure weighting and finite solver-data semantics at the Python boundary."""

import unittest

import numpy as np

from designopt_rust import DesignBox, box_measure_minimum_length, box_measure_volume, finite_solver_residuals


class NativeMeasurePolicyBehavior(unittest.TestCase):
    """Keep weighted geometry and raw rejection evidence distinct."""

    def test_weighted_policies_use_native_axis_rules_and_fraction_domains(self) -> None:
        """Volume uses exponents; minimum length uses divisors and ignores the fraction."""
        bounds = DesignBox([0.0, 0.0], [4.0, 9.0])
        self.assertEqual(box_measure_volume(bounds, 0.5, weights=[0.5, 1.0]), 9.0)
        self.assertEqual(box_measure_minimum_length(bounds, float("nan"), weights=[0.5, 1.0]), 8.0)
        self.assertEqual(box_measure_minimum_length(bounds, float("inf")), 4.0)
        with self.assertRaises(ValueError):
            box_measure_volume(bounds, float("nan"))
        with self.assertRaises(TypeError):
            box_measure_minimum_length(bounds, True)
        with self.assertRaises(ValueError):
            box_measure_volume(DesignBox([0.0], [0.0]), weights=-1.0)

    def test_solver_residual_conversion_preserves_raw_inputs_and_validates_empty_groups(self) -> None:
        """Finite placeholders use signed unit values before weights while raw infinity remains available."""
        raw = np.array([[-np.inf, np.inf, -0.5]])
        converted = finite_solver_residuals(raw, [2.0, 0.25, 4.0])
        np.testing.assert_array_equal(converted, [[-2.0, 0.25, -2.0]])
        self.assertTrue(np.isneginf(raw[0, 0]))
        self.assertTrue(np.isposinf(raw[0, 1]))
        self.assertEqual(finite_solver_residuals(np.empty((2, 0))).shape, (2, 0))
        with self.assertRaises(ValueError):
            finite_solver_residuals(np.empty((2, 0)), -1.0)


if __name__ == "__main__":
    unittest.main()
