"""Protect native target selection, signed aggregation, and unavailable term evidence."""

import unittest

import numpy as np

from designoptrs import (
    objective_base_terms, scalarize, scalarize_linear, scalarize_quadratic,
    scalarize_worst_case, select_objective_terms,
)
from designoptrs.contracts import ScalarizationOptions


class NativeScalarizationBehavior(unittest.TestCase):
    """Check public numerical outputs independently of binding implementation details."""

    def test_target_precedence_and_signed_weights_match_each_aggregation(self) -> None:
        """Limits replace nominal/raw values, while weights apply before squaring."""
        values = np.array([[4.0, 5.0, -3.0], [1.0, 7.0, -2.0]])
        options: ScalarizationOptions = {"weights": [2.0, -1.0, 1.0], "normalization": [2.0],
            "lower": [2.0, np.nan, np.nan], "upper": [3.0, np.nan, np.nan],
            "nominal": [100.0, 4.0, np.nan]}
        selected = np.array([[1.0, -1.0, -3.0], [1.0, -3.0, -2.0]])
        np.testing.assert_array_equal(select_objective_terms(values, options), selected)
        np.testing.assert_array_equal(scalarize_linear(values, options), [-3.0, -4.0])
        np.testing.assert_array_equal(scalarize_quadratic(values, options), [11.0, 14.0])
        np.testing.assert_array_equal(scalarize_worst_case(values, options), [1.0, 1.0])
        result = scalarize(values, options=options, retain_terms=True)
        np.testing.assert_array_equal(result["values"], [-3.0, -4.0])
        np.testing.assert_array_equal(result["selected_terms"], selected)
        self.assertIsNone(scalarize(values)["selected_terms"])

    def test_target_markers_empty_rows_and_array_ownership_remain_explicit(self) -> None:
        """NaN omits terms; outward infinity selects zero; empty rows retain shape.

        Regression: objective_base_terms returns the former tuple of four matrices instead of the record, or a
        target mask marks an undefined (NaN) target or misses a defined infinite one.
        """
        terms = objective_base_terms([1.0, 2.0], {"upper": [np.inf]})
        raw, nominal, lower, upper = terms["raw"], terms["nominal"], terms["lower"], terms["upper"]
        np.testing.assert_array_equal(raw, [[1.0], [2.0]])
        np.testing.assert_array_equal(terms["has_upper"], [True])
        np.testing.assert_array_equal(terms["has_nominal"], [False])
        np.testing.assert_array_equal(terms["has_lower"], [False])
        self.assertTrue(np.isnan(nominal).all() and np.isnan(lower).all())
        np.testing.assert_array_equal(upper, np.zeros((2, 1)))
        np.testing.assert_array_equal(scalarize_linear([1.0, 2.0], {"upper": [np.inf]}), [0.0, 0.0])
        self.assertEqual(scalarize_linear(np.empty((0, 2))).shape, (0,))
        self.assertFalse(np.shares_memory(raw, upper))
        with self.assertRaises(ValueError):
            scalarize_linear(np.empty((1, 0)))
        with self.assertRaises((ValueError, RuntimeError)):
            scalarize_quadratic([[1e308]])
        with self.assertRaises((TypeError, ValueError)):
            scalarize([[1.0]], retain_terms=1)  # type: ignore[arg-type]  # Test strict Boolean rejection.
        with self.assertRaises(TypeError):
            scalarize_linear([[1.0 + 2.0j]])


if __name__ == "__main__":
    unittest.main()
