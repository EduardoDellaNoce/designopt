"""Check numerical recovery of affine (linear terms plus a constant) and quadratic callback
coefficients.

Analytic polynomials provide known constants, linear terms, and symmetric cross terms.
Separate adapters identify objective and constraint evaluations.
Retained coefficient and evaluation arrays must remain independent of caller storage.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from collections.abc import Callable

import numpy as np
from numpy.testing import assert_allclose

from designopt.point.coefficients import (
    CoefficientProbeOptions,
    FunctionEvaluation,
    extract_affine_coefficients,
    extract_program_coefficients,
    extract_quadratic_coefficients,
)


class CoefficientTests(unittest.TestCase):
    """Exercise exact affine (linear terms plus a constant) and symmetric quadratic recovery."""

    def test_affine_multioutput(self) -> None:
        def function(points: np.ndarray) -> np.ndarray:
            return points @ np.array([[2.0, -1.0], [3.0, 4.0]]) + [5.0, 6.0]

        coefficients = extract_affine_coefficients(function, 2)
        assert_allclose(coefficients.linear, [[2.0, 3.0], [-1.0, 4.0]])
        assert_allclose(coefficients.constant, [5.0, 6.0])

    def test_affine_recovery_with_129_variables(self) -> None:
        slopes = 0.5 * np.arange(1.0, 130.0) - 30.0

        def function(points: np.ndarray) -> np.ndarray:
            return points @ slopes + 7.25

        coefficients = extract_affine_coefficients(function, 129)
        # Each unit probe differs from the origin probe by one slope; rounding stays near 1e-14.
        assert_allclose(coefficients.linear, [slopes], rtol=0.0, atol=1e-12)
        assert_allclose(coefficients.constant, [7.25], rtol=0.0, atol=1e-12)

    def test_quadratic_cross_terms(self) -> None:
        matrix = np.array([[2.0, 0.75], [0.75, -1.0]])

        def function(points: np.ndarray) -> np.ndarray:
            return np.einsum("ni,ij,nj->n", points, matrix, points) + points @ [3.0, 4.0] + 5.0

        coefficients = extract_quadratic_coefficients(function, 2)
        assert_allclose(coefficients.quadratic[0], matrix)
        assert_allclose(coefficients.linear[0], [3.0, 4.0])
        assert_allclose(coefficients.constant, [5.0])

    def test_one_point_probe_batch_reads_a_vector_as_one_output_row(self) -> None:
        def function(points: np.ndarray) -> np.ndarray:
            values = points @ np.array([[2.0, -1.0], [3.0, 4.0]]) + [5.0, 6.0]
            return values[0] if points.shape[0] == 1 else values

        coefficients = extract_affine_coefficients(
            function, 2, probe_options=CoefficientProbeOptions(batch_size=1)
        )
        # Unit probes about the origin difference exact affine values; rounding stays near 1e-15.
        assert_allclose(coefficients.linear, [[2.0, 3.0], [-1.0, 4.0]], rtol=0.0, atol=1e-12)
        assert_allclose(coefficients.constant, [5.0, 6.0], rtol=0.0, atol=1e-12)

    def test_empty_vector_output_is_a_group_without_columns(self) -> None:
        coefficients = extract_affine_coefficients(lambda points: [], 3)
        assert not isinstance(coefficients, tuple)
        self.assertEqual(coefficients.linear.shape, (0, 3))
        self.assertEqual(coefficients.constant.shape, (0,))

    def test_empty_function_returns_typed_empty_coefficients(self) -> None:
        """Absent coefficient callbacks produce empty typed records."""

        affine = extract_affine_coefficients(None, 3)
        quadratic = extract_quadratic_coefficients([], 3)
        assert not isinstance(affine, tuple)
        assert not isinstance(quadratic, tuple)
        self.assertEqual(affine.linear.shape, (0, 3))
        self.assertEqual(affine.constant.shape, (0,))
        self.assertEqual(quadratic.quadratic.shape, (0, 3, 3))
        self.assertEqual(quadratic.linear.shape, (0, 3))
        self.assertEqual(quadratic.constant.shape, (0,))

    def test_standard_form_program_extraction_and_validation(self) -> None:
        """Numeric callbacks yield coefficients in the standard quadratic-program form."""

        coefficients = extract_program_coefficients(
            lambda points: points[:, 0] ** 2 + points[:, 0] * points[:, 1] + 3.0,
            lambda points: np.column_stack((points[:, 0] - 2.0, -points[:, 1] - 1.0)),
            [lambda points: points[:, 0] + points[:, 1] - 4.0],
            2,
            programming="quadratic",
        )
        assert coefficients.quadratic is not None
        assert_allclose(coefficients.quadratic, [[2.0, 1.0], [1.0, 0.0]])
        assert_allclose(coefficients.linear, [0.0, 0.0])
        self.assertAlmostEqual(coefficients.constant, 3.0, delta=1e-12)
        assert_allclose(coefficients.inequality, [[1.0, 0.0], [0.0, -1.0]])
        assert_allclose(coefficients.inequality_bound, [2.0, 1.0])
        assert_allclose(coefficients.equality, [[1.0, 1.0]])
        assert_allclose(coefficients.equality_bound, [4.0])
        with self.assertRaisesRegex(ValueError, "degree"):
            extract_program_coefficients(
                lambda points: points[:, 0] ** 3,
                None,
                None,
                1,
                programming="quadratic",
            )

    def test_evaluation_trace_and_route_specific_adapters_are_retained(self) -> None:
        """Objective and constraint routes retain separate evaluation records.
        Each route also retains its adapter metadata.
        """

        calls: list[str] = []

        def objective_adapter(
            function: Callable[[np.ndarray], object],
            points: np.ndarray,
        ) -> FunctionEvaluation:
            calls.append("objective")
            return FunctionEvaluation(function(points), {"route": "objective"})

        def constraint_adapter(
            function: Callable[[np.ndarray], object],
            points: np.ndarray,
        ) -> FunctionEvaluation:
            calls.append("constraint")
            return FunctionEvaluation(function(points), {"route": "constraint"})

        coefficients = extract_program_coefficients(
            lambda points: points[:, 0] + 2.0,
            lambda points: points[:, 0] - 3.0,
            None,
            1,
            objective_evaluation_adapter=objective_adapter,
            constraint_evaluation_adapter=constraint_adapter,
        )

        assert coefficients.objective_evaluation is not None
        assert coefficients.inequality_evaluation is not None
        self.assertEqual(
            coefficients.objective_evaluation.metadata,
            {"route": "objective"},
        )
        self.assertEqual(
            coefficients.inequality_evaluation.metadata,
            {"route": "constraint"},
        )
        self.assertIn("objective", calls)
        self.assertIn("constraint", calls)
        self.assertFalse(coefficients.linear.flags.writeable)
        self.assertFalse(coefficients.objective_evaluation.points.flags.writeable)


if __name__ == "__main__":
    unittest.main()
