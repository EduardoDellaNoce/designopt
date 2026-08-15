"""Known-minimum smoke tests for vectorized benchmark examples.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import designopt.point.benchmarks as functions


class BenchmarkFunctionTests(unittest.TestCase):
    def test_zero_minima(self) -> None:
        for benchmark in (
            functions.sphere,
            functions.ackley,
            functions.rastrigin,
            functions.griewank,
            functions.matyas,
            functions.three_hump_camel,
            functions.bohachevsky_1,
            functions.bohachevsky_2,
            functions.bohachevsky_3,
        ):
            with self.subTest(function=benchmark.__name__):
                self.assertAlmostEqual(float(benchmark(np.zeros((1, 2)))[0]), 0.0, places=7)

    def test_shifted_known_minima(self) -> None:
        self.assertAlmostEqual(float(functions.rosenbrock(np.ones((1, 4)))[0]), 0.0)
        self.assertAlmostEqual(float(functions.beale(np.array([[3.0, 0.5]]))[0]), 0.0)
        self.assertAlmostEqual(float(functions.booth(np.array([[1.0, 3.0]]))[0]), 0.0)
        self.assertAlmostEqual(float(functions.easom(np.array([[np.pi, np.pi]]))[0]), -1.0)

    def test_vectorized_shape(self) -> None:
        points = np.zeros((5, 3))
        self.assertEqual(functions.zakharov(points).shape, (5,))

    def test_multimodal_benchmarks_have_analytic_reference_values(self) -> None:
        """Compare the remaining analytical benchmarks with reference values."""

        np.testing.assert_allclose(functions.colville(np.ones((2, 4))), 0.0)
        self.assertAlmostEqual(
            float(functions.dejong5(np.array([[-32.0, -32.0]]))[0]),
            0.9980038388186492,
        )
        self.assertAlmostEqual(
            float(functions.hartman3(np.array([[0.114614, 0.555649, 0.852547]]))[0]),
            -3.859956134978058,
            places=12,
        )
        self.assertAlmostEqual(
            float(
                functions.hartman4(
                    np.array([[0.1873, 0.1906, 0.5566, 0.2647]])
                )[0]
            ),
            -3.134353168721455,
            places=12,
        )
        self.assertAlmostEqual(
            float(
                functions.hartman6(
                    np.array([[0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573]])
                )[0]
            ),
            -3.32360201711237,
            places=12,
        )
        self.assertAlmostEqual(float(functions.peaks(np.zeros((1, 2)))[0]), 8 / (3 * np.e))
        np.testing.assert_allclose(
            functions.perm0db(np.array([[1.0, 0.5, 1.0 / 3.0]])),
            0.0,
            atol=1e-24,
        )
        np.testing.assert_allclose(functions.permdb(np.array([[1.0, 2.0, 3.0]])), 0.0)
        np.testing.assert_allclose(functions.power_sum(np.array([[1.0, 2.0, 2.0, 3.0]])), 0.0)

        shekel_point = np.array([[4.0, 4.0, 4.0, 4.0]])
        expected_shekel = 1 / 0.1 + 1 / 36.2 + 1 / 64.2 + 1 / 16.4 + 1 / 20.6
        np.testing.assert_allclose(functions.shekel(shekel_point), expected_shekel)

        canonical_centers = np.array(
            [[3.0, 5.0], [5.0, 2.0], [2.0, 1.0], [1.0, 4.0], [7.0, 9.0]]
        )
        canonical_coefficients = np.array([1.0, 2.0, 5.0, 2.0, 3.0])
        np.testing.assert_allclose(
            functions.langermann(canonical_centers[:1]),
            np.sum(
                np.exp(
                    -np.sum((canonical_centers[:1] - canonical_centers) ** 2, axis=1)
                    / np.pi
                )
                * np.cos(
                    np.pi
                    * np.sum((canonical_centers[:1] - canonical_centers) ** 2, axis=1)
                )
                * canonical_coefficients
            ),
        )

    def test_configurable_benchmarks_require_parameters_and_valid_dimensions(self) -> None:
        """Require explicit data when the canonical defaults do not apply."""

        with self.assertRaisesRegex(ValueError, "coefficients"):
            functions.langermann(np.zeros((1, 2)), number_peaks=3)
        with self.assertRaisesRegex(ValueError, "centers"):
            functions.langermann(
                np.zeros((1, 3)),
                coefficients=np.ones(5),
            )
        with self.assertRaisesRegex(ValueError, "targets"):
            functions.power_sum(np.ones((1, 3)))
        for benchmark, dimension in (
            (functions.colville, 4),
            (functions.hartman3, 3),
            (functions.hartman4, 4),
            (functions.hartman6, 6),
            (functions.shekel, 4),
        ):
            with (
                self.subTest(benchmark=benchmark.__name__),
                self.assertRaisesRegex(ValueError, str(dimension)),
            ):
                benchmark(np.zeros((1, dimension + 1)))


if __name__ == "__main__":
    unittest.main()
