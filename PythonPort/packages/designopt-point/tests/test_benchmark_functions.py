"""Check benchmark batches against known minima and independent reference values.
Vectorized evaluation processes several design rows in one call.

Distinct sample rows check batch evaluation. Shifted minima distinguish an optimum from an arbitrary
zero design.
Configurable benchmarks reject missing parameters when their reference defaults do not apply.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import numpy as np

import designopt.point.benchmarks as functions


class BenchmarkFunctionTests(unittest.TestCase):
    """Check benchmark minima and independent nonzero reference values."""

    def test_zero_minima(self) -> None:
        """Benchmarks distinguish their zero minimum from a nonzero design."""

        for benchmark, expected in (
            (functions.sphere, 1.0),
            (functions.ackley, 2.6375310921080466),
            (functions.rastrigin, 1.0),
            (functions.griewank, 0.4599476941318603),
            (functions.matyas, 0.26),
            (functions.three_hump_camel, 1.1166666666666667),
            (functions.bohachevsky_1, 1.6),
            (functions.bohachevsky_2, 1.6),
            (functions.bohachevsky_3, 1.6),
        ):
            with self.subTest(function=benchmark.__name__):
                self.assertAlmostEqual(float(benchmark(np.zeros((1, 2)))[0]), 0.0, places=7)
                np.testing.assert_allclose(benchmark([[1.0, 0.0]]), [expected], atol=1e-10)
        for benchmark, expected in (
            (functions.bohachevsky_1, 0.7590277777777777),
            (functions.bohachevsky_2, 0.3590277777777778),
            (functions.bohachevsky_3, 0.6590277777777778),
        ):
            with self.subTest(function=benchmark.__name__, fixture="coupled-cosines"):
                np.testing.assert_allclose(
                    benchmark([[1.0 / 6.0, 1.0 / 8.0]]), [expected], atol=1e-10
                )

    def test_shifted_known_minima(self) -> None:
        self.assertAlmostEqual(float(functions.rosenbrock(np.ones((1, 4)))[0]), 0.0)
        self.assertAlmostEqual(float(functions.beale(np.array([[3.0, 0.5]]))[0]), 0.0)
        self.assertAlmostEqual(float(functions.booth(np.array([[1.0, 3.0]]))[0]), 0.0)
        self.assertAlmostEqual(float(functions.easom(np.array([[np.pi, np.pi]]))[0]), -1.0)

    def test_vectorized_shape(self) -> None:
        """Zakharov evaluates distinct rows independently in a batch."""

        points = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, -1.0, 0.0]]
        )
        np.testing.assert_allclose(functions.zakharov(points), [0.0, 1.3125, 3.0, 8.3125, 2.3125])

    def test_multimodal_benchmarks_have_analytic_reference_values(self) -> None:
        """Check analytic minima and manually reduced reciprocal and exponential sums."""

        np.testing.assert_allclose(functions.colville(np.ones((2, 4))), 0.0)
        # At the first De Jong grid center, the first reciprocal term is one.
        # Every other center is at least 16 units away. Their combined contribution is
        # less than 24/16**6. These bounds give the interval below without summing all terms.
        dejong_center = float(functions.dejong5(np.array([[-32.0, -32.0]]))[0])
        self.assertGreater(dejong_center, 0.99800)
        self.assertLess(dejong_center, 0.99801)
        self.assertAlmostEqual(float(functions.peaks(np.zeros((1, 2)))[0]), 8 / (3 * np.e))
        np.testing.assert_allclose(
            functions.perm0db(np.array([[1.0, 0.5, 1.0 / 3.0]])),
            0.0,
            atol=1e-24,
        )
        np.testing.assert_allclose(functions.permdb(np.array([[1.0, 2.0, 3.0]])), 0.0)
        np.testing.assert_allclose(functions.power_sum(np.array([[1.0, 2.0, 2.0, 3.0]])), 0.0)

        shekel_point = np.array([[4.0, 4.0, 4.0, 4.0]])
        # The five squared-distance-plus-offset denominators are 0.1, 36.2, 64.2,
        # 16.4 and 20.4. Their negative reciprocal sum gives this manual result.
        expected_shekel = -10.153195850979
        np.testing.assert_allclose(functions.shekel(shekel_point), expected_shekel, atol=1e-10)

        # At (3,5), squared distances are 0, 13, 17, 5 and 32.
        # Cosines are respectively +1, -1, -1, -1 and +1. Coefficients are 1, 2, 5, 2 and 3.
        np.testing.assert_allclose(
            functions.langermann(np.array([[3.0, 5.0]])),
            0.53865490159455,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_hartmann_wells_are_bounded_and_deeper_than_domain_corners(self) -> None:
        """Positive exponential weights bound well depths independently of stored output goldens."""

        # Every unnormalized term lies between zero and its positive coefficient.
        # The coefficients total 8.4, so the negative sum lies in [-8.4, 0].
        for benchmark, center in (
            (functions.hartman3, [0.114614, 0.555649, 0.852547]),
            (functions.hartman6, [0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573]),
        ):
            with self.subTest(function=benchmark.__name__):
                points = np.vstack((center, np.zeros(len(center)), np.ones(len(center))))
                actual = benchmark(points)
                self.assertTrue(np.all(actual >= -8.4 - 1e-12))
                self.assertTrue(np.all(actual < 0.0))
                self.assertLess(actual[0], min(actual[1], actual[2]))
                np.testing.assert_allclose(benchmark(points[::-1]), actual[::-1], atol=1e-12)

    def test_normalized_hartmann_four_converges_to_its_shift_far_from_all_wells(self) -> None:
        """Exponential terms decay to zero, leaving the analytic normalization shift."""

        # The published normalized form is (1.1 - sum of well terms)/0.839:
        # https://www.sfu.ca/~ssurjano/hart4.html.
        np.testing.assert_allclose(
            functions.hartman4(np.full((1, 4), 100.0)), [1.1 / 0.839], atol=1e-12
        )
        near = functions.hartman4([[0.1873, 0.1906, 0.5566, 0.2647]])
        self.assertLess(near[0], 0.0)

    def test_configurable_benchmarks_require_parameters_and_valid_dimensions(self) -> None:
        """If dimensions or peak count need custom parameters, require explicit data."""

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
