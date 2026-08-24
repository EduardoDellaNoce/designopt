"""Regression tests for bounded polynomial and Gaussian-process calculations.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from itertools import combinations, product
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist as scipy_cdist

from designopt.surrogate.models import (
    GaussianProcessSurrogate,
    PolynomialSurrogate,
    polynomial_exponents,
    polynomial_features,
)


class PolynomialPerformanceLimitTests(TestCase):
    """Verify output-proportional basis generation and bounded feature tiles."""

    def test_direct_compositions_preserve_legacy_order(self) -> None:
        """Direct weak compositions exactly match the former graded ordering."""

        for dimensions in range(1, 6):
            for degree in range(5):
                legacy = sorted(
                    (
                        entry
                        for entry in product(range(degree + 1), repeat=dimensions)
                        if sum(entry) <= degree
                    ),
                    key=lambda entry: (sum(entry), tuple(reversed(entry))),
                )
                np.testing.assert_array_equal(
                    polynomial_exponents(dimensions, degree),
                    np.asarray(legacy, dtype=np.int64),
                )

    def test_high_dimension_basis_does_not_visit_cartesian_grid(self) -> None:
        """A 20-D cubic basis produces only its 1771 retained terms."""

        with patch(
            "designopt.surrogate.polynomial_models.combinations",
            wraps=combinations,
        ) as composition_generator:
            exponents = polynomial_exponents(20, 3)

        self.assertEqual(composition_generator.call_count, 3)
        self.assertEqual(exponents.shape, (1771, 20))
        self.assertTrue(np.all(np.sum(exponents, axis=1) <= 3))

    def test_exponent_and_feature_limits_fail_before_large_materialization(self) -> None:
        """Term-count and result-byte estimates reject over-budget requests."""

        with self.assertRaisesRegex(ValueError, "1771 terms"):
            polynomial_exponents(20, 3, maximum_terms=1_000)
        with self.assertRaisesRegex(ValueError, "80800 bytes"):
            polynomial_exponents(100, 1, maximum_bytes=80_799)

        samples = np.ones((10, 3))
        exponents = polynomial_exponents(3, 3)
        with self.assertRaisesRegex(ValueError, "1600 bytes"):
            polynomial_features(samples, exponents, maximum_matrix_bytes=1_599)
        with self.assertRaisesRegex(ValueError, "at least one float64"):
            polynomial_features(samples, exponents, working_memory_bytes=7)

    def test_tiled_features_match_dense_reference_with_bounded_power_operands(self) -> None:
        """Monomial tiles retain exact values without a sample-term-dimension tensor."""

        samples = np.linspace(-1.5, 2.0, 95).reshape(19, 5)
        exponents = polynomial_exponents(5, 3)
        expected = np.prod(samples[:, None, :] ** exponents[None, :, :], axis=2)
        actual_power = np.power
        broadcast_sizes: list[int] = []

        def recording_power(left: np.ndarray, right: np.ndarray) -> np.ndarray:
            broadcast_sizes.append(int(np.prod(np.broadcast_shapes(left.shape, right.shape))))
            return actual_power(left, right)

        with patch("designopt.surrogate.polynomial_models.np.power", side_effect=recording_power):
            actual = polynomial_features(samples, exponents, working_memory_bytes=8 * 12)

        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)
        self.assertLessEqual(max(broadcast_sizes), 12)

    def test_polynomial_model_threads_explicit_work_limits(self) -> None:
        """Model fit uses its configured term cap before feature construction."""

        with self.assertRaisesRegex(ValueError, "at least one float64"):
            PolynomialSurrogate(feature_working_memory_bytes=7)
        model = PolynomialSurrogate(degree=3, maximum_terms=1_000)
        with self.assertRaisesRegex(ValueError, "1771 terms"):
            model.fit(np.zeros((2, 20)), np.zeros(2))


class GaussianProcessPerformanceLimitTests(TestCase):
    """Verify two-dimensional kernels, chunk equivalence, and covariance caps."""

    @staticmethod
    def _training_data() -> tuple[np.ndarray, np.ndarray]:
        """Return deterministic multi-dimensional, multi-output GP data."""

        samples = np.linspace(-1.0, 1.0, 36).reshape(12, 3)
        measures = np.column_stack(
            (
                np.sin(samples[:, 0]) + samples[:, 1],
                samples[:, 0] * samples[:, 2],
            )
        )
        return samples, measures

    def test_native_kernels_match_dense_broadcast_reference(self) -> None:
        """Every native kernel retains its former covariance values via cdist."""

        left = np.array([[-1.0, 0.5], [0.25, 1.5], [2.0, -0.75]])
        right = np.array([[0.0, 0.0], [1.0, -1.0]])
        length = np.array([0.75, 1.25])
        scaled = (left[:, None, :] - right[None, :, :]) / length
        squared = np.sum(scaled**2, axis=2)
        distance = np.sqrt(squared)
        references = {
            "squared_exponential": np.exp(-0.5 * squared),
            "exponential": np.exp(-distance),
            "matern32": (1.0 + np.sqrt(3.0) * distance) * np.exp(-np.sqrt(3.0) * distance),
            "matern52": (1.0 + np.sqrt(5.0) * distance + 5.0 * squared / 3.0)
            * np.exp(-np.sqrt(5.0) * distance),
            "rational_quadratic": (1.0 + squared / 2.0) ** -1.0,
        }

        for kernel_name, expected in references.items():
            model = GaussianProcessSurrogate(
                kernel=kernel_name,  # type: ignore[arg-type]
                optimize_hyperparameters=False,
            )
            actual = model._kernel_matrix(left, right, length)
            np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=2e-15)

    def test_native_prediction_chunks_cross_covariance_exactly(self) -> None:
        """A small memory budget bounds cdist rows without changing predictions."""

        training, measures = self._training_data()
        query = np.linspace(-1.5, 1.5, 225).reshape(75, 3)
        reference = GaussianProcessSurrogate(
            length_scale=[0.8, 1.1, 1.4],
            optimize_hyperparameters=False,
            prediction_working_memory_bytes=1024**2,
        ).fit(training, measures)
        chunked = GaussianProcessSurrogate(
            length_scale=[0.8, 1.1, 1.4],
            optimize_hyperparameters=False,
            prediction_working_memory_bytes=8 * 2 * training.shape[0] * 3,
        ).fit(training, measures)
        expected = reference.predict(query)
        left_rows: list[int] = []

        def recording_cdist(left: np.ndarray, right: np.ndarray, **options: object) -> np.ndarray:
            left_rows.append(left.shape[0])
            return scipy_cdist(left, right, **options)

        with patch("designopt.surrogate.gaussian_process.cdist", side_effect=recording_cdist):
            actual = chunked.predict(query)

        np.testing.assert_allclose(actual.mean, expected.mean, rtol=2e-14, atol=2e-14)
        np.testing.assert_allclose(
            actual.standard_deviation,
            expected.standard_deviation,
            rtol=2e-14,
            atol=2e-14,
        )
        self.assertLessEqual(max(left_rows), 3)

    def test_callable_prediction_chunks_cross_and_self_covariance(self) -> None:
        """Callable kernels receive bounded cross and diagonal blocks."""

        training, measures = self._training_data()
        query = np.linspace(-1.5, 1.5, 180).reshape(60, 3)
        calls: list[tuple[int, int]] = []

        def kernel(left: np.ndarray, right: np.ndarray, scale: np.ndarray) -> np.ndarray:
            calls.append((left.shape[0], right.shape[0]))
            squared = np.sum(((left[:, None, :] - right[None, :, :]) / scale) ** 2, axis=2)
            return 2.5 * np.exp(-0.5 * squared)

        reference = GaussianProcessSurrogate(
            kernel=kernel,
            length_scale=[0.8, 1.1, 1.4],
            optimize_hyperparameters=False,
            prediction_working_memory_bytes=1024**2,
        ).fit(training, measures)
        chunked = GaussianProcessSurrogate(
            kernel=kernel,
            length_scale=[0.8, 1.1, 1.4],
            optimize_hyperparameters=False,
            prediction_working_memory_bytes=8 * 100,
        ).fit(training, measures)
        expected = reference.predict(query)
        calls.clear()
        actual = chunked.predict(query)

        np.testing.assert_allclose(actual.mean, expected.mean, rtol=2e-14, atol=2e-14)
        np.testing.assert_allclose(
            actual.standard_deviation,
            expected.standard_deviation,
            rtol=2e-14,
            atol=2e-14,
        )
        cross_calls = [left for left, right in calls if right == training.shape[0]]
        diagonal_calls = [left for left, right in calls if left == right]
        self.assertTrue(cross_calls)
        self.assertTrue(diagonal_calls)
        self.assertLessEqual(max(cross_calls), 3)
        self.assertLessEqual(max(diagonal_calls), 3)

    def test_training_covariance_and_prediction_budgets_fail_preallocation(self) -> None:
        """Oversized training matrices and unusable prediction blocks fail clearly."""

        training, measures = self._training_data()
        with self.assertRaisesRegex(ValueError, "1152 bytes"):
            GaussianProcessSurrogate(
                optimize_hyperparameters=False,
                maximum_covariance_matrix_bytes=1_151,
            ).fit(training, measures)

        model = GaussianProcessSurrogate(
            optimize_hyperparameters=False,
            prediction_working_memory_bytes=8,
        ).fit(training, measures)
        with self.assertRaisesRegex(ValueError, "too small for one query"):
            model.predict(np.zeros((1, 3)))

    def test_work_budgets_reject_boolean_and_sub_float_values(self) -> None:
        """Resource limits are explicit positive byte and count budgets."""

        with self.assertRaisesRegex(ValueError, "maximum_covariance_matrix_bytes"):
            GaussianProcessSurrogate(maximum_covariance_matrix_bytes=True)
        with self.assertRaisesRegex(ValueError, "at least one float64"):
            GaussianProcessSurrogate(prediction_working_memory_bytes=7)
