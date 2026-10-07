"""Test bounded polynomial and Gaussian process calculations.

Small formula-based bases and paired prediction runs check mathematical equivalence under memory
limits.
Oversized requests must fail before allocating the corresponding arrays.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from unittest import TestCase

import numpy as np

from designopt.surrogate.models import (
    GaussianProcessSurrogate,
    PolynomialSurrogate,
    polynomial_exponents,
    polynomial_features,
)


class PolynomialResourceLimitTests(TestCase):
    """Verify output-proportional basis generation and bounded feature tiles."""

    def test_constant_and_linear_bases_preserve_affine_column_meaning(self) -> None:
        """Low-degree bases evaluate the manually calculated affine response.

        Constant and coordinate columns define model coefficient meaning.
        Their resource limits still apply before allocation.
        """
        sample = np.array([[2.0, 3.0, 4.0]])
        constant = polynomial_features(sample, polynomial_exponents(3, 0))
        linear = polynomial_features(sample, polynomial_exponents(3, 1))
        np.testing.assert_allclose(constant @ np.array([[5.0]]), [[5.0]], atol=1e-12)
        np.testing.assert_allclose(
            linear @ np.array([[1.0], [2.0], [3.0], [4.0]]), [[30.0]], atol=1e-12
        )
        with self.assertRaisesRegex(ValueError, "maximum_bytes"):
            polynomial_exponents(3, 0, maximum_bytes=23)
        with self.assertRaisesRegex(ValueError, "maximum_bytes"):
            polynomial_exponents(3, 1, maximum_bytes=95)
        with self.assertRaisesRegex(ValueError, "maximum_terms"):
            polynomial_exponents(3, 1, maximum_terms=3)

    def test_high_dimension_linear_model_predicts_an_affine_coordinate_response(self) -> None:
        """A broad coordinate vector retains first and last coordinate meaning.

        Only two coordinates vary in this analytic response fixture.
        The remaining coordinates stay zero, so the query has a determined affine response.
        """
        designs = np.zeros((3, 600))
        designs[1, 0] = 1.0
        designs[2, -1] = 1.0
        model = PolynomialSurrogate(degree=1).fit(designs, np.array([1.0, 3.0, 4.0]))
        query = np.zeros((1, 600))
        query[0, 0] = 2.0
        query[0, -1] = 3.0
        np.testing.assert_allclose(model.predict(query).mean, [[14.0]], atol=1e-10)

    def test_direct_compositions_preserve_public_basis_order(self) -> None:
        """A small manually calculated basis keeps its total-degree grouping.

        Total degree is the sum of a monomial's powers.
        A monomial multiplies coordinates raised to integer powers.
        """

        np.testing.assert_array_equal(
            polynomial_exponents(2, 2),
            [[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]],
        )

    def test_high_dimension_basis_covers_monomials_with_bounded_total_degree(self) -> None:
        """Verify a 20-dimensional cubic basis returns its 1771 retained terms."""

        exponents = polynomial_exponents(20, 3)

        self.assertEqual(exponents.shape, (1771, 20))
        self.assertTrue(np.all(np.sum(exponents, axis=1) <= 3))

    def test_exponent_and_feature_limits_fail_before_large_materialization(self) -> None:
        """Term-count and result-byte estimates reject over-budget requests."""

        with self.assertRaisesRegex(ValueError, "maximum_terms"):
            polynomial_exponents(20, 3, maximum_terms=1_000)
        with self.assertRaisesRegex(ValueError, "maximum_bytes"):
            polynomial_exponents(100, 1, maximum_bytes=80_799)

        samples = np.ones((10, 3))
        exponents = polynomial_exponents(3, 3)
        with self.assertRaisesRegex(ValueError, "maximum_matrix_bytes"):
            polynomial_features(samples, exponents, maximum_matrix_bytes=1_599)
        with self.assertRaisesRegex(ValueError, "working_memory_bytes"):
            polynomial_features(samples, exponents, working_memory_bytes=7)

    def test_small_working_memory_matches_dense_feature_reference(self) -> None:
        """A small public work budget preserves monomial feature values.

        A monomial multiplies coordinates raised to nonnegative integer powers.
        """

        samples = np.linspace(-1.5, 2.0, 95).reshape(19, 5)
        exponents = polynomial_exponents(5, 3)
        expected = polynomial_features(samples, exponents, working_memory_bytes=1024**2)
        actual = polynomial_features(samples, exponents, working_memory_bytes=8 * 12)

        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_small_working_memory_preserves_calculated_monomial_values(self) -> None:
        """Return the hand-calculated quadratic features with a one-value work budget.

        Each monomial multiplies coordinates raised to its supplied integer powers.
        """

        actual = polynomial_features(
            np.array([[2.0, 3.0], [-1.0, 4.0]]),
            np.array([[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]]),
            working_memory_bytes=8,
        )

        np.testing.assert_allclose(
            actual,
            [[1.0, 2.0, 3.0, 4.0, 6.0, 9.0], [1.0, -1.0, 4.0, 1.0, -4.0, 16.0]],
            rtol=1e-12,
            atol=1e-12,
        )

    def test_polynomial_model_threads_explicit_work_limits(self) -> None:
        """Model fit uses its configured term cap before feature construction."""

        with self.assertRaisesRegex(ValueError, "feature_working_memory_bytes"):
            PolynomialSurrogate(feature_working_memory_bytes=7)
        model = PolynomialSurrogate(degree=3, maximum_terms=1_000)
        with self.assertRaisesRegex(ValueError, "maximum_terms"):
            model.fit(np.zeros((2, 20)), np.zeros(2))


class GaussianProcessResourceLimitTests(TestCase):
    """Verify two-dimensional kernels, chunk equivalence, and covariance caps.

    Kernels calculate covariance or similarity between designs.
    """

    @staticmethod
    def _training_data() -> tuple[np.ndarray, np.ndarray]:
        """Return deterministic (reproducible for the same inputs) multi-dimensional, multi-output
        Gaussian process (GP) data.
        """

        samples = np.linspace(-1.0, 1.0, 36).reshape(12, 3)
        measures = np.column_stack(
            (
                np.sin(samples[:, 0]) + samples[:, 1],
                samples[:, 0] * samples[:, 2],
            )
        )
        return samples, measures

    def test_native_kernels_fit_and_predict_training_observations(self) -> None:
        """Every public built-in-kernel option produces finite interpolating predictions.

        A kernel calculates covariance or similarity between designs.
        """

        training, measures = self._training_data()
        for kernel_name in (
            "squared_exponential",
            "exponential",
            "matern32",
            "matern52",
            "rational_quadratic",
        ):
            model = GaussianProcessSurrogate(
                kernel=kernel_name,  # type: ignore[arg-type]
                optimize_hyperparameters=False,
                noise=1e-10,
            ).fit(training, measures)
            prediction = model.predict(training)
            self.assertTrue(np.all(np.isfinite(prediction.mean)))
            np.testing.assert_allclose(prediction.mean, measures, rtol=1e-5, atol=1e-5)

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
        actual = chunked.predict(query)

        np.testing.assert_allclose(actual.mean, expected.mean, rtol=2e-14, atol=2e-14)
        np.testing.assert_allclose(
            actual.standard_deviation,
            expected.standard_deviation,
            rtol=2e-14,
            atol=2e-14,
        )

    def test_constant_response_preserves_mean_outside_training_range(self) -> None:
        """Predict a constant mean and finite uncertainty inside and outside the training range.

        Response centering leaves zero residuals, so the predicted mean stays constant.
        """

        model = GaussianProcessSurrogate(optimize_hyperparameters=False).fit(
            np.array([[-1.0], [0.0], [1.0]]),
            np.array([5.0, 5.0, 5.0]),
        )
        prediction = model.predict(np.array([[-2.0], [-0.5], [2.0]]))

        np.testing.assert_allclose(prediction.mean, np.full((3, 1), 5.0), rtol=1e-12, atol=1e-12)
        self.assertIsNotNone(prediction.standard_deviation)
        self.assertTrue(np.all(np.isfinite(prediction.standard_deviation)))
        self.assertTrue(np.all(prediction.standard_deviation >= 0.0))

    def test_callable_prediction_chunks_cross_and_self_covariance(self) -> None:
        """Callable kernels receive bounded cross and diagonal blocks.

        Kernels calculate covariance or similarity between designs.
        """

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
        with self.assertRaisesRegex(ValueError, "maximum_covariance_matrix_bytes"):
            GaussianProcessSurrogate(
                optimize_hyperparameters=False,
                maximum_covariance_matrix_bytes=1_151,
            ).fit(training, measures)

        model = GaussianProcessSurrogate(
            optimize_hyperparameters=False,
            prediction_working_memory_bytes=8,
        ).fit(training, measures)
        with self.assertRaisesRegex(ValueError, "prediction_working_memory_bytes"):
            model.predict(np.zeros((1, 3)))

    def test_work_budgets_reject_boolean_and_sub_float_values(self) -> None:
        """Resource limits are explicit positive byte and count budgets."""

        with self.assertRaisesRegex(ValueError, "maximum_covariance_matrix_bytes"):
            GaussianProcessSurrogate(maximum_covariance_matrix_bytes=True)
        with self.assertRaisesRegex(ValueError, "prediction_working_memory_bytes"):
            GaussianProcessSurrogate(prediction_working_memory_bytes=7)
