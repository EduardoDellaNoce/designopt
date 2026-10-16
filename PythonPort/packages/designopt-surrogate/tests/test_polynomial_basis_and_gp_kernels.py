"""Test polynomial bases and Gaussian process kernels against hand-calculated values.

Small formula-based bases check monomial order, values, and the term budget.
Kernel fixtures check interpolation and analytic far-field predictions.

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


class PolynomialBasisTests(TestCase):
    """Verify basis enumeration, monomial values, and the term budget."""

    def test_constant_and_linear_bases_preserve_affine_column_meaning(self) -> None:
        """Low-degree bases evaluate the manually calculated affine response.

        Constant and coordinate columns define model coefficient meaning.
        """
        sample = np.array([[2.0, 3.0, 4.0]])
        constant = polynomial_features(sample, polynomial_exponents(3, 0))
        linear = polynomial_features(sample, polynomial_exponents(3, 1))
        np.testing.assert_allclose(constant @ np.array([[5.0]]), [[5.0]], atol=1e-12)
        np.testing.assert_allclose(
            linear @ np.array([[1.0], [2.0], [3.0], [4.0]]), [[30.0]], atol=1e-12
        )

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

    def test_term_budget_rejects_a_larger_basis_before_enumeration(self) -> None:
        """A basis of comb(n + p, p) terms passes only within its enumeration budget."""

        # comb(3 + 1, 1) = 4 linear terms in three dimensions.
        self.assertEqual(polynomial_exponents(3, 1, maximum_terms=4).shape, (4, 3))
        with self.assertRaisesRegex(ValueError, "maximum_terms"):
            polynomial_exponents(3, 1, maximum_terms=3)
        # comb(20 + 3, 3) = 1771 cubic terms in twenty dimensions.
        with self.assertRaisesRegex(ValueError, "maximum_terms"):
            polynomial_exponents(20, 3, maximum_terms=1_000)

    def test_polynomial_model_applies_its_term_budget_before_fitting(self) -> None:
        """Model fit uses its configured term budget before feature construction."""

        model = PolynomialSurrogate(degree=3, maximum_terms=1_000)
        with self.assertRaisesRegex(ValueError, "maximum_terms"):
            model.fit(np.zeros((2, 20)), np.zeros(2))

    def test_features_spanning_several_tiles_match_the_monomial_definition(self) -> None:
        """A 1771-term basis spans several feature tiles and keeps every monomial value.

        Each feature is the product of the coordinates raised to the exponent row.
        """

        samples = np.linspace(-1.5, 2.0, 60).reshape(3, 20)
        exponents = polynomial_exponents(20, 3)
        expected = np.prod(samples[:, None, :] ** exponents[None, :, :], axis=2)

        np.testing.assert_allclose(
            polynomial_features(samples, exponents), expected, rtol=1e-12, atol=1e-12
        )

    def test_features_preserve_calculated_monomial_values(self) -> None:
        """Return the hand-calculated quadratic features of two designs.

        Each monomial multiplies coordinates raised to its supplied integer powers.
        """

        actual = polynomial_features(
            np.array([[2.0, 3.0], [-1.0, 4.0]]),
            np.array([[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]]),
        )

        np.testing.assert_allclose(
            actual,
            [[1.0, 2.0, 3.0, 4.0, 6.0, 9.0], [1.0, -1.0, 4.0, 1.0, -4.0, 16.0]],
            rtol=1e-12,
            atol=1e-12,
        )


class GaussianProcessKernelTests(TestCase):
    """Verify built-in kernel interpolation and callable-kernel prior variance.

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

    def test_optimization_rejects_discrete_choice_names(self) -> None:
        """Likelihood optimization changes only length scales and noise.

        The names ``basisfunction`` and ``kernelfunction`` select discrete families,
        so the option rejects them instead of accepting a request that optimizes nothing.
        """
        for value in ("basisfunction", "KernelFunction", ("noise", "basis_function")):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "optimize_hyperparameters"),
            ):
                GaussianProcessSurrogate(optimize_hyperparameters=value)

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

    def test_callable_kernel_returns_its_prior_variance_far_from_training(self) -> None:
        """Far from the data, the posterior returns the callable kernel's prior.

        The kernel 2.5 * exp(-d**2 / 2) has prior variance 2.5. At distance 1000 the
        cross-covariance underflows to zero, so the zero-basis mean is 0, the latent
        deviation is sqrt(2.5), and the response deviation adds noise 0.1.
        """

        def kernel(left: np.ndarray, right: np.ndarray, scale: np.ndarray) -> np.ndarray:
            squared = np.sum(((left[:, None, :] - right[None, :, :]) / scale) ** 2, axis=2)
            return 2.5 * np.exp(-0.5 * squared)

        model = GaussianProcessSurrogate(
            kernel=kernel,
            basis="zero",
            standardize=False,
            noise=0.1,
            length_scale=1.0,
            optimize_hyperparameters=False,
        ).fit(np.array([[0.0], [1.0]]), np.array([[1.0], [2.0]]))
        query = np.array([[1000.0], [-1000.0]])
        latent = model.predict(query, uncertainty_kind="latent")
        response = model.predict(query, uncertainty_kind="response")

        np.testing.assert_allclose(latent.mean, [[0.0], [0.0]], atol=1e-12)
        np.testing.assert_allclose(latent.standard_deviation, np.sqrt([[2.5], [2.5]]), rtol=1e-12)
        np.testing.assert_allclose(response.standard_deviation, np.sqrt([[2.6], [2.6]]), rtol=1e-12)
