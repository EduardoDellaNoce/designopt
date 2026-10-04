"""Test surrogate model families, acquisition functions, metrics, and plots.

Formula-based linear and quadratic responses provide expected predictions.
Built-in and estimator-based models use the same row and output conventions.

Acquisition is a score used to choose the next expensive evaluation.
unittest.TestCase groups tests with optional setUp preparation and tearDown cleanup
before and after each test.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
import warnings

import matplotlib.pyplot as plt
import numpy as np

from designopt.core.geometry import Box
from designopt.surrogate import (
    DirectionalLineOptimizer,
    GaussianProcessSurrogate,
    NonlinearSurrogate,
    PolynomialSurrogate,
    cascade_forward_network_surrogate,
    cross_validate,
    ensemble_tree_surrogate,
    gaussian_misclassification_acquisition,
    gaussian_misclassification_probability,
    gaussian_process_search_surrogate,
    kernel_surrogate,
    neural_network_surrogate,
    plot_cross_validation_predictions,
    plot_data_scatter_full,
    plot_surrogate_sections,
    predict_measures,
    regression_metrics,
    regression_tree_surrogate,
    stepwise_linear_surrogate,
    svm_regression_surrogate,
)
from designopt.surrogate.models import (
    LinearSurrogate,
    Prediction,
    SurrogateModel,
    polynomial_exponents,
)


class SurrogateFamilyBehaviorTests(unittest.TestCase):
    """Exercise nonlinear, sklearn-family, acquisition, and plot input and result rules.

    Acquisition is a score used to choose the next expensive evaluation.
    """

    def setUp(self) -> None:
        """Remember figures owned by other callers before each test.

        unittest calls setUp before each test to prepare controlled inputs and record
        resources for later cleanup.
        """
        self.existing_figures = set(plt.get_fignums())

    def tearDown(self) -> None:
        """Close figures created by each plotting test.

        unittest calls tearDown after each test to clean up resources, including after
        test failures.
        """

        for number in set(plt.get_fignums()) - self.existing_figures:
            plt.close(number)

    def test_nonlinear_default_recovers_independent_quadratic_outputs(self) -> None:
        """The default nonlinear model recovers independent quadratic output curves."""

        x = np.linspace(-2.0, 2.0, 15)[:, None]
        y = np.column_stack((1.0 + 2.0 * x[:, 0] + 3.0 * x[:, 0] ** 2, x[:, 0] ** 2))
        model = NonlinearSurrogate(fit_failure_action="error").fit(x, y)
        np.testing.assert_allclose(model.predict(x).mean, y, atol=1e-8)
        self.assertEqual(model.used_fallback, (False, False))

    def test_nonlinear_filters_invalid_rows_and_has_linear_fallback(self) -> None:
        """Invalid training rows are ignored and failed fits are explicit."""

        x = np.array([[0.0], [1.0], [2.0], [np.nan]])
        y = np.array([1.0, 3.0, 5.0, 100.0])

        def broken_model(parameters: np.ndarray, designs: np.ndarray) -> np.ndarray:
            del parameters, designs
            raise FloatingPointError("controlled numerical failure")

        model = NonlinearSurrogate(
            model_function=broken_model,
            initial_parameters=np.array([0.0]),
        ).fit(x, y)
        self.assertEqual(model.used_fallback, (True,))
        self.assertTrue(model.fit_failures[0])
        self.assertEqual(model.fit_failure_kinds, ("numerical",))
        np.testing.assert_allclose(
            model.predict(np.array([[3.0]])).mean,
            [[7.0]],
            atol=1e-12,
        )

    def test_native_surrogates_ignore_nonfinite_training_rows(self) -> None:
        """Nonfinite training rows do not change the fitted linear response."""

        model = LinearSurrogate().fit(
            np.array([[0.0], [1.0], [np.nan], [2.0]]),
            np.array([1.0, 3.0, 100.0, 5.0]),
        )
        np.testing.assert_allclose(model.predict(np.array([[3.0]])).mean, [[7.0]])

    def test_polynomial_rejects_invalid_degree_unfitted_queries_and_empty_data(self) -> None:
        """Invalid degrees and unavailable finite training data fail explicitly."""

        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            PolynomialSurrogate(1.5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(RuntimeError, "not been fitted"):
            PolynomialSurrogate().predict(np.array([[0.0]]))
        with self.assertRaisesRegex(ValueError, "no finite training"):
            PolynomialSurrogate(1).fit(np.array([[np.nan], [np.inf]]), np.array([1.0, 2.0]))

    def test_polynomial_filters_nonfinite_design_and_response_rows(self) -> None:
        """Invalid paired rows are excluded while the retained affine fit predicts.

        An affine response is a weighted sum of coordinates plus a constant.
        """
        filtered = PolynomialSurrogate(1).fit(
            np.array([[0.0], [1.0], [2.0], [np.nan], [4.0]]),
            np.array([1.0, 3.0, 5.0, 7.0, np.inf]),
        )
        np.testing.assert_allclose(
            filtered.design_samples, [[0.0], [1.0], [2.0]], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(filtered.predict([[3.0]]).mean, [[7.0]])

    def test_polynomial_selection_returns_the_requested_response(self) -> None:
        """A selected linear output remains distinct from the quadratic output."""
        polynomial = PolynomialSurrogate(2).fit(
            np.array([[-1.0], [0.0], [1.0]]),
            np.column_stack((np.array([1.0, 0.0, 1.0]), np.array([-1.0, 0.0, 1.0]))),
        )
        selected = predict_measures(polynomial, np.array([[0.5]]), 1)
        np.testing.assert_allclose(selected.mean, [[0.5]], atol=1e-12)

    def test_polynomial_exponents_cover_distinct_degree_three_monomials(self) -> None:
        """The basis contains every two-variable cubic monomial without duplicates.

        A monomial multiplies coordinates raised to nonnegative integer powers.
        """
        exponents = polynomial_exponents(2, 3)
        self.assertEqual(np.unique(exponents, axis=0).shape, exponents.shape)
        exact_degree = exponents[np.sum(exponents, axis=1) == 3]
        exact_degree = exact_degree[np.argsort(exact_degree[:, 0])]
        np.testing.assert_array_equal(exact_degree, [[0, 3], [1, 2], [2, 1], [3, 0]])

    def test_linear_fit_without_intercept_recovers_a_proportional_response(self) -> None:
        """Disabling the intercept preserves a known slope on held-out queries."""
        strict = LinearSurrogate(include_intercept=False).fit(
            np.array([[-2.0], [-1.0], [1.0], [2.0]]),
            np.array([-6.0, -3.0, 3.0, 6.0]),
        )
        np.testing.assert_allclose(strict.predict([[-0.5], [4.0]]).mean[:, 0], [-1.5, 12.0])

    def test_linear_updates_reject_mismatched_rows_inputs_and_outputs(self) -> None:
        """All paired-update dimension mismatches fail before replacing a fit."""
        fitted = LinearSurrogate().fit(
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        )
        with self.assertRaisesRegex(ValueError, "matching rows"):
            fitted.update(np.array([[2.0, 2.0], [3.0, 3.0]]), np.array([[5.0, 6.0]]))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            fitted.update(np.array([[2.0, 2.0, 2.0]]), np.array([[5.0, 6.0]]))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            fitted.update(np.array([[2.0, 2.0]]), np.array([[5.0]]))

    def test_linear_surrogate_accepts_vector_and_matrix_sample_weights(self) -> None:
        """Vector weights and a diagonal weight matrix give the same weighted linear fit."""

        x = np.array([[0.0], [1.0], [2.0]])
        y = np.array([[0.0], [1.0], [4.0]])
        weights = np.array([1.0, 1.0, 2.0])
        vector_model = LinearSurrogate().fit(x, y, sample_weights=weights)
        matrix_model = LinearSurrogate().fit(x, y, sample_weights=np.diag(weights))
        # The weighted linear fit has intercept -4/11 and slope 23/11.
        np.testing.assert_allclose(
            vector_model.predict([[0.5], [1.5]]).mean, [[15.0 / 22.0], [61.0 / 22.0]], atol=1e-12
        )
        np.testing.assert_allclose(
            matrix_model.predict([[0.5], [1.5]]).mean, [[15.0 / 22.0], [61.0 / 22.0]], atol=1e-12
        )
        with self.assertRaisesRegex(ValueError, "match the original sample count"):
            LinearSurrogate().fit(x, y, sample_weights=np.ones(2))

    def test_regression_metrics_match_known_weighted_errors_and_medians(self) -> None:
        """Hand-computed errors distinguish weighted moments and a weighted median."""

        known = regression_metrics([1.0, 2.0, 3.0], [1.0, 1.0, 5.0])
        np.testing.assert_allclose(known.mae, [1.0])
        np.testing.assert_allclose(known.mse, [5.0 / 3.0])
        np.testing.assert_allclose(known.mean_bias_error, [-1.0 / 3.0])
        np.testing.assert_allclose(known.mean_error, known.mean_bias_error, atol=1e-12)
        weighted = regression_metrics(
            [1.0, 2.0, 3.0],
            [1.0, 1.0, 5.0],
            sample_weights=np.array([1.0, 2.0, 3.0]),
        )
        np.testing.assert_allclose(weighted.mae, [4.0 / 3.0])
        np.testing.assert_allclose(weighted.mse, [7.0 / 3.0])
        split = regression_metrics(
            [0.0, 1.0, 100.0],
            [0.0, 0.0, 0.0],
            sample_weights=np.array([1.0, 0.0, 1.0]),
        )
        np.testing.assert_allclose(split.median_absolute_error, [50.0])

    def test_regression_metrics_preserve_quality_in_tiny_units_and_zero_mass_rows(self) -> None:
        """Finite tiny scales and zero-weight outliers retain their statistical meaning."""
        scale = 1e-20
        tiny = regression_metrics(
            scale * np.array([1.0, 2.0, 3.0]),
            scale * np.array([2.0, 1.0, 3.0]),
        )
        np.testing.assert_allclose(tiny.mape, [50.0], rtol=1e-14)
        np.testing.assert_allclose(tiny.smape, [400.0 / 9.0], rtol=1e-14)
        np.testing.assert_allclose(tiny.r_squared, [0.0], atol=1e-12)
        underflow = regression_metrics(
            1e-200 * np.array([1.0, 2.0, 3.0]),
            1e-200 * np.array([1.0, 2.0, 3.0]),
        )
        np.testing.assert_allclose(underflow.r_squared, [1.0])
        zero_weight_outlier = regression_metrics(
            np.array([1e-20, 2e-20, 1e150]),
            np.array([1e-20, 2e-20, 0.0]),
            sample_weights=np.array([1.0, 1.0, 0.0]),
        )
        np.testing.assert_allclose(zero_weight_outlier.r_squared, [1.0])
        np.testing.assert_allclose(zero_weight_outlier.explained_variance, [1.0])

    def test_regression_metrics_warn_only_for_invalid_logarithmic_channels(self) -> None:
        """A negative response makes its log metric unavailable without losing its peer."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            negative = regression_metrics(
                np.array([[-1.0, 1.0], [1.0, 2.0]]),
                np.array([[0.0, 1.0], [1.0, 3.0]]),
            )
        self.assertTrue(any(issubclass(item.category, RuntimeWarning) for item in caught))
        self.assertTrue(np.isnan(negative.msle[0]))
        self.assertTrue(np.isfinite(negative.msle[1]))

    def test_regression_metrics_reject_invalid_predictor_count_and_weight_mass(self) -> None:
        """Fractional predictor counts and empty effective samples fail explicitly."""
        with self.assertRaisesRegex(ValueError, "n_predictors"):
            regression_metrics([1.0, 2.0], [1.0, 2.0], n_predictors=0.5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "sample_weights"):
            regression_metrics([1.0, 2.0], [1.0, 2.0], sample_weights=np.zeros(2))

    def test_margin_and_probability_acquisitions_rank_boundary_uncertainty(self) -> None:
        """The compatibility acquisition and probabilistic alternative differ clearly.

        Acquisition is a score used to choose the next expensive evaluation.
        """

        prediction = Prediction(
            np.array([[-1.0], [0.0], [1.0]]),
            np.full((3, 1), 0.2),
        )
        lower = np.array([0.0])
        upper = np.array([np.inf])
        margin = gaussian_misclassification_acquisition(prediction, lower, upper)
        probability = gaussian_misclassification_probability(prediction, lower, upper)
        np.testing.assert_allclose(margin, [-1.0, 0.0, -1.0])
        self.assertEqual(int(np.argmax(probability)), 1)
        np.testing.assert_allclose(
            gaussian_misclassification_acquisition(prediction, lower, upper, np.inf),
            0.2,
        )
        two_sided = gaussian_misclassification_probability(
            Prediction(np.array([[0.0], [2.0]]), np.ones((2, 1))),
            np.array([-1.0]),
            np.array([1.0]),
        )
        np.testing.assert_allclose(two_sided, [0.31731050786291415, 0.15730535589982697])

    def test_gaussian_acquisition_covers_all_limits_selection_and_validation(self) -> None:
        """Below, within, above, unbounded, selected-output, and invalid routes agree."""

        prediction = Prediction(
            np.array([[-1.0], [0.5], [2.0]]),
            np.array([[0.1], [0.2], [0.3]]),
        )
        np.testing.assert_allclose(
            gaussian_misclassification_acquisition(
                prediction, np.array([0.0]), np.array([1.0]), 2.0
            ),
            [-0.8, -0.1, -0.4],
        )
        np.testing.assert_allclose(
            gaussian_misclassification_acquisition(
                prediction, np.array([-np.inf]), np.array([np.inf]), 2.0
            ),
            [0.2, 0.4, 0.6],
        )
        multi = Prediction(
            np.array([[10.0, -1.0], [20.0, 0.5], [30.0, 2.0]]),
            np.array([[1.0, 0.1], [1.0, 0.2], [1.0, 0.3]]),
        )
        selected = predict_measures(
            GaussianProcessSurrogate(optimize_hyperparameters=False).fit(
                np.array([[0.0], [1.0], [2.0]]), multi.mean
            ),
            np.array([[0.0], [1.0], [2.0]]),
            1,
        )
        self.assertEqual(selected.mean.shape, (3, 1))
        np.testing.assert_allclose(selected.mean[:, 0], [-1.0, 0.5, 2.0], atol=1e-5)

    def test_gaussian_acquisition_rejects_reversed_limits_and_negative_exploration(self) -> None:
        """Invalid acquisition parameters fail independently of score arithmetic.

        Acquisition is a score used to choose the next expensive evaluation.
        """
        prediction = Prediction(np.zeros((1, 1)), np.ones((1, 1)))
        with self.assertRaisesRegex(ValueError, "must not exceed"):
            gaussian_misclassification_acquisition(prediction, np.array([2.0]), np.array([1.0]))
        with self.assertRaisesRegex(ValueError, "exploration_factor"):
            gaussian_misclassification_acquisition(
                prediction, np.array([0.0]), np.array([1.0]), -1.0
            )

    def test_data_cross_validation_and_section_plots(self) -> None:
        """All data and surrogate plot functions create complete figures."""

        x = np.linspace(-1.0, 1.0, 9)[:, None]
        y = 2.0 * x + 3.0
        model = LinearSurrogate().fit(x, y)
        validation = cross_validate(LinearSurrogate, x, y, n_folds=3)
        scatter = plot_data_scatter_full(x, y, scatter_options={"gid": "observations"})
        validation_plot = plot_cross_validation_predictions(
            validation, scatter_options={"gid": "held-out"}
        )
        sections = plot_surrogate_sections(model, line_options={"gid": "response-section"})
        data_artists = [
            artist
            for axis in scatter.axes
            for artist in axis.collections
            if artist.get_gid() == "observations"
        ]
        self.assertTrue(data_artists)
        for artist in data_artists:
            # In the upper scatter matrix, plot response horizontally and design vertically.
            np.testing.assert_allclose(
                artist.get_offsets(), np.column_stack((y[:, 0], x[:, 0])), atol=1e-12
            )
        cv_artists = [
            artist
            for axis in validation_plot.axes
            for artist in axis.collections
            if artist.get_gid() == "held-out"
        ]
        self.assertTrue(cv_artists)
        for artist in cv_artists:
            np.testing.assert_allclose(
                artist.get_offsets(), np.column_stack((y[:, 0], y[:, 0])), atol=1e-12
            )
        lines = [
            line
            for axis in sections.axes
            for line in axis.lines
            if line.get_gid() == "response-section"
        ]
        self.assertTrue(lines)
        for line in lines:
            self.assertGreater(np.ptp(line.get_xdata()), 1.0)
            np.testing.assert_allclose(line.get_ydata(), 2.0 * line.get_xdata() + 3.0, atol=1e-12)

    def test_cross_validation_preserves_explicit_fold_data_and_compact_metrics(self) -> None:
        """Explicit fold assignments control held-out predictions and compact output."""

        x = np.arange(4, dtype=float)[:, None]
        y = np.column_stack((2.0 * x[:, 0] + 1.0, 4.0 - x[:, 0]))
        partition = np.array([7, 3, 7, 3])
        full = cross_validate(
            LinearSurrogate,
            x,
            y,
            data_validation_partition=partition,
        )
        np.testing.assert_array_equal(full.fold_index, [0, 1, 0, 1])
        self.assertEqual(len(full.folds), 2)
        np.testing.assert_allclose(
            full.folds[0].design_training, [[1.0], [3.0]], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            full.folds[0].design_validation, [[0.0], [2.0]], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(full.folds[0].predicted_measure_validation, y[[0, 2]])
        np.testing.assert_allclose(full.fold_metrics[0].mae, 0.0, atol=1e-12)
        np.testing.assert_allclose(full.model.predict(x).mean, y, atol=1e-12)

        compact = cross_validate(
            LinearSurrogate,
            x,
            y,
            n_folds=partition,
            save_only_performance_metrics=True,
        )
        self.assertEqual(compact.folds, ())
        self.assertEqual(len(compact.fold_metrics), 2)
        self.assertTrue(compact.save_only_performance_metrics)
        with self.assertRaisesRegex(ValueError, "at least two folds"):
            cross_validate(LinearSurrogate, x, y, n_folds=[7, 7, 7, 7])
        with self.assertRaisesRegex(ValueError, "one row"):
            cross_validate(LinearSurrogate, x, y[:-1], n_folds=2)
        with self.assertRaisesRegex(ValueError, "between two"):
            cross_validate(LinearSurrogate, x, y, n_folds=1)
        with self.assertRaisesRegex(ValueError, "one entry per sample"):
            cross_validate(LinearSurrogate, x, y, n_folds=[1, 2])

    def test_gaussian_process_exposes_native_kernel_basis_options_and_selection(self) -> None:
        """Verify built-in Gaussian process choices, automatic relevance determination metadata, and
        selected-output predictions.

        Automatic relevance determination uses a separate correlation length scale for
        each design coordinate.
        """

        x = np.linspace(-1.0, 1.0, 7)[:, None]
        y = np.column_stack((2.0 * x[:, 0] + 1.0, x[:, 0] ** 2))
        for kernel in (
            "squared_exponential",
            "exponential",
            "matern32",
            "matern52",
            "rational_quadratic",
        ):
            model = GaussianProcessSurrogate(
                kernel=kernel,
                basis="linear",
                length_scale=[0.4],
                optimize_hyperparameters=False,
            ).fit(x, y)
            self.assertEqual(model.used_fallback, (False, False))
            np.testing.assert_allclose(model.fitted_length_scale, [0.4])
            selected = predict_measures(model, x[:2], 1)
            self.assertEqual(selected.mean.shape, (2, 1))
            np.testing.assert_allclose(selected.mean[:, 0], [1.0, 4.0 / 9.0], atol=1e-5)
            assert selected.standard_deviation is not None
            self.assertEqual(selected.standard_deviation.shape, (2, 1))
            np.testing.assert_allclose(predict_measures(model, [[0.2]], 0).mean, [[1.4]], atol=1e-5)

    def test_gaussian_process_rejects_unknown_optimizer_method(self) -> None:
        """Invalid optimizer configuration is rejected at construction."""

        with self.assertRaisesRegex(ValueError, "optimizer_method"):
            GaussianProcessSurrogate(
                optimizer_method="not-a-scipy-method",
                fit_failure_action="error",
            )

    def test_native_gaussian_process_searches_discrete_families(self) -> None:
        """Verify Gaussian process search reports its cross-validated kernel and basis selection.

        Cross-validation assesses predictions on observation groups withheld from the
        corresponding fits.
        A kernel calculates covariance or similarity between designs.
        """

        x = np.linspace(-1.0, 1.0, 12)[:, None]
        y = np.sin(2.0 * x)
        model = gaussian_process_search_surrogate(
            kernel_candidates=("squared_exponential", "matern32"),
            basis_candidates=("constant", "linear"),
            model_selection_folds=3,
            optimize_hyperparameters=False,
        ).fit(x, y)

        self.assertIn(model.selected_kernel, {"squared_exponential", "matern32"})
        self.assertIn(model.selected_basis, {"constant", "linear"})
        self.assertEqual(len(model.model_selection_scores), 4)
        scores = {(kernel, basis): score for kernel, basis, score in model.model_selection_scores}
        selected_score = scores[(model.selected_kernel, model.selected_basis)]
        self.assertTrue(np.isfinite(selected_score))
        self.assertAlmostEqual(selected_score, min(scores.values()), places=12)
        np.testing.assert_allclose(model.predict(x[:2]).mean, y[:2], atol=1e-5)

    def _assert_quadratic_predictions(self, model: SurrogateModel, tolerance: float) -> None:
        """Compare four held-out predictions with literal quadratic responses."""
        x = np.linspace(-1.0, 1.0, 20)[:, None]
        prediction = model.fit(x, x**2).predict([[-0.75], [-0.25], [0.25], [0.75]]).mean
        np.testing.assert_allclose(
            prediction, [[0.5625], [0.0625], [0.0625], [0.5625]], atol=tolerance, rtol=0.0
        )

    def test_regression_tree_factory_learns_quadratic_response(self) -> None:
        """A bounded tree resolves low and high held-out quadratic values."""
        self._assert_quadratic_predictions(
            regression_tree_surrogate(max_depth=3, random_state=0), 0.15
        )

    def test_ensemble_tree_factory_learns_quadratic_response(self) -> None:
        """A seeded forest resolves low and high held-out quadratic values.

        A random seed sets the initial generator state for reproducible random choices.
        """
        self._assert_quadratic_predictions(
            ensemble_tree_surrogate(n_estimators=8, random_state=0), 0.15
        )

    def test_kernel_factory_learns_quadratic_response(self) -> None:
        """Kernel regression interpolates a smooth nonlinear response.

        A kernel calculates covariance or similarity between designs.
        """
        self._assert_quadratic_predictions(kernel_surrogate(alpha=1e-4, gamma=1.0), 0.01)

    def test_svm_regression_factory_learns_quadratic_response(self) -> None:
        """Support-vector regression resolves the controlled nonlinear values.

        Support vectors are selected training points that define the fitted support-
        vector machine boundary.
        """
        self._assert_quadratic_predictions(svm_regression_surrogate(C=10.0, epsilon=0.01), 0.05)

    def test_neural_network_factory_learns_quadratic_response(self) -> None:
        """A seeded small network resolves the controlled nonlinear values.

        A random seed sets the initial generator state for reproducible random choices.
        """
        self._assert_quadratic_predictions(
            neural_network_surrogate(
                hidden_layer_sizes=(8,), max_iter=400, solver="lbfgs", random_state=0
            ),
            0.05,
        )

    def test_stepwise_linear_factory_recovers_affine_response(self) -> None:
        """Selected linear features retain a known nonzero slope and intercept."""
        x = np.linspace(-1.0, 1.0, 20)[:, None]
        model = stepwise_linear_surrogate(number_features=1, cross_validation=2).fit(x, 2 * x + 1)
        np.testing.assert_allclose(
            model.predict([[-0.25], [0.75]]).mean, [[0.5], [2.5]], atol=1e-12
        )

    def test_sklearn_factory_can_search_hyperparameters(self) -> None:
        """Cross-validation selects a fitted model from the requested parameter grid."""

        x = np.linspace(-1.0, 1.0, 18)[:, None]
        y = (x[:, 0] ** 2)[:, None]
        model = regression_tree_surrogate(
            random_state=0,
            parameter_space={"max_depth": [1, 2, 3]},
            search_method="grid",
            search_options={"cv": 3},
        ).fit(x, y)

        self.assertEqual(len(model.fitted_models), 1)
        search = model.fitted_models[0]
        self.assertIn(search.best_params_["max_depth"], {1, 2, 3})
        scores = np.asarray(search.cv_results_["mean_test_score"])
        self.assertTrue(np.isfinite(scores).all())
        self.assertAlmostEqual(search.best_score_, float(np.max(scores)), places=12)
        self.assertEqual(search.best_params_, search.cv_results_["params"][search.best_index_])
        prediction = model.predict(x).mean
        self.assertLess(np.mean((prediction - y) ** 2), 0.1 * np.var(y))

    def test_native_cascade_forward_topology_fit_predict_and_update(self) -> None:
        """Every layer receives original and preceding hidden features."""

        x = np.linspace(-1.0, 1.0, 17)[:, None]
        y = np.column_stack((x[:, 0] ** 2, np.sin(2.0 * x[:, 0])))
        model = cascade_forward_network_surrogate(
            hidden_layer_sizes=(5, 3),
            maximum_iterations=600,
            random_state=4,
        ).fit(x[:-1], y[:-1])
        self.assertEqual(model.hidden_weights[0].shape, (1, 5))
        self.assertEqual(model.hidden_weights[1].shape, (6, 3))
        assert model.output_weights is not None
        self.assertEqual(model.output_weights.shape, (9, 2))
        self.assertLess(np.mean((model.predict(x[:-1]).mean - y[:-1]) ** 2), 2e-3)
        model.update(x[-1:], y[-1:])
        assert model.design_samples is not None
        self.assertEqual(model.design_samples.shape, (17, 1))

    def test_cascade_forward_training_is_seeded(self) -> None:
        """Equal options produce equal trained network parameters."""

        x = np.linspace(-1.0, 1.0, 9)[:, None]
        y = x**2
        first = cascade_forward_network_surrogate(
            hidden_layer_sizes=(3,), maximum_iterations=100, random_state=9
        ).fit(x, y)
        second = cascade_forward_network_surrogate(
            hidden_layer_sizes=(3,), maximum_iterations=100, random_state=9
        ).fit(x, y)
        np.testing.assert_allclose(first.hidden_weights[0], second.hidden_weights[0])
        np.testing.assert_allclose(first.predict(x).mean, second.predict(x).mean)

    def test_directional_line_optimizer_refines_acquisition_starts(self) -> None:
        """The line-search active-learning option performs bounded refinement."""

        optimizer = DirectionalLineOptimizer(
            direction_sampler=lambda count, dimension, rng: np.ones((count, dimension))
        )
        result = optimizer(
            lambda designs: -((designs[:, 0] - 0.3) ** 2),
            Box(np.array([-1.0]), np.array([1.0])),
            np.array([[-0.8]]),
            np.random.default_rng(2),
        )
        np.testing.assert_allclose(result.designs, [[0.3]], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
