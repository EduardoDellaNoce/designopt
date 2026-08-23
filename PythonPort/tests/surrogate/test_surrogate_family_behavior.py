"""Tests for first-class fast-forward surrogate families and plots.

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
from designopt.surrogate.models import LinearSurrogate, Prediction, polynomial_exponents


class SurrogateFamilyBehaviorTests(unittest.TestCase):
    """Exercise nonlinear, sklearn-family, acquisition, and plot contracts."""

    def tearDown(self) -> None:
        """Close figures created by each plotting test."""

        plt.close("all")

    def test_nonlinear_default_recovers_independent_quadratic_outputs(self) -> None:
        """The SciPy nonlinear adapter fits the default quadratic model form."""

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
            raise RuntimeError("deliberate failure")

        model = NonlinearSurrogate(
            model_function=broken_model,
            initial_parameters=np.array([0.0]),
        ).fit(x, y)
        self.assertEqual(model.used_fallback, (True,))
        np.testing.assert_allclose(
            model.predict(np.array([[3.0]])).mean,
            [[7.0]],
            atol=1e-12,
        )

    def test_native_surrogates_ignore_nonfinite_training_rows(self) -> None:
        """Core models train only on rows with finite values."""

        model = LinearSurrogate().fit(
            np.array([[0.0], [1.0], [np.nan], [2.0]]),
            np.array([1.0, 3.0, 100.0, 5.0]),
        )
        np.testing.assert_allclose(model.predict(np.array([[3.0]])).mean, [[7.0]])

    def test_polynomial_rejects_invalid_degree_unfitted_queries_and_empty_data(self) -> None:
        """Degrees, strict linear fits, untrained prediction, and update dimensions validate."""

        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            PolynomialSurrogate(1.5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(RuntimeError, "not been fitted"):
            PolynomialSurrogate().predict(np.array([[0.0]]))
        with self.assertRaisesRegex(ValueError, "no finite training"):
            PolynomialSurrogate(1).fit(np.array([[np.nan], [np.inf]]), np.array([1.0, 2.0]))
        filtered = PolynomialSurrogate(1).fit(
            np.array([[0.0], [1.0], [2.0], [np.nan], [4.0]]),
            np.array([1.0, 3.0, 5.0, 7.0, np.inf]),
        )
        np.testing.assert_array_equal(filtered.design_samples, [[0.0], [1.0], [2.0]])
        np.testing.assert_allclose(filtered.predict([[3.0]]).mean, [[7.0]])
        polynomial = PolynomialSurrogate(2).fit(
            np.array([[-1.0], [0.0], [1.0]]),
            np.column_stack((np.array([1.0, 0.0, 1.0]), np.array([-1.0, 0.0, 1.0]))),
        )
        selected = predict_measures(polynomial, np.array([[0.5]]), 1)
        np.testing.assert_allclose(selected.mean, [[0.5]], atol=1e-12)
        exponents = polynomial_exponents(2, 3)
        self.assertEqual(np.unique(exponents, axis=0).shape, exponents.shape)
        exact_degree = exponents[np.sum(exponents, axis=1) == 3]
        exact_degree = exact_degree[np.argsort(exact_degree[:, 0])]
        np.testing.assert_array_equal(exact_degree, [[0, 3], [1, 2], [2, 1], [3, 0]])
        strict = LinearSurrogate(include_intercept=False).fit(
            np.array([[-2.0], [-1.0], [1.0], [2.0]]),
            np.array([-6.0, -3.0, 3.0, 6.0]),
        )
        np.testing.assert_allclose(strict.predict([[-0.5], [4.0]]).mean[:, 0], [-1.5, 12.0])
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
        """Linear fitting accepts vector and full weight-matrix forms."""

        x = np.arange(4, dtype=float)[:, None]
        y = 1.0 + 2.0 * x
        weights = np.array([1.0, 2.0, 3.0, 4.0])
        vector_model = LinearSurrogate().fit(x, y, sample_weights=weights)
        matrix_model = LinearSurrogate().fit(x, y, sample_weights=np.diag(weights))
        np.testing.assert_allclose(vector_model.predict([[4.0]]).mean, [[9.0]])
        np.testing.assert_allclose(matrix_model.predict([[4.0]]).mean, [[9.0]])
        with self.assertRaisesRegex(ValueError, "match the original sample count"):
            LinearSurrogate().fit(x, y, sample_weights=np.ones(3))

    def test_regression_metrics_match_known_weighted_errors_and_medians(self) -> None:
        """Known errors, weighted medians, tiny scales, warnings, and validation agree."""

        known = regression_metrics([1.0, 2.0, 3.0], [1.0, 1.0, 5.0])
        np.testing.assert_allclose(known.mae, [1.0])
        np.testing.assert_allclose(known.mse, [5.0 / 3.0])
        np.testing.assert_allclose(known.mean_bias_error, [-1.0 / 3.0])
        np.testing.assert_array_equal(known.mean_error, known.mean_bias_error)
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

        scale = 1e-20
        tiny = regression_metrics(
            scale * np.array([1.0, 2.0, 3.0]),
            scale * np.array([2.0, 1.0, 3.0]),
        )
        np.testing.assert_allclose(tiny.mape, [50.0], rtol=1e-14)
        np.testing.assert_allclose(tiny.smape, [400.0 / 9.0], rtol=1e-14)
        np.testing.assert_allclose(tiny.r_squared, [0.0], atol=4 * np.finfo(float).eps)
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

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            negative = regression_metrics(
                np.array([[-1.0, 1.0], [1.0, 2.0]]),
                np.array([[0.0, 1.0], [1.0, 3.0]]),
            )
        self.assertTrue(any(issubclass(item.category, RuntimeWarning) for item in caught))
        self.assertTrue(np.isnan(negative.msle[0]))
        self.assertTrue(np.isfinite(negative.msle[1]))
        with self.assertRaisesRegex(ValueError, "n_predictors"):
            regression_metrics([1.0, 2.0], [1.0, 2.0], n_predictors=0.5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "sample_weights"):
            regression_metrics([1.0, 2.0], [1.0, 2.0], sample_weights=np.zeros(2))

    def test_margin_and_probability_acquisitions_are_both_available(self) -> None:
        """The compatibility acquisition and probabilistic alternative differ clearly."""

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
        self.assertEqual(len(plot_data_scatter_full(x, y).axes), 1)
        self.assertEqual(len(plot_cross_validation_predictions(validation).axes), 1)
        self.assertEqual(len(plot_surrogate_sections(model).axes), 1)

    def test_cross_validation_preserves_explicit_fold_data_and_compact_metrics(self) -> None:
        """Cross-validation keeps explicit fold assignments and compact metrics."""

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
        np.testing.assert_array_equal(full.folds[0].design_training, [[1.0], [3.0]])
        np.testing.assert_array_equal(full.folds[0].design_validation, [[0.0], [2.0]])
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
        """Native GP choices, ARD metadata, and selected output prediction are public."""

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
            assert selected.standard_deviation is not None
            self.assertEqual(selected.standard_deviation.shape, (2, 1))

    def test_gaussian_process_fit_failure_policy_is_observable(self) -> None:
        """Invalid optimizer configuration can fall back or raise explicitly."""

        x = np.arange(5, dtype=float)[:, None]
        y = np.column_stack((1.0 + 2.0 * x[:, 0], 3.0 - x[:, 0]))
        self.assertEqual(GaussianProcessSurrogate().used_fallback, ())
        self.assertEqual(NonlinearSurrogate().used_fallback, ())
        fallback = GaussianProcessSurrogate(optimizer_method="not-a-scipy-method").fit(x, y)
        self.assertEqual(fallback.used_fallback, (True, True))
        self.assertTrue(all(message for message in fallback.fit_failures))
        self.assertTrue(np.all(np.isfinite(fallback.predict(x).mean)))
        with self.assertRaisesRegex(RuntimeError, "Gaussian-process fitting failed"):
            GaussianProcessSurrogate(
                optimizer_method="not-a-scipy-method",
                fit_failure_action="error",
            ).fit(x, y)

    def test_native_gaussian_process_searches_discrete_families(self) -> None:
        """Native GP search reports cross-validated kernel and basis selection."""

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
        self.assertTrue(np.all(np.isfinite(model.predict(x[:2]).mean)))

    def test_sklearn_regression_factories_are_first_class(self) -> None:
        """Every sklearn-backed model family can be created and fitted."""

        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn is not installed")
        x = np.linspace(-1.0, 1.0, 20)[:, None]
        y = (x[:, 0] ** 2)[:, None]
        factories = (
            lambda: regression_tree_surrogate(max_depth=3, random_state=0),
            lambda: ensemble_tree_surrogate(n_estimators=8, random_state=0),
            lambda: kernel_surrogate(alpha=1e-4, gamma=1.0),
            lambda: svm_regression_surrogate(C=10.0, epsilon=0.01),
            lambda: neural_network_surrogate(
                hidden_layer_sizes=(8,),
                max_iter=200,
                solver="lbfgs",
            ),
            lambda: stepwise_linear_surrogate(number_features=1, cross_validation=2),
        )
        for factory in factories:
            prediction = factory().fit(x, y).predict(x[:3]).mean
            self.assertEqual(prediction.shape, (3, 1))
            self.assertTrue(np.all(np.isfinite(prediction)))

    def test_sklearn_factory_can_search_hyperparameters(self) -> None:
        """Factory-level cross-validation search tunes the hyperparameters."""

        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn is not installed")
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
        self.assertEqual(model.predict(x[:2]).mean.shape, (2, 1))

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
        np.testing.assert_allclose(result, [[0.3]], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
