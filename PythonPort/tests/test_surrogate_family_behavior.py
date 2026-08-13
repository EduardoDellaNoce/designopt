"""Tests for first-class fast-forward surrogate families and plots.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import matplotlib.pyplot as plt
import numpy as np

from designopt.geometry import Box
from designopt.surrogates import (
    DirectionalLineOptimizer,
    NonlinearSurrogate,
    cascade_forward_network_surrogate,
    cross_validate,
    ensemble_tree_surrogate,
    gaussian_misclassification_acquisition,
    gaussian_misclassification_probability,
    kernel_surrogate,
    neural_network_surrogate,
    plot_cross_validation_predictions,
    plot_data_scatter_full,
    plot_surrogate_sections,
    regression_tree_surrogate,
    stepwise_linear_surrogate,
    svm_regression_surrogate,
)
from designopt.surrogates.models import LinearSurrogate, Prediction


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

    def test_data_cross_validation_and_section_plots(self) -> None:
        """All data and surrogate plot functions create complete figures."""

        x = np.linspace(-1.0, 1.0, 9)[:, None]
        y = 2.0 * x + 1.0
        model = LinearSurrogate().fit(x, y)
        validation = cross_validate(LinearSurrogate, x, y, n_folds=3)
        self.assertEqual(len(plot_data_scatter_full(x, y).axes), 1)
        self.assertEqual(len(plot_cross_validation_predictions(validation).axes), 1)
        self.assertEqual(len(plot_surrogate_sections(model).axes), 1)

    def test_sklearn_regression_factories_are_first_class(self) -> None:
        """Every sklearn-backed model family can be created and fitted."""

        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn optional extra is not installed")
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
            lambda designs: -(designs[:, 0] - 0.3) ** 2,
            Box(np.array([-1.0]), np.array([1.0])),
            np.array([[-0.8]]),
            np.random.default_rng(2),
        )
        np.testing.assert_allclose(result, [[0.3]], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
