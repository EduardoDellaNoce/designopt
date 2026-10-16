"""Test surrogate fitting, uncertainty, metrics, and active learning.

Formula-based responses define expected model behavior.
Controlled random generators and candidate strategies make selected designs repeatable.

unittest.TestCase groups tests with optional setUp preparation and tearDown cleanup
before and after each test.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LinearRegression

from designopt.core.geometry import Box
from designopt.surrogate import (
    CandidateMode,
    ExplorationCandidateStrategy,
    GaussianProcessSurrogate,
    LimitCandidateStrategy,
    LinearSurrogate,
    PolynomialSurrogate,
    SklearnRegressorSurrogate,
    TopDownActiveLearningResult,
    cross_validate,
    gaussian_misclassification_acquisition,
    regression_metrics,
    train_active,
    train_svm_classifier,
    train_top_down,
    validate_uncertainty_threshold,
)
from designopt.surrogate.models import Prediction, polynomial_exponents


class SurrogateTests(unittest.TestCase):
    """Exercise fits, uncertainty, metrics, and deterministic (reproducible for the same inputs)
    orchestration.
    """

    def test_linear_multioutput_fit_and_update(self) -> None:
        x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        y = np.column_stack((1 + 2 * x[:, 0] - x[:, 1], x[:, 0] + 3 * x[:, 1]))
        model = LinearSurrogate().fit(x[:3], y[:3]).update(x[3:], y[3:])
        np.testing.assert_allclose(model.predict(x).mean, y, atol=1e-12)

    def test_polynomial_recovers_quadratic(self) -> None:
        x = np.array([[-1.0], [-0.5], [0.0], [0.5], [1.0]])
        y = 2 * x**2 - 3 * x + 4
        model = PolynomialSurrogate(2).fit(x, y)
        np.testing.assert_allclose(model.predict(x).mean, y, atol=1e-12)
        self.assertEqual(polynomial_exponents(2, 2).shape, (6, 2))

    def test_gaussian_process_interpolates_and_exposes_uncertainty(self) -> None:
        """A low-noise Gaussian process nearly reproduces observations with small uncertainty.

        The covariance model describes how responses at different designs vary together.
        Conditioning this model on observations constrains predictions at their designs.
        Small observation noise permits near interpolation. It leaves nonzero response uncertainty.
        """
        x = np.linspace(-1, 1, 7)[:, None]
        y = np.sin(x)
        model = GaussianProcessSurrogate(length_scale=0.5, optimize_hyperparameters=False).fit(x, y)
        prediction = model.predict(x)
        np.testing.assert_allclose(prediction.mean, y, atol=1e-5)
        assert prediction.standard_deviation is not None
        self.assertTrue(np.all(prediction.standard_deviation < 2e-4))

    def test_metrics_constant_target_is_nan(self) -> None:
        """A perfect constant-target fit has zero root mean squared error and undefined R-squared.

        Every residual is zero, so the root mean squared error is zero.
        A constant target has zero variance, so the R-squared denominator is zero.
        An undefined R-squared reports the missing comparison scale, even though this fit is exact.
        """
        metrics = regression_metrics(np.ones(3), np.ones(3), n_predictors=1)
        self.assertTrue(np.isnan(metrics.r_squared[0]))
        self.assertAlmostEqual(metrics.rmse[0], 0.0, delta=1e-12)

    def test_cross_validation_is_reproducible(self) -> None:
        """Repeated seeded partitions predict the held-out linear response correctly.

        A fold contains rows excluded from that fold's fitting data.
        The remaining folds determine a linear model that exactly represents this response.
        Equal generator seeds give both runs the same held-out partitions.
        """
        x = np.arange(12, dtype=float)[:, None]
        y = 2 * x + 1
        first = cross_validate(
            LinearSurrogate, x, y, data_validation_partition=3, rng=np.random.default_rng(4)
        )
        second = cross_validate(
            LinearSurrogate, x, y, data_validation_partition=3, rng=np.random.default_rng(4)
        )
        np.testing.assert_array_equal(first.fold_index, second.fold_index)
        np.testing.assert_allclose(first.predictions, y, atol=1e-10)

    def test_misclassification_acquisition_peaks_at_limit(self) -> None:
        """The response-limit design receives the highest acquisition ranking score.

        The ranking score combines response-limit distance with predictive uncertainty.
        It is not a probability. The default uncertainty multiplier is zero.
        These equal-uncertainty rows therefore rank by negative distance.
        The row at the lower limit has zero distance and therefore the largest score.
        """
        prediction = Prediction(np.array([[-1.0], [0.0], [1.0]]), np.full((3, 1), 0.2))
        acquisition = gaussian_misclassification_acquisition(
            prediction, np.array([0.0]), np.array([np.inf])
        )
        self.assertEqual(int(np.argmax(acquisition)), 1)

    def test_active_learning_is_seeded_and_adds_samples(self) -> None:
        """Seeded learning retains bounded designs and their measured quadratic values.

        A random seed sets the initial generator state for reproducible random choices.
        """

        def measure(x: np.ndarray) -> np.ndarray:
            return (x[:, 0] ** 2)[:, None]

        first = train_active(
            lambda: GaussianProcessSurrogate(optimize_hyperparameters=False),
            measure,
            np.array([[-1.0], [0.0], [1.0]]),
            lower_bounds=np.array([-1.0]),
            upper_bounds=np.array([1.0]),
            lower_limits=np.array([-np.inf]),
            upper_limits=np.array([0.25]),
            iterations=2,
            candidate_count=40,
            rng=np.random.default_rng(3),
        )
        second = train_active(
            lambda: GaussianProcessSurrogate(optimize_hyperparameters=False),
            measure,
            np.array([[-1.0], [0.0], [1.0]]),
            lower_bounds=np.array([-1.0]),
            upper_bounds=np.array([1.0]),
            lower_limits=np.array([-np.inf]),
            upper_limits=np.array([0.25]),
            iterations=2,
            candidate_count=40,
            rng=np.random.default_rng(3),
        )
        self.assertEqual(first.design_samples.shape, (5, 1))
        np.testing.assert_allclose(
            first.design_samples, second.design_samples, rtol=0.0, atol=1e-12
        )
        self.assertTrue(np.all(first.design_samples >= -1.0))
        self.assertTrue(np.all(first.design_samples <= 1.0))
        np.testing.assert_allclose(first.measures, first.design_samples**2, atol=1e-12)

    def test_optional_sklearn_adapter_handles_vector_updates(self) -> None:
        x = np.array([[0.0], [1.0], [2.0]])
        model = SklearnRegressorSurrogate(LinearRegression()).fit(x[:2], 2 * x[:2, 0] + 1)
        model.update(x[2:], 2 * x[2:, 0] + 1)
        np.testing.assert_allclose(model.predict(x).mean[:, 0], 2 * x[:, 0] + 1)

    def test_top_down_orchestrates_injected_limit_and_exploration_strategies(self) -> None:
        """Both injected strategies select controlled boundary and exploration designs."""
        candidates = np.array([[-0.75], [-0.5], [0.5], [0.75]])

        def sampler(
            design_space: Box,
            number_candidates: int,
            rng: np.random.Generator,
        ) -> NDArray[np.float64]:
            del design_space, number_candidates, rng
            return candidates.copy()

        def optimizer(
            acquisition: Callable[[NDArray[np.float64]], NDArray[np.float64]],
            design_space: Box,
            starts: NDArray[np.float64],
            rng: np.random.Generator,
        ) -> NDArray[np.float64]:
            del acquisition, design_space, rng
            return starts.copy()

        def measure(designs: NDArray[np.float64]) -> NDArray[np.float64]:
            return designs**2

        class RegionalSurrogate(GaussianProcessSurrogate):
            """Use formula-based response regions and increasing controlled uncertainty."""

            def predict(self, designs: NDArray[np.float64]) -> Prediction:
                """Keep the boundary at half a unit and prefer outer exploration points."""
                return Prediction(designs**2, 0.2 + np.abs(designs))

            def predict_latent(self, designs: NDArray[np.float64]) -> Prediction:
                """Give acquisition queries the same controlled uncertainty."""
                return self.predict(designs)

        def model_factory() -> GaussianProcessSurrogate:
            return RegionalSurrogate(length_scale=0.4, optimize_hyperparameters=False)

        result: TopDownActiveLearningResult = train_top_down(
            model_factory,
            measure,
            np.array([[-1.0], [0.0], [1.0]]),
            Box(np.array([-1.0]), np.array([1.0])),
            upper_limits=np.array([0.25]),
            iterations=2,
            limit_strategy=LimitCandidateStrategy(
                sampler=sampler, optimizer=optimizer, number_candidates=4
            ),
            exploration_strategy=ExplorationCandidateStrategy(
                sampler=sampler, optimizer=optimizer, number_candidates=4
            ),
            pure_exploration_cadence=2,
            allow_repeated_evaluations=True,
            rng=np.random.default_rng(8),
        )
        self.assertEqual(
            [record.mode for record in result.iterations],
            [CandidateMode.LIMIT, CandidateMode.EXPLORATION],
        )
        # Sample response limits at every iteration. Add exploration at its interval.
        # Explore both the feasible region and the region above the upper limit.
        for record in result.iterations:
            self.assertTrue(set(record.selected_designs[:, 0]) <= {-0.75, -0.5, 0.5, 0.75})
            self.assertIn(0.5, np.abs(record.selected_designs[:, 0]))
            np.testing.assert_allclose(
                record.selected_measures, record.selected_designs**2, atol=1e-12
            )
        self.assertIn(0.75, np.abs(result.iterations[1].selected_designs[:, 0]))
        retained = np.vstack(
            (
                np.array([[-1.0], [0.0], [1.0]]),
                *(record.selected_designs for record in result.iterations),
            )
        )
        np.testing.assert_allclose(result.design_samples, retained, atol=1e-12)
        np.testing.assert_allclose(result.measures, result.design_samples**2, atol=1e-12)

    def test_uncertainty_threshold_matches_single_observed_error_score(self) -> None:
        """One observed classification error sets the threshold to its absolute predicted score.

        Calibration uses the maximum absolute predicted score among all observed errors.
        This fixture has one error, so its score defines the complete observed error envelope.
        The threshold describes checked rows and does not certify unchecked predictions.
        """
        model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.zeros((2, 1), dtype=float))
        result = validate_uncertainty_threshold(
            model,
            np.array([[0.0], [0.5], [1.0]]),
            np.array([[0.0], [1.0], [0.0]]),
            upper_limits=np.array([0.5]),
        )
        self.assertEqual(np.count_nonzero(result.is_misclassified), 1)
        self.assertAlmostEqual(result.threshold, 1.0)

    def test_optional_svm_training_handles_two_and_one_class_data(self) -> None:
        """Two-class labels and one-class inlier/outlier decisions retain their meaning."""
        designs = np.array([[-2.0], [-1.0], [1.0], [2.0]])
        labels = np.array([False, False, True, True])
        two_class = train_svm_classifier(designs, labels, two_class_options={"C": 10.0})
        prediction = two_class.predict(designs)
        np.testing.assert_array_equal(prediction.labels, labels)
        one_class = train_svm_classifier(
            np.array([[-2.0], [-1.75], [-1.5], [-1.25], [-1.0]]),
            np.zeros(5, dtype=bool),
            one_class_options={"nu": 0.1, "gamma": 1.0},
        )
        self.assertTrue(one_class.is_one_class)
        one_prediction = one_class.predict(np.array([[-1.5], [10.0]]))
        np.testing.assert_array_equal(one_prediction.labels, [False, True])
        self.assertGreater(one_prediction.boundary_distance[0], 0.0)
        self.assertLess(one_prediction.boundary_distance[1], 0.0)


if __name__ == "__main__":
    unittest.main()
