"""Regression and failure-injection tests for surrogate fitted-state contracts.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from designopt.surrogate import (
    CascadeForwardSurrogate,
    GaussianProcessSurrogate,
    NonlinearSurrogate,
    SklearnRegressorSurrogate,
)


class _BuggyUncertaintyRegressor:
    """Minimal cloneable estimator whose uncertainty path has an internal bug."""

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return the empty constructor parameter set required for cloning."""

        del deep
        return {}

    def fit(self, design_samples: np.ndarray, measures: np.ndarray) -> _BuggyUncertaintyRegressor:
        """Accept training data for the adapter capability regression."""

        del design_samples, measures
        return self

    def predict(self, design_samples: np.ndarray, *, return_std: bool = False) -> np.ndarray:
        """Raise a genuine TypeError only while computing requested uncertainty."""

        if return_std:
            raise TypeError("estimator uncertainty bug")
        return np.zeros(design_samples.shape[0])


class _MeanOnlyRegressor:
    """Minimal cloneable estimator that declares no uncertainty capability."""

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return the empty constructor parameter set required for cloning."""

        del deep
        return {}

    def fit(self, design_samples: np.ndarray, measures: np.ndarray) -> _MeanOnlyRegressor:
        """Accept training data for the adapter capability regression."""

        del design_samples, measures
        return self

    def predict(self, design_samples: np.ndarray) -> np.ndarray:
        """Return one deterministic mean per query row."""

        return np.zeros(design_samples.shape[0])


class SurrogateStateValidationRemediationTests(unittest.TestCase):
    """Exercise corrected covariance, transaction, and optimizer outcomes."""

    def test_callable_gp_uses_its_nonstationary_self_diagonal(self) -> None:
        """Far-field posterior variance approaches the callable kernel prior."""

        def scaled_kernel(
            left: np.ndarray,
            right: np.ndarray,
            length_scale: np.ndarray,
        ) -> np.ndarray:
            """Return a positive-semidefinite RBF with a nonconstant diagonal."""

            distance = (left[:, None, :] - right[None, :, :]) / length_scale
            correlation = np.exp(-0.5 * np.sum(distance**2, axis=2))
            left_scale = np.sqrt(4.0 + left[:, 0] ** 2)
            right_scale = np.sqrt(4.0 + right[:, 0] ** 2)
            return left_scale[:, None] * correlation * right_scale[None, :]

        model = GaussianProcessSurrogate(
            kernel=scaled_kernel,
            basis="zero",
            length_scale=0.25,
            noise=1e-10,
            standardize=False,
            optimize_hyperparameters=False,
            fit_failure_action="error",
        ).fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
        prediction = model.predict(np.array([[20.0]]))
        assert prediction.standard_deviation is not None
        self.assertAlmostEqual(prediction.standard_deviation[0, 0] ** 2, 404.0, places=8)

    def test_nonlinear_refit_failure_preserves_the_exact_prior_state(self) -> None:
        """A later-output failure cannot partially commit a replacement fit."""

        x = np.linspace(-1.0, 1.0, 7)[:, None]
        y = np.column_stack((1.0 + x[:, 0], 2.0 - x[:, 0]))
        model = NonlinearSurrogate(fit_failure_action="error").fit(x, y)
        previous_designs = model.design_samples
        previous_measures = model.measures
        previous_parameters = model.parameters
        previous_prediction = model.predict(x).mean.copy()
        first_result = SimpleNamespace(
            success=True,
            x=previous_parameters[0].copy(),
            message="converged",
        )
        with (
            patch(
                "designopt.surrogate.nonlinear_models.least_squares",
                side_effect=(first_result, RuntimeError("second output failed")),
            ),
            self.assertRaisesRegex(RuntimeError, "second output failed"),
        ):
            model.fit(x + 0.1, y + 0.1)
        self.assertIs(model.design_samples, previous_designs)
        self.assertIs(model.measures, previous_measures)
        self.assertIs(model.parameters, previous_parameters)
        np.testing.assert_allclose(model.predict(x).mean, previous_prediction)

    def test_failed_initial_nonlinear_fit_remains_unfitted(self) -> None:
        """Transactional fitting also protects the initially empty state."""

        model = NonlinearSurrogate(
            initial_parameters=np.ones(3),
            fit_failure_action="error",
        )
        with (
            patch(
                "designopt.surrogate.nonlinear_models.least_squares",
                side_effect=RuntimeError("fit failed"),
            ),
            self.assertRaisesRegex(RuntimeError, "fit failed"),
        ):
            model.fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
        self.assertIsNone(model.design_samples)
        self.assertIsNone(model.measures)
        self.assertEqual(model.parameters, ())
        self.assertEqual(model.used_fallback, ())

    def test_gp_configuration_errors_and_nonconvergence_are_distinct(self) -> None:
        """Bad methods raise early while completed failures use explicit fallback metadata."""

        with self.assertRaisesRegex(ValueError, "optimizer_method"):
            GaussianProcessSurrogate(optimizer_method="not-a-scipy-method")
        with self.assertRaisesRegex(TypeError, "optimizer_options"):
            GaussianProcessSurrogate(optimizer_options=[])  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "least_squares_options"):
            NonlinearSurrogate(least_squares_options={"not_an_option": 1})

        failed = SimpleNamespace(
            success=False,
            x=np.zeros(2),
            fun=1.0,
            message="iteration limit reached",
        )
        with patch("designopt.surrogate.gaussian_process.minimize", return_value=failed):
            model = GaussianProcessSurrogate().fit(
                np.arange(5, dtype=float)[:, None],
                np.arange(5, dtype=float),
            )
        self.assertEqual(model.used_fallback, (True,))
        self.assertEqual(model.fit_failure_kinds, ("convergence",))
        assert model.fit_failures[0] is not None
        self.assertIn("did not converge", model.fit_failures[0])
        self.assertTrue(np.all(np.isfinite(model.predict([[2.5]]).mean)))

    def test_gp_refit_failure_preserves_the_exact_prior_state(self) -> None:
        """A failed replacement GP fit cannot corrupt a usable fitted model."""

        x = np.linspace(-1.0, 1.0, 7)[:, None]
        y = np.sin(x)
        model = GaussianProcessSurrogate(
            optimize_hyperparameters=False,
            fit_failure_action="error",
        ).fit(x, y)
        previous_designs = model.design_samples
        previous_measures = model.measures
        previous_factor = model._factor
        previous_prediction = model.predict(x).mean.copy()
        with (
            patch.object(
                GaussianProcessSurrogate,
                "_fit_configuration",
                side_effect=np.linalg.LinAlgError("replacement covariance failed"),
            ),
            self.assertRaisesRegex(RuntimeError, "Gaussian-process fitting failed"),
        ):
            model.fit(x + 0.1, y + 0.1)
        self.assertIs(model.design_samples, previous_designs)
        self.assertIs(model.measures, previous_measures)
        self.assertIs(model._factor, previous_factor)
        np.testing.assert_allclose(model.predict(x).mean, previous_prediction)

    def test_cascade_nonconvergence_does_not_commit_partial_state(self) -> None:
        """An unsuccessful optimizer result raises and preserves a prior network."""

        x = np.linspace(-1.0, 1.0, 9)[:, None]
        y = x**2
        model = CascadeForwardSurrogate(
            hidden_layer_sizes=(3,),
            maximum_iterations=100,
            random_state=9,
        ).fit(x, y)
        previous_designs = model.design_samples
        previous_weights = model.hidden_weights
        previous_result = model.optimization_result
        previous_prediction = model.predict(x).mean.copy()
        failed = SimpleNamespace(
            success=False,
            x=np.zeros(1),
            fun=1.0,
            message="iteration limit reached",
        )
        with (
            patch("designopt.surrogate.cascade_models.minimize", return_value=failed),
            self.assertRaisesRegex(RuntimeError, "did not converge"),
        ):
            model.fit(x + 0.1, y + 0.1)
        self.assertIs(model.design_samples, previous_designs)
        self.assertIs(model.hidden_weights, previous_weights)
        self.assertIs(model.optimization_result, previous_result)
        np.testing.assert_allclose(model.predict(x).mean, previous_prediction)

    def test_sklearn_uncertainty_detection_does_not_mask_type_errors(self) -> None:
        """Only missing capability suppresses uncertainty; estimator bugs propagate."""

        x = np.array([[0.0], [1.0]])
        y = np.array([0.0, 1.0])
        mean_only = SklearnRegressorSurrogate(_MeanOnlyRegressor()).fit(x, y).predict(x)
        self.assertIsNone(mean_only.standard_deviation)
        buggy = SklearnRegressorSurrogate(_BuggyUncertaintyRegressor()).fit(x, y)
        with self.assertRaisesRegex(TypeError, "uncertainty bug"):
            buggy.predict(x)


if __name__ == "__main__":
    unittest.main()
