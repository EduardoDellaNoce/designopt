"""Test fitted-state preservation after failed surrogate updates.

Inject invalid callbacks, optimizer failures, and estimator uncertainty errors.
Earlier public predictions must remain usable when a replacement fit cannot complete.

unittest.TestCase groups tests with optional setUp preparation and tearDown cleanup
before and after each test.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np

from designopt.surrogate import (
    CascadeForwardSurrogate,
    GaussianProcessSurrogate,
    NonlinearSurrogate,
    SklearnRegressorSurrogate,
)


class _BuggyUncertaintyRegressor:
    """Estimator with copyable settings and a deliberate uncertainty calculation error."""

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return the empty constructor parameter set required for cloning."""

        del deep
        return {}

    def fit(self, design_samples: np.ndarray, measures: np.ndarray) -> _BuggyUncertaintyRegressor:
        """Accept training data for the adapter capability regression."""

        del design_samples, measures
        return self

    def predict(self, design_samples: np.ndarray, *, return_std: bool = False) -> np.ndarray:
        """Raise TypeError only while computing requested uncertainty."""

        if return_std:
            raise TypeError("estimator uncertainty bug")
        return np.zeros(design_samples.shape[0])


class _MeanOnlyRegressor:
    """Estimator with copyable constructor settings that provides means without uncertainty."""

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return the empty constructor parameter set required for cloning."""

        del deep
        return {}

    def fit(self, design_samples: np.ndarray, measures: np.ndarray) -> _MeanOnlyRegressor:
        """Accept training data for the adapter capability regression."""

        del design_samples, measures
        return self

    def predict(self, design_samples: np.ndarray) -> np.ndarray:
        """Return one deterministic (reproducible for the same inputs) mean per query row."""

        return np.zeros(design_samples.shape[0])


class SurrogateStateValidationRemediationTests(unittest.TestCase):
    """Check covariance, complete fitted-state replacement, and optimizer outcomes."""

    def test_callable_gp_uses_its_nonstationary_self_diagonal(self) -> None:
        """Far-field posterior variance approaches the callable kernel prior.

        A kernel calculates covariance or similarity between designs.
        """

        def scaled_kernel(
            left: np.ndarray,
            right: np.ndarray,
            length_scale: np.ndarray,
        ) -> np.ndarray:
            """Return a positive-semidefinite radial basis function (RBF) with a nonconstant
            diagonal.

            The kernel depends on absolute position, not only coordinate separation;
            this is nonstationarity. Positive semidefiniteness means every weighted
            combination has nonnegative variance.
            """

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

    def test_nonlinear_refit_failure_preserves_prior_predictions(self) -> None:
        """A later-output failure cannot partially commit a replacement fit."""

        x = np.linspace(-1.0, 1.0, 7)[:, None]
        y = np.column_stack((1.0 + x[:, 0], 2.0 - x[:, 0]))
        model = NonlinearSurrogate(fit_failure_action="error").fit(x, y)
        previous_prediction = model.predict(x).mean.copy()
        previous_designs = model.design_samples.copy()
        previous_measures = model.measures.copy()
        model.initial_parameters = (np.array([3.0, 1.0, 0.0]), np.array([4.0, -1.0, 0.0]))
        completed_responses: list[np.ndarray] = []

        def optimizer(
            residual: Callable[[np.ndarray], np.ndarray], initial: np.ndarray, **options: object
        ) -> object:
            """Accept the first controlled response and reject the later output."""
            del options
            if initial[0] == 4.0:
                raise RuntimeError("later-output failure")
            completed_responses.append(residual(initial))
            return SimpleNamespace(success=True, x=initial.copy(), message="")

        model.optimizer = optimizer
        with self.assertRaisesRegex(RuntimeError, "later-output"):
            model.fit(x + 0.1, y + 0.1)
        self.assertTrue(completed_responses)
        np.testing.assert_allclose(completed_responses[0], 2.0, atol=1e-12)
        np.testing.assert_allclose(model.design_samples, previous_designs, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(model.measures, previous_measures, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(model.predict(x).mean, previous_prediction, atol=1e-10)

    def test_malformed_nonlinear_refit_response_preserves_prior_predictions(self) -> None:
        """Invalid callback shapes reject a refit without losing either prior output."""
        x = np.linspace(-1.0, 1.0, 7)[:, None]
        y = np.column_stack((1.0 + x[:, 0], 2.0 - x[:, 0]))
        model = NonlinearSurrogate(fit_failure_action="error").fit(x, y)
        previous_prediction = model.predict(x).mean.copy()
        model.initial_parameters = np.ones(3)
        model.model_function = lambda parameters, samples: np.zeros(1)
        with self.assertRaisesRegex(ValueError, "model_function"):
            model.fit(x + 0.1, y + 0.1)
        np.testing.assert_allclose(model.predict(x).mean, previous_prediction, atol=1e-10)

    def test_failed_initial_nonlinear_fit_remains_unfitted(self) -> None:
        """All-or-nothing fitting also protects the initially empty state."""

        failed = SimpleNamespace(success=False, x=np.zeros(3), message="fit failed")
        model = NonlinearSurrogate(
            initial_parameters=np.ones(3),
            fit_failure_action="error",
            optimizer=lambda *args, **kwargs: failed,
        )
        with self.assertRaisesRegex(RuntimeError, "fit failed"):
            model.fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
        with self.assertRaises(RuntimeError):
            model.predict([[0.5]])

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
        model = GaussianProcessSurrogate(optimizer=lambda *args, **kwargs: failed).fit(
            np.arange(5, dtype=float)[:, None],
            np.arange(5, dtype=float),
        )
        self.assertEqual(model.used_fallback, (True,))
        self.assertEqual(model.fit_failure_kinds, ("convergence",))
        assert model.fit_failures[0] is not None
        self.assertIn("did not converge", model.fit_failures[0])
        self.assertTrue(np.all(np.isfinite(model.predict([[2.5]]).mean)))

    def test_gp_refit_failure_preserves_prior_predictions(self) -> None:
        """A failed replacement Gaussian process (GP) fit cannot corrupt a usable fitted model."""

        x = np.linspace(-1.0, 1.0, 7)[:, None]
        y = np.sin(x)
        model = GaussianProcessSurrogate(
            optimize_hyperparameters=False,
            fit_failure_action="error",
        ).fit(x, y)
        previous_designs = model.design_samples.copy()
        previous_measures = model.measures.copy()
        previous_prediction = model.predict(x).mean.copy()

        def invalid_kernel(*args: object) -> np.ndarray:
            """Simulate a covariance evaluation that cannot be factorized."""
            raise np.linalg.LinAlgError("replacement covariance failed")

        model.kernel = invalid_kernel
        with self.assertRaises(RuntimeError):
            model.fit(x + 0.1, y + 0.1)
        np.testing.assert_allclose(model.design_samples, previous_designs, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(model.measures, previous_measures, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(model.predict(x).mean, previous_prediction)

    def test_cascade_abnormal_optimizer_stop_does_not_commit_partial_state(self) -> None:
        """An abnormal optimizer stop raises and preserves a prior network."""

        x = np.linspace(-1.0, 1.0, 9)[:, None]
        y = x**2
        model = CascadeForwardSurrogate(
            hidden_layer_sizes=(3,),
            maximum_iterations=100,
            random_state=9,
        ).fit(x, y)
        previous_prediction = model.predict(x).mean.copy()
        failed = SimpleNamespace(
            success=False,
            status=2,
            x=np.zeros(1),
            fun=1.0,
            message="abnormal termination in line search",
        )
        model.optimizer = lambda *args, **kwargs: failed
        model.activation = "relu"
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            model.fit(x + 0.1, y + 0.1)
        np.testing.assert_allclose(model.predict(x).mean, previous_prediction)

    def test_cascade_iteration_limit_keeps_finite_weights_and_records_the_stop(self) -> None:
        """Two L-BFGS-B iterations stop at the limit; the default policy keeps that network."""

        x = np.linspace(-1.0, 1.0, 9)[:, None]
        y = x**2
        model = CascadeForwardSurrogate(
            hidden_layer_sizes=(3,), maximum_iterations=2, random_state=9
        ).fit(x, y)
        self.assertEqual(model.fit_failure_kinds, ("convergence",))
        self.assertIsNotNone(model.fit_failures[0])
        self.assertTrue(np.all(np.isfinite(model.predict(x).mean)))

    def test_cascade_iteration_limit_raises_under_the_error_policy(self) -> None:
        """The error policy rejects a limit-stopped refit and keeps the prior network."""

        x = np.linspace(-1.0, 1.0, 9)[:, None]
        y = x**2
        model = CascadeForwardSurrogate(
            hidden_layer_sizes=(3,), maximum_iterations=100, random_state=9
        ).fit(x, y)
        previous_prediction = model.predict(x).mean.copy()
        model.maximum_iterations = 2
        model.nonconvergence = "error"
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            model.fit(x + 0.1, y + 0.1)
        np.testing.assert_allclose(model.predict(x).mean, previous_prediction)

    def test_sklearn_uncertainty_detection_does_not_mask_type_errors(self) -> None:
        """If uncertainty support is absent, return no deviation. Propagate estimator errors."""

        x = np.array([[0.0], [1.0]])
        y = np.array([0.0, 1.0])
        mean_only = SklearnRegressorSurrogate(_MeanOnlyRegressor()).fit(x, y).predict(x)
        self.assertIsNone(mean_only.standard_deviation)
        buggy = SklearnRegressorSurrogate(_BuggyUncertaintyRegressor()).fit(x, y)
        with self.assertRaisesRegex(TypeError, "uncertainty bug"):
            buggy.predict(x)


if __name__ == "__main__":
    unittest.main()
