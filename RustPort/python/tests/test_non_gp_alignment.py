"""Protect target-aligned non-Gaussian numerical contracts through the native binding."""

from __future__ import annotations

import unittest

import numpy as np

from designopt_rust import Surrogate, regression_metrics


class NonGaussianAlignment(unittest.TestCase):
    """Check allocation limits, extreme metrics, new factory controls, and term evidence."""

    def test_polynomial_byte_budget_and_owned_overflow_errors(self) -> None:
        """Budget failures retain fitted predictions; a finite query overflow names the mean."""
        model = Surrogate("polynomial", options={"degree": 1, "maximum_feature_bytes": 88})
        model.fit([[0.0], [1.0]], [[1.0], [3.0]])
        baseline = model.predict([[0.0], [1.0]]).mean.copy()
        with self.assertRaisesRegex(ValueError, "maximum_feature_bytes"):
            model.update([[2.0]], [[5.0]])
        np.testing.assert_array_equal(model.predict([[0.0], [1.0]]).mean, baseline)
        linear = Surrogate()
        linear.fit([[0.0], [1.0]], [[0.0], [2.0]])
        with self.assertRaisesRegex(RuntimeError, "prediction mean is not finite.*float64"):
            linear.predict([[np.finfo(np.float64).max]])

    def test_large_metric_weights_keep_rmse_and_documented_infinite_mse(self) -> None:
        """Large finite weights normalize safely and large residual squares do not invalidate RMSE."""
        result = regression_metrics([[1e200], [3e200]], [[1.5e200], [2.5e200]], weights=[1e308, 1e308])
        np.testing.assert_allclose(result["rmse"] / 1e200, [0.5], rtol=1e-14)
        np.testing.assert_allclose(result["r_squared"], [0.75], rtol=1e-14)
        self.assertTrue(np.isposinf(result["mse"][0]))

    def test_custom_nonlinear_callback_requires_parameters_at_construction(self) -> None:
        """A custom formula has no defined automatic parameter seed."""
        with self.assertRaisesRegex(ValueError, "initial_parameters"):
            Surrogate("nonlinear", response=lambda parameters, designs: parameters[0] * designs[:, 0])

    def test_new_kernel_is_distinct_from_ridge_and_exposes_weighted_geometry(self) -> None:
        """Zero-weight rows do not change random-feature defaults or predictions; original retained rows remain visible."""
        x = np.arange(9.0)[:, None]
        y = (x / 8.0) ** 2
        plain = Surrogate("random-feature-kernel", options={"n_components": 8})
        plain.fit(x, y)
        padded = Surrogate("random-feature-kernel", options={"n_components": 8})
        padded.fit(np.vstack((x, [[20.0]])), np.vstack((y, [[100.0]])), weights=[1.0] * 9 + [0.0])
        np.testing.assert_array_equal(plain.predict([[0.5], [4.5]]).mean, padded.predict([[0.5], [4.5]]).mean)
        evidence = padded.diagnostics
        assert evidence is not None and evidence["kind"] == "random-feature-kernel"
        np.testing.assert_allclose(evidence["center"], [4.0])
        np.testing.assert_allclose(evidence["scale"], [np.sqrt(7.5)])
        training = padded.training_data
        assert training is not None
        self.assertEqual(training["samples"].shape[0], 10)
        self.assertEqual(Surrogate("kernel-ridge").kind, "kernel-ridge")
        factory = Surrogate("regression-factory", options={"family": "svm", "search": "none"})
        factory.fit([[0.0], [0.5], [1.0], [1.5]], [[0.0], [0.5], [1.0], [1.5]])
        self.assertEqual(factory.predict([[0.5]]).mean.shape, (1, 1))

    def test_factory_one_fit_and_stepwise_term_interfaces(self) -> None:
        """Explicit no-search settings run once; hierarchical terms replace removed feature-count controls."""
        factory = Surrogate("regression-factory", options={"family": "regression-tree", "search": "none"})
        factory.fit([[0.0], [1.0], [2.0]], [[0.0], [1.0], [4.0]])
        evidence = factory.diagnostics
        assert evidence is not None and evidence["kind"] == "regression-factory"
        self.assertEqual(evidence["model_fits"], 1)
        self.assertIsNone(evidence["outputs"][0]["selected_mean_squared_error"])
        x = np.arange(10.0)[:, None]
        stepwise = Surrogate("stepwise-linear", options={"upper": "linear", "retain_history": True})
        stepwise.fit(x, 1.0 + 2.0 * x)
        self.assertEqual(stepwise.selected_terms, [[[0]]])
        self.assertEqual(stepwise.term_names, [["x1"]])
        coefficients = stepwise.term_coefficients
        assert coefficients is not None
        np.testing.assert_allclose(coefficients[0], [1.0, 2.0], atol=1e-12)
        with self.assertRaisesRegex(ValueError, "unknown stepwise_linear option"):
            Surrogate("stepwise-linear", options={"number_features": 1})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
