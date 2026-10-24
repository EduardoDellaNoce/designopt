"""Protect native GP units, existing validation-plan reuse, and exact selection-loss errors."""

from __future__ import annotations

import unittest

import numpy as np
from numpy.typing import NDArray

from designopt_rust import Surrogate, ValidationPlan, with_gaussian_selection_loss

FloatArray = NDArray[np.float64]


class GaussianProfiledFamilies(unittest.TestCase):
    """Keep the Python boundary aligned with independent original-unit native fits."""

    def test_fitted_units_and_existing_plan_survive_copied_output_records(self) -> None:
        """The existing immutable ValidationPlan drives GP selection, and fitted diagnostics use output records."""
        plan = ValidationPlan(4, [
            {"training_indices": [1, 3], "validation_indices": [0, 2]},
            {"training_indices": [0, 2], "validation_indices": [1, 3]},
        ])
        model = Surrogate("gaussian_process", options={
            "kernel_candidates": None, "basis_candidates": ["zero", "constant"],
            "model_selection_plan": plan, "optimize_hyperparameters": False,
            "signal_standard_deviation": 2.0, "noise_standard_deviation": 0.1,
            "noise_standard_deviation_lower_bound": 0.01, "length_scales": [1.0],
        })
        model.fit([[0.0], [1.0], [2.0], [3.0]], [[0.0, 0.0], [1.0, 10.0], [0.0, 0.0], [-1.0, -10.0]])
        noise = model.fitted_noise_standard_deviation
        assert noise is not None
        np.testing.assert_allclose(noise, [0.1, 0.1])
        self.assertEqual(model.fitted_signal_standard_deviation, [2.0, 2.0])
        lengths = model.fitted_length_scales
        assert lengths is not None
        self.assertEqual(lengths.shape, (2, 1))
        diagnostics = model.diagnostics
        assert diagnostics is not None and diagnostics["kind"] == "gaussian_process"
        self.assertEqual([output["model_selection_fit_count"] for output in diagnostics["outputs"]], [4, 4])
        lengths[:] = 99.0
        np.testing.assert_array_equal(model.fitted_length_scales, [[1.0], [1.0]])

    def test_selection_loss_keeps_original_order_and_original_exception(self) -> None:
        """Loss receives complete original-order arrays; a failed replacement keeps the previous fitted model."""
        failure = LookupError("owned GP selection-loss failure")
        fail = [False]
        truth_expected = np.array([[2.0], [0.0], [3.0], [1.0]])

        def loss(truth: FloatArray, predicted: FloatArray) -> float:
            """Compare complete aligned single-output arrays, or raise the stable fixture error."""
            np.testing.assert_array_equal(truth, truth_expected)
            self.assertEqual(predicted.shape, truth.shape)
            if fail[0]:
                raise failure
            return float(np.mean((truth - predicted) ** 2))

        template = Surrogate("gaussian_process", options={
            "kernel_candidates": None, "basis_candidates": ["zero", "constant"],
            "model_selection_folds": 2, "optimize_hyperparameters": False,
        })
        model = with_gaussian_selection_loss(template, loss)
        samples = np.arange(4.0)[:, None]
        model.fit(samples, truth_expected)
        before = model.predict(samples).mean
        fail[0] = True
        with self.assertRaises(LookupError) as raised:
            model.fit(samples, truth_expected)
        self.assertIs(raised.exception, failure)
        np.testing.assert_array_equal(model.predict(samples).mean, before)


if __name__ == "__main__":
    unittest.main()
