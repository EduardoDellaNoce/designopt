"""Protect native structural response, regression lifecycle, and uncertainty signals."""

import unittest

import numpy as np

from designoptrs import (
    Surrogate, TrussDesignRejected, TrussModel, analyze_truss, prepare_truss_geometry,
)


class NativeEngineeringBehavior(unittest.TestCase):
    """Check accepted structural responses and native multi-output model behavior."""

    def test_sparse_truss_solves_a_bar_and_distinguishes_structural_rejection(self) -> None:
        """A supported bar matches axial elasticity and reuses only geometric evidence."""
        model = TrussModel([[0.0], [2.0]], [[0, 1]], 3.0, 4.0, [[0.0], [0.006]], [[0.0], [np.nan]])
        geometry = prepare_truss_geometry(model)
        result = analyze_truss(model, geometry, keep_diagnostics=True)
        np.testing.assert_allclose(result["displacements"], [[0.0], [0.001]], atol=1e-14)
        np.testing.assert_allclose(result["reactions"], [[-0.006], [0.0]], atol=1e-14)
        np.testing.assert_allclose(result["axial_force"], [0.006], atol=1e-14)
        self.assertLessEqual(result["equilibrium_backward_error"], 1e-8)
        diagnostics = result["diagnostics"]
        assert diagnostics is not None
        self.assertTrue(diagnostics["rigidity_reused"])
        changed = model.with_properties_and_loads(6.0, 4.0, [[0.0], [0.006]])
        np.testing.assert_allclose(analyze_truss(changed, geometry)["displacements"], [[0.0], [0.0005]], atol=1e-14)
        mechanism = TrussModel([[0.0, 0.0], [1.0, 0.0]], [[0, 1]], 1.0, 1.0, [[0.0, 0.0], [0.0, 1.0]], [[0.0, 0.0], [np.nan, np.nan]])
        with self.assertRaises(TrussDesignRejected):
            analyze_truss(mechanism)
        with self.assertRaises(TypeError):
            TrussModel([[0.0], [2.0]], [[0.0, 1.5]], 3.0, 4.0, [[0.0], [0.006]], [[0.0], [np.nan]])

    def test_estimated_truss_condition_is_a_named_lower_bound_with_the_same_response(self) -> None:
        """The Hager-Higham estimate bounds the exact condition from below and names its method.

        Regression: a binding that ignores condition_method, a result without the method name, an
        estimate above the exact value, or an unknown method name accepted as the default.
        """
        bars = 30
        positions = np.arange(bars + 1, dtype=float).reshape(-1, 1)
        connectivity = np.column_stack([np.arange(bars), np.arange(1, bars + 1)])
        supports = np.full((bars + 1, 1), np.nan)
        supports[0, 0] = 0.0
        forces = np.zeros((bars + 1, 1))
        forces[-1, 0] = 1.0
        model = TrussModel(positions, connectivity, 1.0, np.linspace(1.0, 4.0, bars), forces, supports)
        exact = analyze_truss(model)
        estimate = analyze_truss(model, condition_method="hager-higham-estimate")
        self.assertEqual(exact["condition_method"], "exact")
        self.assertEqual(estimate["condition_method"], "hager-higham-estimate")
        self.assertLessEqual(1.0, estimate["conditioning_estimate"])
        self.assertLessEqual(estimate["conditioning_estimate"], exact["conditioning_estimate"] * (1.0 + 1e-12))
        np.testing.assert_array_equal(estimate["displacements"], exact["displacements"])
        with self.assertRaises(ValueError):
            analyze_truss(model, condition_method="estimate")

    def test_surrogate_fit_lifecycle_keeps_unavailable_uncertainty_and_previous_fit(self) -> None:
        """Linear fitting filters paired rows and preserves its last successful native state."""
        model = Surrogate("linear")
        self.assertIsNone(model.training_data)
        model.fit([[0.0], [1.0], [2.0], [np.nan]], [[1.0], [3.0], [5.0], [7.0]])
        prediction = model.predict([[3.0]])
        np.testing.assert_allclose(prediction.mean, [[7.0]], atol=1e-12)
        self.assertIsNone(prediction.standard_deviation)
        self.assertIsNone(prediction.uncertainty_kind)
        self.assertEqual(prediction.select([]).mean.shape, (1, 0))
        training = model.training_data
        assert training is not None
        self.assertEqual(training["accepted_rows"], [0, 1, 2])
        self.assertEqual(training["discarded_rows"], 1)
        with self.assertRaises(ValueError):
            model.fit([[np.nan]], [[1.0]])
        np.testing.assert_allclose(model.predict([[3.0]]).mean, [[7.0]], atol=1e-12)
        model.update([[3.0]], [[7.0]])
        np.testing.assert_allclose(model.predict([[4.0]]).mean, [[9.0]], atol=1e-12)
        self.assertIsNotNone(model.coefficients)
        self.assertIsNotNone(model.diagnostics)

    def test_native_model_families_preserve_their_prediction_uncertainty_conventions(self) -> None:
        """Polynomial and radial models lack uncertainty; Gaussian response variance includes noise."""
        polynomial = Surrogate("polynomial", options={"degree": 2})
        polynomial.fit([[0.0], [1.0], [2.0]], [[0.0], [1.0], [4.0]])
        np.testing.assert_allclose(polynomial.predict([[0.5]]).mean, [[0.25]], atol=1e-12)
        self.assertIsNone(polynomial.predict([[0.5]]).standard_deviation)
        radial = Surrogate("radial-basis", options={"standardize": False})
        radial.fit([[0.0], [1.0], [2.0]], [[0.0], [1.0], [4.0]])
        np.testing.assert_allclose(radial.predict([[0.0], [1.0], [2.0]]).mean, [[0.0], [1.0], [4.0]], atol=1e-9)
        gaussian = Surrogate("gaussian-process", options={
            "kernel_candidates": None, "basis_candidates": None,
            "optimize_hyperparameters": False, "standardize": False,
            "noise_standard_deviation": 0.01,
            # Fixed noise remains subject to its lower bound, including when optimization is disabled.
            "noise_standard_deviation_lower_bound": 0.01,
        })
        gaussian.fit([[0.0], [1.0], [2.0]], [[0.0], [1.0], [4.0]])
        response = gaussian.predict([[0.5]])
        latent = gaussian.predict([[0.5]], latent=True)
        self.assertEqual(response.uncertainty_kind, "response")
        self.assertEqual(latent.uncertainty_kind, "latent")
        response_sigma = response.standard_deviation
        latent_sigma = latent.standard_deviation
        assert response_sigma is not None and latent_sigma is not None
        np.testing.assert_allclose(response_sigma**2 - latent_sigma**2, [[1e-4]], atol=1e-12)
        self.assertIsNotNone(gaussian.fitted_noise_standard_deviation)
        self.assertIsNotNone(gaussian.fitted_length_scales)
        diagnostics = gaussian.diagnostics
        assert diagnostics is not None
        self.assertEqual(diagnostics["kind"], "gaussian-process")


if __name__ == "__main__":
    unittest.main()
