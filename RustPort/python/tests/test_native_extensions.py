"""Check native mapping, sampling, derivative, integration, and polling interfaces."""

import unittest

import numpy as np

from designopt_rust import (
    DesignBox, MappedDesignEvaluator, MappingResponse, differentiate, expand_fixed_variables,
    finite_differences_coefficients, finite_differences_derivative, integrate_ode_runge_kutta,
    pattern_search, sample_full_factorial, sample_latin_hypercube, sample_rejection, score_deficits,
)
from designopt_rust.contracts import BoolArray, FloatArray


class NativeExtensionBehavior(unittest.TestCase):
    """Protect numerical behavior and result signals through installed extension boundaries."""

    def test_mapping_expands_fixed_coordinates_and_retains_explicit_rejection(self) -> None:
        """Native conversion keeps physical responses separate from signed model rejection."""
        np.testing.assert_array_equal(expand_fixed_variables([[1.0, 3.0]], [None, 2.0, None]), [[1.0, 2.0, 3.0]])

        def model(samples: FloatArray) -> MappingResponse:
            """Return the full-coordinate sum as one performance response per row."""
            return MappingResponse(np.sum(samples, axis=1, keepdims=True))

        mapped = MappedDesignEvaluator(model, fixed_coordinates=[None, 2.0, None],
            performance_policy={"upper_limit": 5.0, "normalization_factor": 1.0}, retain_diagnostics=True)
        evaluation = mapped([[1.0, 3.0]])
        np.testing.assert_array_equal(evaluation.performance_deficit, [[1.0]])
        diagnostics = mapped.diagnostics
        assert diagnostics is not None
        self.assertEqual(diagnostics["evaluations"], 1)
        self.assertEqual(diagnostics["samples"], 1)
        response = diagnostics["last_response"]
        assert response is not None
        np.testing.assert_array_equal(response.performance_measure, [[6.0]])
        mapped.set_diagnostics(False)
        self.assertIsNone(mapped.diagnostics)

        def rejected(samples: FloatArray) -> MappingResponse:
            """Return a raw positive-infinity model rejection for every row."""
            return MappingResponse(np.full((len(samples), 1), np.inf))

        rejector = MappedDesignEvaluator(rejected, performance_policy={"lower_limit": np.nan, "upper_limit": np.nan})
        self.assertTrue(np.isposinf(rejector([[0.0]]).performance_deficit[0, 0]))
        with self.assertRaises(ValueError):
            MappedDesignEvaluator(model, performance_policy={"normalize_with_measure": True})

    def test_sampling_keeps_strata_and_reports_incomplete_rejection_work(self) -> None:
        """Alternative designs preserve fixed coordinates; rejection budgets return partial evidence."""
        bounds = DesignBox([0.0, 2.0], [1.0, 2.0])
        latin = sample_latin_hypercube(bounds, 8, seed=4)
        np.testing.assert_array_equal(np.sort(np.floor(latin[:, 0] * 8)), np.arange(8))
        np.testing.assert_array_equal(latin[:, 1], np.full(8, 2.0))
        np.testing.assert_array_equal(sample_full_factorial(bounds, 2), [[0.0, 2.0], [1.0, 2.0], [0.0, 2.0], [1.0, 2.0]])

        def reject_all(samples: FloatArray) -> BoolArray:
            """Reject every proposed row with a Boolean membership vector."""
            return np.zeros(len(samples), dtype=bool)

        partial = sample_rejection(bounds, 2, reject_all, batch_size=3, max_proposals=5, retain_history=True)
        self.assertEqual(partial["samples"].shape, (0, 2))
        self.assertEqual(partial["proposals"], 5)
        self.assertEqual(partial["batches"], 2)
        self.assertEqual(partial["termination"], "proposal_budget_exhausted")
        history = partial["history"]
        assert history is not None
        self.assertEqual(history["proposals"].shape, (5, 2))
        self.assertFalse(np.any(history["accepted"]))
        labels, scores = score_deficits([[-0.5, -1.0], [3.0, 4.0]], [2.0, 1.0], good_policy="worst_case", bad_policy="worst_case")
        np.testing.assert_array_equal(labels, [True, False])
        np.testing.assert_array_equal(scores, [-0.25, 6.0])

    def test_pattern_search_reports_geometric_mesh_convergence(self) -> None:
        """A smooth scalar permits polling convergence without a gradient certificate."""
        def objective(point: FloatArray) -> float:
            """Return a finite quadratic over a one-coordinate finite box."""
            return float((point[0] - 0.25) ** 2)

        result = pattern_search(objective, [0.9], DesignBox([0.0], [1.0]), options={"complete_poll": True, "max_iterations": 200})
        self.assertTrue(result["success"])
        self.assertEqual(result["status"], "converged")
        self.assertLessEqual(result["final_mesh_size"], 1e-6)
        self.assertEqual(result["counts"]["gradient"], 0)
        np.testing.assert_allclose(result["point"], [0.25], atol=1e-4)

    def test_native_stencils_and_coupled_integration_keep_numerical_evidence(self) -> None:
        """Polynomial derivatives and a rotating state exercise native array and callback shapes."""
        np.testing.assert_allclose(finite_differences_coefficients([-1.0, 0.0, 1.0], 1), [-0.5, 0.0, 0.5])
        np.testing.assert_allclose(finite_differences_derivative([0.0, 1.0, 4.0, 9.0], 1.0), [0.0, 2.0, 4.0, 6.0])

        def model(samples: FloatArray) -> FloatArray:
            """Return one finite sum-of-squares response per input row."""
            return np.sum(samples**2, axis=1, keepdims=True)

        derivatives = differentiate([[0.25, -0.5]], model, order="hessian", options={"retain_diagnostics": True})
        np.testing.assert_allclose(derivatives["jacobian"], [[[0.5, -1.0]]], atol=1e-7)
        hessian = derivatives["hessian"]
        assert hessian is not None
        np.testing.assert_allclose(hessian[0, 0], 2.0 * np.eye(2), atol=1e-6)
        self.assertEqual(derivatives["termination"], "all_samples_completed")
        self.assertIsNotNone(derivatives["diagnostics"])

        def rotation(state: FloatArray, inputs: FloatArray, time: float) -> FloatArray:
            """Return the complete coupled rotation derivative at a finite state."""
            return np.array([-state[1], state[0]])

        integrated = integrate_ode_runge_kutta(rotation, [0.0, 0.05, 0.1], [1.0, 0.0], options={"method": "fourth_order", "retain_stage_history": True})
        np.testing.assert_allclose(integrated["states"][-1], [np.cos(0.1), np.sin(0.1)], atol=1e-7)
        self.assertEqual(integrated["termination"], "final_time_reached")
        self.assertEqual(integrated["evaluations"], 8)
        limited = integrate_ode_runge_kutta(rotation, [0.0, 0.1], [1.0, 0.0], options={"method": "fourth_order", "max_evaluations": 3})
        self.assertEqual(limited["termination"], "evaluation_budget_exhausted")
        np.testing.assert_array_equal(limited["states"], [[1.0, 0.0]])
        self.assertEqual(limited["evaluations"], 0)


if __name__ == "__main__":
    unittest.main()
