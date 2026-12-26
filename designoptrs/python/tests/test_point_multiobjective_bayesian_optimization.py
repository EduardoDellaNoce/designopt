# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Bayesian tradeoff search and fitted models through the native Python binding."""

import unittest

import numpy as np

from designoptrs import ConstraintResiduals, DesignBox, multiobjective_bayesian_optimization
from designoptrs.contracts import FloatArray, MultiobjectiveBayesianIteration


class MultiobjectiveBayesianOptimization(unittest.TestCase):
    """Check acquisition diagnostics, budget stops and callback exceptions."""

    def test_denied_check_preserves_the_observed_archive_and_progress(self) -> None:
        """A missing final check must not erase the stop reason or charge denied rows."""
        seen: list[MultiobjectiveBayesianIteration] = []
        batches: list[int] = []

        def costs(points: FloatArray) -> FloatArray:
            """Record the integer input batches."""
            batches.append(len(points))
            np.testing.assert_array_equal(points, np.rint(points))
            return np.hstack((points, 2.0 - points))

        def residuals(points: FloatArray) -> list[ConstraintResiduals]:
            """Exclude the upper endpoint from the archive."""
            return [ConstraintResiduals([x - 1.0]) for x in points[:, 0]]

        def stop(step: MultiobjectiveBayesianIteration) -> bool:
            """Keep the live record for comparison with the retained record."""
            seen.append(step)
            return True

        result = multiobjective_bayesian_optimization(
            costs,
            DesignBox([0.0], [2.0]),
            initial=[[1.0], [2.0]],
            constraints=residuals,
            inequality_tolerances=[0.0],
            integer_variables=[0],
            options={
                "acquisition": "ehvi",
                "initial_evaluations": 2,
                "trial_batch_size": 3,
                "fit_hyperparameters": False,
                "hypervolume_reference_point": [3.0, 3.0],
                "evaluation_budget": {"total": 6},
            },
            progress=stop,
            vectorized=True,
        )
        self.assertEqual(batches, [2, 1])
        self.assertEqual(result["status"], "max_evaluations")
        self.assertEqual(result["solver_status"], "stopped")
        self.assertFalse(result["qualification_available"])
        self.assertIsNone(result["feasible"])
        self.assertIsNone(result["final_hypervolume"])
        self.assertEqual(result["counts"]["constraints"], 3)
        self.assertEqual(result["model_fits"], 2)
        self.assertEqual(result["acquisition_rows"], 1)
        np.testing.assert_array_equal(result["pareto_designs"], [[1.0], [0.0]])
        checks = result["final_population_constraints"]
        assert checks is not None
        np.testing.assert_array_equal(checks[-1].inequality, [-1.0])
        for step in (seen[0], result["history"][0]):
            self.assertEqual(step["acquisition"], "ehvi")
            self.assertIsNone(step["weights"])
            self.assertEqual(step["training_sample_count"], 2)
            np.testing.assert_array_equal(step["nondominated"], [True, False, True])
            np.testing.assert_array_equal(step["trial_points"], [[0.0]])
            self.assertEqual(len(step["surrogates"]), 2)
            prediction = step["surrogates"][0].predict(
                step["trial_points"], uncertainty_kind="latent"
            )
            self.assertEqual(prediction["mean"].shape, (1,))
            self.assertEqual(prediction["uncertainty_kind"], "latent")

    def test_scalar_fit_diagnostics_survive_history_thinning(self) -> None:
        """Dropping ParEGO models must preserve weights, likelihoods and total work."""
        result = multiobjective_bayesian_optimization(
            lambda x: np.array([x[0], 1.0 - x[0]]),
            DesignBox([0.0], [1.0]),
            seed=7,
            options={
                "initial_evaluations": 2,
                "max_iterations": 2,
                "trial_batch_size": 5,
                "augmentation": 0.1,
                "fit_hyperparameters": False,
                "retain_surrogates": False,
                "history_limit": 1,
            },
        )
        self.assertEqual(result["seed"], 7)
        self.assertEqual(result["counts"]["subproblems"], 2)
        self.assertEqual(len(result["history"]), 1)
        step = result["history"][0]
        self.assertEqual(step["iteration"], 2)
        self.assertEqual(step["acquisition"], "parego")
        weights = step["weights"]
        assert weights is not None
        self.assertAlmostEqual(float(weights.sum()), 1.0)
        self.assertEqual(step["surrogates"], [])
        self.assertEqual(step["log_marginal_likelihoods"].shape, (1,))

    def test_sampling_validation_and_callback_exceptions(self) -> None:
        """The binding must preserve option errors and the original progress exception."""
        bounds = DesignBox([0.0], [1.0])

        def costs(point: FloatArray) -> FloatArray:
            """Return three finite objectives."""
            return np.array([point[0], 1.0 - point[0], point[0] ** 2])

        def fail(step: MultiobjectiveBayesianIteration) -> bool:
            """Identify the first invocation by its completed iteration."""
            raise LookupError(f"observer failed on step {step['iteration']}")

        with self.assertRaisesRegex(ValueError, "monte_carlo_samples"):
            multiobjective_bayesian_optimization(costs, bounds, options={"acquisition": "ehvi"})
        with self.assertRaisesRegex(LookupError, "observer failed on step 1"):
            multiobjective_bayesian_optimization(
                costs,
                bounds,
                options={
                    "acquisition": "ehvi",
                    "initial_evaluations": 2,
                    "trial_batch_size": 3,
                    "fit_hyperparameters": False,
                    "monte_carlo_samples": 20,
                },
                progress=fail,
            )
