# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check observations and trial evidence across the sequential solver bindings."""

from __future__ import annotations

import unittest
from typing import cast

import numpy as np

from designoptrs import (
    ConstraintResiduals,
    PointBounds,
    radial_basis_optimization,
    random_forest_optimization,
    solve,
    tree_parzen_estimator,
)
from designoptrs.contracts import (
    FloatArray,
    RadialBasisIteration,
    RadialBasisResult,
    RandomForestResult,
    SolverName,
    TreeParzenEstimatorResult,
)


class SequentialModelTests(unittest.TestCase):
    """Check standalone and workflow calls with supplied starting designs."""

    def test_radial_progress_and_constraint_witness(self) -> None:
        """A callback stop keeps the accepted residuals even with no retained history."""
        steps: list[RadialBasisIteration] = []

        def observe(step: RadialBasisIteration) -> bool:
            steps.append(step)
            return True

        def residuals(points: FloatArray) -> list[ConstraintResiduals]:
            return [ConstraintResiduals([x - 1.0]) for x in points[:, 0]]

        result = radial_basis_optimization(
            lambda points: points[:, 0],
            PointBounds([0.0], [1.0]),
            initial_design=[[0.0], [0.5], [1.0]],
            constraints=residuals,
            inequality_tolerances=[0.0],
            options={
                "initial_evaluations": 3,
                "candidate_count": 8,
                "candidates": "dycors",
                "evaluation": {"inequality_lagrange": -1.5},
                "retain_history": False,
            },
            progress=observe,
            vectorized=True,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["history"], [])
        self.assertEqual(len(steps), 1)
        np.testing.assert_allclose(steps[0]["loo_errors"], 0.0, atol=1e-13)
        self.assertEqual(result["counts"]["total"], 8)
        self.assertEqual(result["acquisition_rows"], 8)
        np.testing.assert_array_equal(result["observed_values"][:3], [1.5, 1.25, 1.0])
        np.testing.assert_array_equal(result["point"], [1.0])
        witness = result["final_constraints"]
        assert witness is not None
        np.testing.assert_array_equal(witness.inequality, [0.0])

    def test_parzen_integer_projection_and_candidate_selection(self) -> None:
        """The recorded trial must match the largest retained log ratio."""
        result = tree_parzen_estimator(
            lambda point: float(point[0]),
            PointBounds([0.0], [3.0]),
            initial_design=[[2.9], [0.1], [1.9]],
            integer_variables=[0],
            options={
                "n_startup": 3,
                "n_candidates": 7,
                "multivariate": False,
                "max_iterations": 1,
                "seed": 12,
            },
        )
        self.assertEqual(result["model_fits"], 2)
        np.testing.assert_array_equal(result["observed_values"][:3], [3.0, 0.0, 2.0])
        trial = result["history"][0]
        np.testing.assert_array_equal(trial["ranked_indices"], [1, 2, 0])
        self.assertEqual(trial["split_index"], 1)
        candidates = trial["candidate_points"]
        scores = trial["log_ratios"]
        assert candidates is not None and scores is not None
        self.assertEqual(candidates.shape, (7, 1))
        np.testing.assert_array_equal(candidates, np.rint(candidates))
        self.assertEqual(trial["trial_index"], int(np.argmax(scores)))
        np.testing.assert_array_equal(trial["trial_point"], candidates[trial["trial_index"]])

    def test_forest_skips_predictions_on_random_trials(self) -> None:
        """An unmodeled trial must not inherit a prediction from the previous trial."""
        result = random_forest_optimization(
            lambda point: float(point[0]),
            PointBounds([0.0], [4.0]),
            initial_design=[1.7],
            integer_variables=[0],
            options={
                "initial_evaluations": 3,
                "max_iterations": 2,
                "random_interval": 2,
                "n_trees": 4,
                "random_candidates": 6,
                "local_starts": 1,
                "local_steps": 1,
            },
        )
        self.assertEqual(result["initial_objective_value"], 2.0)
        self.assertEqual(result["model_fits"], 1)
        self.assertEqual(result["initial_rng_state"]["word_pos"], 0)
        modeled, random = result["history"]
        self.assertIsNotNone(modeled["expected_improvement"])
        self.assertEqual(random["source"], "random")
        self.assertIsNone(random["predicted_mean"])
        self.assertIsNone(random["predicted_standard_deviation"])
        self.assertIsNone(random["expected_improvement"])
        self.assertEqual(random["acquisition_rows"], 0)

    def test_workflow_budget_limits_initial_observations(self) -> None:
        """All three workflow variants must expose the actual starting data after a budget stop."""
        methods: tuple[SolverName, ...] = ("radial-basis", "tree-parzen", "random-forest")
        for method in methods:
            with self.subTest(method=method):
                result = solve(
                    lambda point: float(point[0]),
                    [1.0],
                    PointBounds([0.0], [3.0]),
                    solver=method,
                    options={"seed": 9},
                    evaluation_budget=1,
                )
                self.assertEqual(result["status"], "max_evaluations")
                self.assertFalse(result["success"])
                self.assertEqual(result["details"]["kind"], method)
                record = cast(
                    RadialBasisResult | TreeParzenEstimatorResult | RandomForestResult,
                    result["details"]["result"],
                )
                self.assertEqual(record["model_fits"], 0)
                np.testing.assert_array_equal(record["observed_points"], [[1.0]])
                np.testing.assert_array_equal(record["observed_values"], [1.0])
