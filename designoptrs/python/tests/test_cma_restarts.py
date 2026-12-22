# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check covariance matrix adaptation restarts across the native Python interface."""

import unittest
from typing import cast

from designoptrs import DesignBox, covariance_matrix_adaptation, optimize_population_domain, solve
from designoptrs.contracts import CovarianceMatrixAdaptationOptions, FeasiblePopulationResult, FloatArray


def _sphere(point: FloatArray) -> float:
    """Return squared distance to the initial optimum."""
    return float(point @ point)


class RestartPolicies(unittest.TestCase):
    """Check policy selection and local evidence in all scalar entry points."""

    def test_summaries_reach_the_workflow(self) -> None:
        """The direct and workflow searches keep the same doubled populations and local stops."""
        bounds = DesignBox([-1], [1])
        options: CovarianceMatrixAdaptationOptions = {
            "restarts": "ipop",
            "max_restarts": 2,
            "point_tolerance": 10.0,
            "objective_tolerance": 1.0,
        }
        plain = covariance_matrix_adaptation(_sphere, [0.0], bounds, options=options)
        domain = optimize_population_domain(
            "covariance-matrix-adaptation", _sphere, bounds, initial_mean=[0.0], options=options
        )
        workflow = solve(
            _sphere, [0.0], bounds, solver="covariance-matrix-adaptation", options={"options": options}
        )
        details = cast(FeasiblePopulationResult, workflow["details"]["result"])
        runs = plain["restart_summaries"]
        self.assertEqual(runs, domain["restart_summaries"])
        self.assertEqual(runs, details["restart_summaries"])
        self.assertEqual([run["population_size"] for run in runs], [4, 8, 16])
        self.assertEqual([run["evaluations"] for run in runs], [5, 8, 16])
        self.assertTrue(all(run["status"] == "converged" for run in runs))
        self.assertEqual(workflow["status"], "max_iterations")
        self.assertFalse(workflow["success"])

    def test_invalid_restart_policy_fails_before_search(self) -> None:
        """A misspelled policy cannot silently disable restarts."""
        with self.assertRaisesRegex(ValueError, "restarts"):
            covariance_matrix_adaptation(
                _sphere, [0.0], DesignBox([-1], [1]),
                options=cast(CovarianceMatrixAdaptationOptions, {"restarts": "random"}),
            )
        with self.assertRaisesRegex(ValueError, "max_restarts"):
            covariance_matrix_adaptation(
                _sphere, [0.0], DesignBox([-1], [1]), options={"max_restarts": -1}
            )
        with self.assertRaisesRegex(TypeError, "max_restarts"):
            covariance_matrix_adaptation(
                _sphere, [0.0], DesignBox([-1], [1]), options={"max_restarts": True}
            )
