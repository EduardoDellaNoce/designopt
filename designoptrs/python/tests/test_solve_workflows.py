"""Protect the native solve workflow, its options records, and its policy keywords at the Python boundary."""

from __future__ import annotations

from typing import cast
import unittest

import numpy as np

from designoptrs import ConstraintResiduals, DesignBox, PointBounds, solve
from designoptrs.contracts import (
    BayesianSolverOptions, FeasiblePopulationResult, FloatArray, PopulationSolverOptions, SolverName,
)

EXPECTED_DETAILS: dict[SolverName, str] = {
    "sqp": "constrained",
    "slp": "constrained",
    "augmented-lagrangian": "constrained",
    "mma": "constrained",
    "pattern-search": "pattern-search",
    "nelder-mead": "nelder-mead",
    "differential-evolution": "population",
    "particle-swarm": "population",
    "genetic-algorithm": "population",
    "covariance-matrix-adaptation": "population",
    "sampling": "population",
    "bayesian": "bayesian",
    "steepest-descent": "gradient",
    "conjugate-gradient": "gradient",
    "quasi-newton": "gradient",
    "modified-newton": "gradient",
    "limited-memory-bfgs": "limited-memory-bfgs",
    "trust-region": "trust-region",
}


def shifted_bowl(point: FloatArray) -> float:
    """Return (x0 - 0.2)^2 + (x1 + 0.1)^2, minimal at (0.2, -0.1)."""
    return float((point[0] - 0.2) ** 2 + (point[1] + 0.1) ** 2)


def loose_sum_limit(point: FloatArray) -> ConstraintResiduals:
    """Return the inequality x0 + x1 - 1.5 <= 0, inactive at the bowl minimum."""
    return ConstraintResiduals([point[0] + point[1] - 1.5])


def lower_half_cut(point: FloatArray) -> ConstraintResiduals:
    """Return the inequality 0.5 - x <= 0, active at the minimum of x."""
    return ConstraintResiduals([0.5 - point[0]])


class SolveWorkflowBehavior(unittest.TestCase):
    """Keep every native solver name, its options record, and the workflow policies reachable from Python."""

    def test_every_solver_name_runs_its_native_variant_and_keeps_the_native_record(self) -> None:
        """Each of the 18 names dispatches to its native solver and returns that solver's record in details.

        Regression: a name that reaches the wrong native variant, a wrapper record that loses its options,
        or a SolveResult without its native details or the constraint_violation evidence.
        """
        bounds = PointBounds([-1.0, -1.0], [1.0, 1.0])
        options: dict[SolverName, BayesianSolverOptions] = {
            "bayesian": {"options": {"max_iterations": 2, "initial_evaluations": 3, "trial_batch_size": 2}, "seed": 1},
        }
        for name, kind in EXPECTED_DETAILS.items():
            with self.subTest(solver=name):
                result = solve(
                    shifted_bowl, [0.5, 0.5], bounds, solver=name, options=options.get(name),
                    constraints=loose_sum_limit, evaluation_budget=400,
                )
                self.assertEqual(result["details"]["kind"], kind)
                self.assertIsNotNone(result["details"]["result"])
                self.assertEqual(result["point"].shape, (2,))
                self.assertIs(result["feasible"], True)
                self.assertEqual(result["constraint_violation"], 0.0)
                self.assertLessEqual(result["counts"]["objective"] + result["counts"]["constraints"], 400)
        local = solve(shifted_bowl, [0.5, 0.5], bounds)
        self.assertEqual(local["details"]["kind"], "constrained")
        np.testing.assert_allclose(local["point"], [0.2, -0.1], atol=1e-6)
        self.assertEqual(local["status"], "converged")
        self.assertIs(local["success"], True)

    def test_wrapper_records_reach_the_native_options_and_unknown_names_raise(self) -> None:
        """Wrapper keys carry the seed and options; unknown solvers, keys, and orphan refinement options raise.

        Regression: a silently ignored wrapper key, a seed that does not reach the native stream, or a
        refinement_options record without a refinement solver that would be an unused input.
        """
        box = DesignBox([-1.0, -1.0], [1.0, 1.0])
        record: PopulationSolverOptions = {"options": {"population": {"population_size": 6, "max_iterations": 4}}, "seed": 7}
        first = solve(shifted_bowl, np.empty((0, 2)), box, solver="differential-evolution", options=record)
        second = solve(shifted_bowl, np.empty((0, 2)), box, solver="differential-evolution", options=record)
        np.testing.assert_array_equal(first["point"], second["point"])
        self.assertEqual(cast(FeasiblePopulationResult, first["details"]["result"])["seed"], 7)
        self.assertLessEqual(first["counts"]["objective"], 6 * 5)
        with self.assertRaisesRegex(ValueError, "solver must be one of .*; got 'scipy-minimize'"):
            solve(shifted_bowl, [0.5, 0.5], box, solver="scipy-minimize")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "unknown differential-evolution solver option: population_size"):
            solve(shifted_bowl, [0.5, 0.5], box, solver="differential-evolution", options={"population_size": 6})  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "refinement_options needs a refinement solver"):
            solve(shifted_bowl, [0.5, 0.5], box, refinement_options={})

    def test_workflow_keywords_reach_the_native_logs_refinement_recovery_and_backoff(self) -> None:
        """Logs count every call, refinement keeps both phases, recovery starts feasible, and back-off tightens.

        Regression: a workflow keyword that the binding drops (the native default would run instead), a log
        that disagrees with the counts, or a recovery record that does not reach feasibility_result.
        """
        bounds = PointBounds([0.0], [1.0])
        logged = solve(lambda x: float(x[0]), [0.9], bounds, constraints=lower_half_cut, log_evaluations=True)
        objective_log, constraint_log = logged["objective_log"], logged["constraint_log"]
        assert objective_log is not None and constraint_log is not None
        self.assertEqual(objective_log["number_of_evaluations"], logged["counts"]["objective"])
        self.assertEqual(constraint_log["number_of_evaluations"], logged["counts"]["constraints"])
        self.assertIsInstance(constraint_log["values"][0][0], ConstraintResiduals)
        refined = solve(lambda x: float(x[0]), [0.9], bounds, constraints=lower_half_cut, refinement="nelder-mead")
        self.assertEqual(refined["details"]["kind"], "sequential")
        self.assertIn(refined["returned_phase"], ("search", "refinement"))
        search, refinement = refined["search_result"], refined["refinement_result"]
        assert search is not None and refinement is not None
        self.assertEqual(search["details"]["kind"], "constrained")
        self.assertEqual(refinement["details"]["kind"], "nelder-mead")
        recovered = solve(lambda x: float(x[0]), [0.1], bounds, constraints=lower_half_cut, feasible_start={})
        recovery = recovered["feasibility_result"]
        assert recovery is not None
        self.assertIs(recovery["feasible"], True)
        np.testing.assert_allclose(recovered["point"], [0.5], atol=1e-6)
        backed_off = solve(lambda x: float(x[0]), [0.9], bounds, constraints=lower_half_cut, constraint_backoff=0.1)
        np.testing.assert_allclose(backed_off["point"], [0.6], atol=1e-4)
        self.assertIs(backed_off["feasible"], True)


if __name__ == "__main__":
    unittest.main()
