"""Protect the native solve workflow, its options records, and its policy keywords at the Python boundary."""

from __future__ import annotations

from typing import cast, get_args
import unittest

import numpy as np

from designoptrs import ConstraintResiduals, DesignBox, PointBounds, solve
from designoptrs.contracts import (
    BayesianSolverOptions, FeasiblePopulationResult, FloatArray, PopulationSolverOptions, ScalarDomainMethod, SolverName,
)

SHARED_DETAILS: dict[SolverName, str] = {
    "feasible-directions": "constrained",
    "gradient-projection": "constrained",
    "interior-point": "constrained",
    "trust-region-sqp": "constrained",
    "filter-sqp": "constrained",
    "reduced-hessian-sqp": "constrained",
    "generalized-reduced-gradient": "constrained",
    "cobyqa": "constrained",
    "sqp": "constrained",
    "slp": "constrained",
    "augmented-lagrangian": "constrained",
    "mma": "constrained",
    **dict.fromkeys(get_args(ScalarDomainMethod), "population"),
    "steepest-descent": "gradient",
    "conjugate-gradient": "gradient",
    "quasi-newton": "gradient",
    "modified-newton": "gradient",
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
        """Each public solver name returns its native record in details."""
        bounds = PointBounds([-1.0, -1.0], [1.0, 1.0])
        options: dict[SolverName, BayesianSolverOptions] = {
            "bayesian": {"options": {"max_iterations": 2, "initial_evaluations": 3, "trial_batch_size": 2}, "seed": 1},
        }
        for name in get_args(SolverName):
            kind = SHARED_DETAILS.get(name, name)
            with self.subTest(solver=name):
                unconstrained = name in {"uobyqa", "newuoa"}
                result = solve(
                    shifted_bowl, [0.5, 0.5], PointBounds.unbounded(2) if unconstrained else bounds,
                    solver=name, options=options.get(name), evaluation_budget=400,
                    integer_variables=[0] if name in {"nonlinear-branch-and-bound", "outer-approximation"} else None,
                    constraints=None if unconstrained or name in {"bobyqa", "lincoa", "stogo"} else loose_sum_limit,
                    linear_constraints=(
                        {"inequality_matrix": [[1.0, 1.0]], "inequality_rhs": [1.5]} if name == "lincoa" else None
                    ),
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
        """Wrapper keys carry the seed and options, and unknown names or orphan refinement options raise."""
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
        """The workflow keywords reach the native logs, refinement, recovery, and back-off."""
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
