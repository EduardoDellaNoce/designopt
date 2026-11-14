"""Protect original physical evidence and paired budgets in native constrained coordinate polling."""

import unittest

import numpy as np

from designoptrs import ConstraintResiduals, DesignBox, pattern_search_with_constraints
from designoptrs.contracts import FloatArray


class NativeConstrainedPatternBehavior(unittest.TestCase):
    """Check feasibility-first comparison without confusing geometric convergence and stationarity."""

    def test_feasibility_first_polls_keep_original_counts_and_residuals(self) -> None:
        """An infeasible low objective cannot replace a feasible retained design."""
        objective_calls = 0
        residual_calls = 0

        def scalar(point: FloatArray) -> float:
            """Prefer the low coordinate, including physically infeasible values."""
            nonlocal objective_calls
            objective_calls += 1
            return float(point[0])

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Require the retained coordinate to be at least one half."""
            nonlocal residual_calls
            residual_calls += 1
            return ConstraintResiduals([0.5 - point[0]])

        result = pattern_search_with_constraints(scalar, [0.0], DesignBox([0.0], [1.0]), residuals,
            inequality_tolerances=[0.0], options={"search": {"initial_mesh_size": 0.25,
                "mesh_tolerance": 1e-6, "max_iterations": 100, "complete_poll": True}})
        self.assertTrue(result["success"], result["message"])
        self.assertTrue(result["feasible"])
        np.testing.assert_allclose(result["point"], [0.5], atol=1e-6)
        self.assertEqual(result["counts"]["objective"], objective_calls)
        self.assertEqual(result["counts"]["constraints"], residual_calls)
        self.assertEqual(result["counts"]["gradient"], 0)
        assert result["final_constraints"] is not None
        self.assertLessEqual(result["final_constraints"].inequality[0], 0.0)
        self.assertTrue(all(record["n_poll_evaluations"] == len(record["poll_evaluations"]) for record in result["history"]))

    def test_rejection_and_zero_total_budget_do_not_create_finite_or_absent_evidence(self) -> None:
        """Positive infinity stays raw rejection; a zero total cap prevents all callback work."""
        result = pattern_search_with_constraints(
            lambda point: float("inf") if point[0] < 0.2 else float((point[0] - 0.25) ** 2),
            [0.0], DesignBox([0.0], [1.0]),
            lambda point: ConstraintResiduals([point[0] - 0.5, -np.inf]),
            nonfinite_policy="reject", inequality_tolerances=[0.0, 0.0],
            options={"search": {"initial_mesh_size": 0.25, "max_iterations": 100}})
        self.assertTrue(result["feasible"])
        self.assertGreater(result["rejected_evaluations"], 0)
        self.assertEqual(result["initial_objective_value"], np.inf)
        assert result["final_constraints"] is not None
        self.assertEqual(result["final_constraints"].inequality[1], -np.inf)

        def unexpected_scalar(point: FloatArray) -> float:
            """Fail if an exhausted total cap admits any objective work."""
            self.fail("zero total budget must block the complete physical pair")

        def unexpected_residuals(point: FloatArray) -> ConstraintResiduals:
            """Fail if the zero total cap admits any residual work."""
            self.fail("zero total budget must block residual work")

        empty = pattern_search_with_constraints(unexpected_scalar, [0.0], DesignBox([0.0], [1.0]),
            unexpected_residuals, inequality_tolerances=[0.0], options={"search": {"max_evaluations": 0}})
        self.assertEqual(empty["counts"]["objective"], 0)
        self.assertEqual(empty["counts"]["constraints"], 0)
        self.assertIsNone(empty["objective_value"])
        self.assertIsNone(empty["initial_constraints"])
        self.assertIsNone(empty["final_constraints"])
        self.assertFalse(empty["success"])
        self.assertIsNone(empty["feasible"])
        self.assertEqual(empty["solver_status"], "max_evaluations")
        with self.assertRaises(ValueError):
            pattern_search_with_constraints(unexpected_scalar, [0.0], DesignBox([0.0], [1.0]),
                unexpected_residuals, inequality_tolerances=[0.0],
                options={"max_constraint_evaluations": 0})  # type: ignore[arg-type]


    def test_late_constraint_denial_preserves_charged_objectives_and_accepted_witness(self) -> None:
        """The third objective row remains charged; the unavailable third residual cannot replace accepted evidence."""
        residual_calls = 0

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Accept initialization, then reject the next fully observed trial."""
            nonlocal residual_calls
            residual_calls += 1
            return ConstraintResiduals([-1.0 if residual_calls == 1 else 1.0])

        result = pattern_search_with_constraints(lambda point: float(point[0] ** 2),
            [0.0], DesignBox([-1.0], [1.0]), residuals, inequality_tolerances=[0.0],
            options={"search": {"max_evaluations": 5, "complete_poll": True}})
        self.assertEqual(result["counts"]["objective"], 3)
        self.assertEqual(result["counts"]["constraints"], 2)
        self.assertEqual(result["counts"]["objective_batches"], 3)
        self.assertEqual(result["counts"]["constraint_batches"], 2)
        self.assertEqual(result["status"], "max_evaluations")
        self.assertTrue(result["feasible"])
        self.assertFalse(result["success"])
        assert result["final_constraints"] is not None
        np.testing.assert_array_equal(result["final_constraints"].inequality, [-1.0])


    def test_ruled_out_candidates_skip_constraints_and_report_unavailable_residuals(self) -> None:
        """A candidate that cannot beat the feasible incumbent gets no constraint call.

        Protects skip_ruled_out_constraints: the same retained design with fewer residual calls,
        and None residual evidence in the poll records of the skipped candidates.
        """
        def scalar(point: FloatArray) -> float:
            """Return a bowl with its minimum inside the feasible half plane."""
            return float((point[0] - 0.3) ** 2 + (point[1] - 0.4) ** 2)

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Require the coordinate sum to stay at most one half."""
            return ConstraintResiduals([point[0] + point[1] - 0.5])

        bounds = DesignBox([-1.0, -1.0], [1.0, 1.0])
        search = {"complete_poll": True, "mesh_tolerance": 1e-4}
        full = pattern_search_with_constraints(scalar, [0.0, 0.0], bounds, residuals,
            inequality_tolerances=[1e-6], options={"search": search})
        skipped = pattern_search_with_constraints(scalar, [0.0, 0.0], bounds, residuals,
            inequality_tolerances=[1e-6], options={"search": search, "skip_ruled_out_constraints": True})
        np.testing.assert_array_equal(skipped["point"], full["point"])
        self.assertEqual(skipped["status"], full["status"])
        self.assertEqual(skipped["counts"]["objective"], full["counts"]["objective"])
        self.assertLess(skipped["counts"]["constraints"], full["counts"]["constraints"])
        records = [record for poll in skipped["history"] for record in poll["poll_evaluations"]]
        unavailable = [record for record in records if record["constraints"] is None]
        self.assertTrue(unavailable)
        self.assertTrue(all(record["violation"] is None and record["feasible"] is None for record in unavailable))

if __name__ == "__main__":
    unittest.main()
