"""Protect original physical evidence and paired budgets in native constrained coordinate polling."""

import unittest

import numpy as np

from designopt_rust import ConstraintResiduals, DesignBox, pattern_search_with_constraints
from designopt_rust.contracts import FloatArray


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

    def test_rejection_and_zero_residual_budget_do_not_create_finite_or_absent_evidence(self) -> None:
        """Positive infinity stays raw rejection; either zero cap prevents the complete callback pair."""
        result = pattern_search_with_constraints(
            lambda point: float("inf") if point[0] < 0.2 else float((point[0] - 0.25) ** 2),
            [0.0], DesignBox([0.0], [1.0]),
            lambda point: ConstraintResiduals([point[0] - 0.5, -np.inf]),
            inequality_tolerances=[0.0, 0.0],
            options={"search": {"initial_mesh_size": 0.25, "max_iterations": 100}})
        self.assertTrue(result["feasible"])
        self.assertGreater(result["rejected_evaluations"], 0)
        self.assertEqual(result["initial_objective_value"], np.inf)
        assert result["final_constraints"] is not None
        self.assertEqual(result["final_constraints"].inequality[1], -np.inf)

        def unexpected_scalar(point: FloatArray) -> float:
            """Fail if either exhausted cap admits any objective work."""
            self.fail("zero residual budget must block the complete physical pair")

        def unexpected_residuals(point: FloatArray) -> ConstraintResiduals:
            """Fail if the zero residual cap admits any residual work."""
            self.fail("zero residual budget must block residual work")

        empty = pattern_search_with_constraints(unexpected_scalar, [0.0], DesignBox([0.0], [1.0]),
            unexpected_residuals, inequality_tolerances=[0.0], options={"max_constraint_evaluations": 0})
        self.assertEqual(empty["counts"]["objective"], 0)
        self.assertEqual(empty["counts"]["constraints"], 0)
        self.assertIsNone(empty["objective_value"])
        self.assertIsNone(empty["initial_constraints"])
        self.assertIsNone(empty["final_constraints"])
        self.assertFalse(empty["success"] or empty["feasible"])


if __name__ == "__main__":
    unittest.main()
