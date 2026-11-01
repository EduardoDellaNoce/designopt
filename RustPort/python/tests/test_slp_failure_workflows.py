"""Keep native sequential linear programming failures distinct from outer callback budgets."""

import unittest

import numpy as np

from designopt_rust import (
    ConstraintResiduals, LinearProgram, PointBounds, optimize_constrained,
    solve_linear_program,
)
from designopt_rust.contracts import FloatArray, ProgramResult, SimplexOptions


class NativeSlpFailureBehavior(unittest.TestCase):
    """Check the existing result adapter against retained native elastic-program evidence."""

    def test_inner_pivot_limit_retains_accepted_evidence_and_an_outer_numerical_error(self) -> None:
        """Return a failed finite elastic LP and preserve its own status, message, and result fields."""
        def objective(point: FloatArray) -> float:
            """Return a finite linear objective for one continuous design coordinate."""
            return float(point[0])

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Return one feasible inequality residual at the initial coordinate zero."""
            return ConstraintResiduals([point[0] - 1.0])

        def fail(program: LinearProgram, options: SimplexOptions) -> ProgramResult:
            """Solve the elastic coefficient model, then inject its independent pivot-limit failure."""
            inner = solve_linear_program(program, options=options)
            self.assertTrue(inner["success"], inner["message"])
            inner["status"] = "max_iterations"
            inner["success"] = False
            inner["message"] = "Elastic fixture reached its own pivot limit."
            return inner

        result = optimize_constrained(
            "sequential_linear_programming", objective, residuals, [0.0],
            PointBounds([-2.0], [2.0]), inequality_tolerances=[1e-6],
            options={"common": {"max_evaluations": 100}},
            callbacks={"linear_solver": fail},
        )
        self.assertEqual(result["status"], "numerical_error")
        self.assertEqual(result["solver_status"], "numerical_error")
        self.assertFalse(result["success"])
        self.assertFalse(result["budget_exhausted"])
        self.assertEqual(result["n_iterations"], 0)
        self.assertEqual(result["history"], [])
        self.assertEqual(result["counts"]["subproblems"], 1)
        np.testing.assert_array_equal(result["point"], [0.0])
        self.assertEqual(result["objective_value"], 0.0)
        self.assertTrue(result["feasible"])
        failure = result["subproblem_failure"]
        assert failure is not None
        self.assertEqual(failure["status"], "max_iterations")
        self.assertEqual(failure["message"], "Elastic fixture reached its own pivot limit.")
        self.assertIn("iteration 1", result["message"])
        self.assertIn("max_iterations", result["message"])
        self.assertIn(failure["message"], result["message"])


if __name__ == "__main__":
    unittest.main()
