"""Exercise reference problems through native callbacks and array conversions."""

from __future__ import annotations

import unittest

import numpy as np

import designoptrs as rs
from designoptrs.contracts import SolverName


class ReferenceBenchmarkTests(unittest.TestCase):
    """The native reference problems work with the public point APIs."""

    def test_least_squares_solver_accepts_residual_method(self) -> None:
        """A residual benchmark supplies both the start and the native callback."""
        case = rs.more_garbow_hillstrom(1)
        problem = case["problem"]
        result = rs.optimize_least_squares("gauss-newton", problem.residual, problem.initial_design)
        self.assertTrue(result["success"])
        np.testing.assert_allclose(result["point"], case["design"], atol=1e-6)
        self.assertEqual(problem.objective(case["design"]), case["value"])

    def test_scalar_constraints_and_quadratic_coefficients(self) -> None:
        """Problem records preserve the native bounds, residuals and quadratic model."""
        case = rs.hock_schittkowski(12)
        problem = case["problem"]
        self.assertTrue(problem.bounds.contains(case["design"]))
        self.assertEqual(problem.objective(case["design"]), case["value"])
        constraints = problem.evaluate_constraints(case["design"])
        np.testing.assert_array_equal(constraints.inequality, [0.0])
        self.assertEqual(case["active_set"], ("g1",))
        self.assertEqual(rs.mixed_integer_linear()["problem"].integer_variables, [0])
        self.assertEqual(rs.mixed_integer_nonlinear()["problem"].integer_variables, [0])
        self.assertEqual(rs.minimum_enclosing_ball()["value"], 2.0)
        self.assertAlmostEqual(rs.lovasz_theta_cycle()["value"], -np.sqrt(5))
        quadratic = rs.maros_meszaros("HS21")["problem"]
        self.assertIsInstance(quadratic, rs.QuadraticProgram)
        self.assertEqual(quadratic.constant, -100.0)

    def test_convergence_near_active_bounds(self) -> None:
        """Optimized builds can lose stationarity near a bound even at the reference minimum."""
        cases: tuple[tuple[SolverName, int], ...] = (("interior-point", 4), ("trust-region-sqp", 15))
        for solver, number in cases:
            with self.subTest(solver=solver, number=number):
                case = rs.hock_schittkowski(number)
                problem = case["problem"]
                # Problem 4 has only variable bounds.
                result = rs.solve(problem.objective, problem.initial_design, problem.bounds,
                                  solver=solver, constraints=None if number == 4 else problem.evaluate_constraints)
                self.assertEqual(result["status"], "converged", result["message"])
                self.assertTrue(result["feasible"])
                self.assertTrue(problem.bounds.contains(result["point"]))
                self.assertAlmostEqual(problem.objective(result["point"]), case["value"], delta=1e-6)

    def test_front_shapes_and_options(self) -> None:
        """Keyword options select problem variants and matrix outputs retain both axes."""
        np.testing.assert_allclose(rs.zdt([0.5, 0.0], number=2), [[0.5, 0.75]])
        np.testing.assert_allclose(rs.dtlz([[0.5, 0.5]], number=1, objectives=2), [[0.25, 0.25]])
        values = rs.wfg([0.7, 1.4, 2.1], number=5, objectives=2, position_variables=2)
        np.testing.assert_allclose(values, [[0.0, 4.0]], atol=1e-12)
        with self.assertRaises(ValueError):
            rs.pareto_reference_front("ZDT3", [[0.1]])
