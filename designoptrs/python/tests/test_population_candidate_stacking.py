"""Protect the stacked array form of population candidate dictionaries."""

from __future__ import annotations

import unittest

import numpy as np

from designoptrs import ConstraintResiduals, DesignBox, optimize_population_domain, stack_population_candidates
from designoptrs.contracts import FeasibleParetoCandidate, FeasiblePopulationCandidate, FloatArray, PopulationConvergenceState


class PopulationCandidateStacking(unittest.TestCase):
    """Check that stacked arrays hold the same evidence as the candidate dictionaries, in list order."""

    def test_convergence_population_stacks_into_rows_with_unavailable_objectives_as_nan(self) -> None:
        """Protect against a stacked form that drops, reorders, or invents objective and residual evidence.

        A rejected nonfinite objective must become NaN with a False availability flag and keep the
        skip flag of its dictionary, and every residual family must keep one row per candidate.
        """
        populations: list[list[FeasiblePopulationCandidate]] = []

        def objective(point: FloatArray) -> float:
            """Reject designs with a large first coordinate, so some objectives are unavailable."""
            return float("inf") if point[0] > 0.8 else float(point @ point)

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Return two inequalities and one equality with distinct values per design."""
            return ConstraintResiduals([point[0] - 0.5, -point[1]], [point[0] + point[1] - 1.0])

        def converge(state: PopulationConvergenceState) -> bool:
            """Keep the copied population of each generation and continue the search."""
            populations.append(state["population"])
            return False

        optimize_population_domain("differential-evolution", objective, DesignBox([0.0, 0.0], [1.0, 1.0]),
            initial=[[0.1, 0.2], [0.6, 0.4], [0.9, 0.9], [0.3, 0.7]], constraints=residuals,
            inequality_tolerances=[0.0, 0.0], equality_tolerances=[1e-9],
            options={"population": {"population_size": 4, "max_iterations": 1, "invalid_objective": "reject"}},
            convergence=converge)
        self.assertGreater(len(populations), 0)
        candidates = populations[0]
        stacked = stack_population_candidates(candidates)
        self.assertEqual(stacked["points"].shape, (4, 2))
        self.assertEqual(stacked["inequality"].shape, (4, 2))
        self.assertEqual(stacked["equality"].shape, (4, 1))
        for row, candidate in enumerate(candidates):
            np.testing.assert_array_equal(stacked["points"][row], candidate["point"])
            np.testing.assert_array_equal(stacked["inequality"][row], candidate["residuals"].inequality)
            np.testing.assert_array_equal(stacked["equality"][row], candidate["residuals"].equality)
            self.assertEqual(stacked["domain_feasible"][row], candidate["domain_feasible"])
            self.assertEqual(stacked["physically_feasible"][row], candidate["physically_feasible"])
            self.assertEqual(stacked["raw_violation"][row], candidate["raw_violation"])
            self.assertEqual(stacked["violation"][row], candidate["violation"])
            value = candidate["objective_value"]
            self.assertEqual(stacked["objective_available"][row], value is not None)
            self.assertEqual(stacked["objective_skipped"][row], candidate["objective_skipped"])
            if value is None:
                self.assertTrue(np.isnan(stacked["objective_values"][row]))
            else:
                self.assertEqual(stacked["objective_values"][row], value)
        self.assertFalse(bool(np.all(stacked["objective_available"])))

    def test_vector_candidates_stack_with_nan_rows_and_reject_mixed_lengths(self) -> None:
        """Protect against silent padding or truncation of vector objectives and residual families.

        Also protects against a stacked form that loses `objective_skipped`, so that a skipped
        objective and an evaluated but rejected objective can no longer be told apart.
        """
        first: FeasibleParetoCandidate = {
            "point": np.array([0.0, 1.0]), "objectives": np.array([1.0, 2.0]), "objective_skipped": False,
            "residuals": ConstraintResiduals([0.5], []), "domain_feasible": True,
            "physically_feasible": False, "raw_violation": 0.5, "violation": 0.5,
        }
        second: FeasibleParetoCandidate = {
            "point": np.array([1.0, 0.0]), "objectives": None, "objective_skipped": True,
            "residuals": ConstraintResiduals([-1.0], []), "domain_feasible": True,
            "physically_feasible": True, "raw_violation": 0.0, "violation": 0.0,
        }
        rejected: FeasibleParetoCandidate = {**second, "objective_skipped": False}
        stacked = stack_population_candidates([first, second, rejected])
        np.testing.assert_array_equal(stacked["objectives"][0], [1.0, 2.0])
        self.assertTrue(bool(np.all(np.isnan(stacked["objectives"][1]))))
        np.testing.assert_array_equal(stacked["objective_available"], [True, False, False])
        np.testing.assert_array_equal(stacked["objective_skipped"], [False, True, False])
        np.testing.assert_array_equal(stacked["inequality"], [[0.5], [-1.0], [-1.0]])
        self.assertEqual(stacked["equality"].shape, (3, 0))
        wider: FeasibleParetoCandidate = {**second, "residuals": ConstraintResiduals([-1.0, 0.0], [])}
        with self.assertRaises(ValueError):
            stack_population_candidates([first, wider])
        with self.assertRaises(ValueError):
            stack_population_candidates([])


if __name__ == "__main__":
    unittest.main()
