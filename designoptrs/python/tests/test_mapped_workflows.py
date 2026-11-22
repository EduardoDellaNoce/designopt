"""Protect the three mapped quantity workflows and their Python mappings, mappers, evaluators, and scorers."""

from __future__ import annotations

import unittest

import numpy as np

from designoptrs import (
    DesignEvaluation, MappingResponse, optimize_performance_score, optimize_quantities_of_interest,
    optimize_quantities_of_interest_pareto,
)
from designoptrs.contracts import FloatArray


def identity_mapping(designs: FloatArray) -> MappingResponse:
    """Return the designs as performance measures and no physical measure."""
    return MappingResponse(designs)


def target_distance(performance: FloatArray, physical: FloatArray) -> FloatArray:
    """Return the squared distance of each performance row to (0.3, 0.4), one column."""
    return (performance[:, 0] - 0.3) ** 2 + (performance[:, 1] - 0.4) ** 2


def sum_cap(performance: FloatArray, physical: FloatArray) -> tuple[FloatArray, None]:
    """Return the inequality x0 + x1 - 0.5 <= 0 and no equality group, in one combined call."""
    return performance[:, 0] + performance[:, 1] - 0.5, None


class MappedWorkflowBehavior(unittest.TestCase):
    """Keep the native mapped workflows reachable with Python mappings, mappers, and score rules."""

    def test_quantities_take_a_combined_mapper_and_a_scalarizer(self) -> None:
        """The combined mapper constrains the design and a scalarizer reduces two objective columns.

        The projection of (0.3, 0.4) on x0 + x1 = 0.5 is (0.2, 0.3). Regression: the combined mapper,
        the scalarizer, or the returned SolveResult is lost at the binding, or a combined mapper together with
        a separate one is accepted (one of them would be an unused input).
        """
        combined = optimize_quantities_of_interest(
            identity_mapping, [0.9, 0.9], [0.0, 0.0], [1.0, 1.0], target_distance, combined=sum_cap,
        )
        np.testing.assert_allclose(combined["design"], [0.2, 0.3], atol=1e-5)
        self.assertEqual(combined["optimization"]["status"], "converged")
        self.assertIs(combined["optimization"]["feasible"], True)
        self.assertEqual(combined["optimization"]["details"]["kind"], "constrained")
        self.assertGreater(combined["number_of_evaluations"], 0)
        calls: list[int] = []

        def doubled_sum(values: FloatArray) -> FloatArray:
            """Return twice the row sum of the objective columns and count the call."""
            calls.append(values.shape[0])
            return 2.0 * values.sum(axis=1)

        def two_columns(performance: FloatArray, physical: FloatArray) -> FloatArray:
            """Return the two squared coordinate distances as separate objective columns."""
            return np.column_stack(((performance[:, 0] - 0.3) ** 2, (performance[:, 1] - 0.4) ** 2))

        scalarized = optimize_quantities_of_interest(
            identity_mapping, [0.9, 0.9], [0.0, 0.0], [1.0, 1.0], two_columns, combined=sum_cap,
            evaluation={"scalarizer": doubled_sum},
        )
        self.assertGreater(len(calls), 0)
        np.testing.assert_allclose(scalarized["design"], [0.2, 0.3], atol=1e-5)
        with self.assertRaisesRegex(ValueError, "combined constraint mappers cannot be mixed"):
            optimize_quantities_of_interest(
                identity_mapping, [0.9, 0.9], [0.0, 0.0], [1.0, 1.0], target_distance,
                inequality=lambda performance, physical: performance[:, 0], combined=sum_cap,
            )

    def test_performance_score_runs_a_python_evaluator_and_scorer(self) -> None:
        """The deficit score drives the design to its physical boundary x >= 0.2, with the rule or a scorer.

        Regression: the evaluator, the weights, or a Python scorer does not reach the native workflow.
        """
        def evaluator(designs: FloatArray) -> DesignEvaluation:
            """Return the performance deficit x - 0.5 and the physical deficit 0.2 - x."""
            return DesignEvaluation(designs[:, :1] - 0.5, 0.2 - designs[:, :1])

        ruled = optimize_performance_score(evaluator, [0.4], [0.0], [1.0])
        np.testing.assert_allclose(ruled["design"], [0.2], atol=1e-5)
        self.assertIs(ruled["optimization"]["feasible"], True)
        scored: list[int] = []

        def raw_deficit(deficits: FloatArray, weights: FloatArray) -> FloatArray:
            """Return the first weighted deficit of each row and count the call."""
            scored.append(deficits.shape[0])
            return deficits[:, 0] * weights[0]

        custom = optimize_performance_score(evaluator, [0.4], [0.0], [1.0], score_good=raw_deficit, performance_weight=2.0)
        self.assertGreater(len(scored), 0)
        np.testing.assert_allclose(custom["design"], [0.2], atol=1e-5)

    def test_pareto_quantities_return_a_feasible_archive(self) -> None:
        """Two conflicting mapped objectives give a nonempty feasible archive under the combined cap.

        Regression: the Pareto wrapper record (options, seed) or the native Pareto record is lost.
        """
        def conflict(performance: FloatArray, physical: FloatArray) -> FloatArray:
            """Return the two objectives x0 and 1 - x0."""
            return np.column_stack((performance[:, 0], 1.0 - performance[:, 0]))

        result = optimize_quantities_of_interest_pareto(
            identity_mapping, np.empty((0, 2)), [0.0, 0.0], [1.0, 1.0], conflict, combined=sum_cap,
            options={"options": {"population_size": 8, "max_iterations": 4}, "seed": 5},
        )
        self.assertGreater(result["designs"].shape[0], 0)
        self.assertEqual(result["objectives"].shape[1], 2)
        self.assertTrue(np.all(result["designs"].sum(axis=1) <= 0.5 + 1e-6))
        self.assertEqual(result["optimization"]["seed"], 5)
        self.assertEqual(result["optimization"]["method"], "pareto-search")


if __name__ == "__main__":
    unittest.main()
