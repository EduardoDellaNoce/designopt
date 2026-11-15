"""Protect the per-assignment random streams of product-family solves."""

from __future__ import annotations

import unittest

import numpy as np

from designoptrs import AssignmentScheme, DesignBox, optimize_product_family
from designoptrs.contracts import (
    ContinuousSearchOptions, FamilyOptimizationCandidate, FamilyOptimizationOptions, FloatArray,
)


def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
    """Return a smooth cost whose minimum lies inside every box, independent of the assignment."""
    del assignment
    return float(np.sum((design - 0.3) ** 2))


def solve(assignments: list[AssignmentScheme], options: FamilyOptimizationOptions[object, object]) -> list[FamilyOptimizationCandidate]:
    """Solve the listed assignments of three one-dimensional variants with seeded differential evolution."""
    result = optimize_product_family(cost, boxes=[DesignBox([0.0], [1.0])] * 3, assignments=assignments,
                                     options=options, seed=11)
    candidates = result["candidates"]
    assert candidates is not None
    return candidates


class FamilyAssignmentStreams(unittest.TestCase):
    """Check the random generator policy of the assignment solves."""

    def test_per_assignment_streams_make_a_solve_independent_of_earlier_solves(self) -> None:
        """Protect against per-assignment streams that still depend on the draws of earlier solves.

        Entry 1 solves the same assignment after two different first entries. With per-assignment
        streams, its seeded result depends only on its position, so both runs give the same design.
        The explicit shared policy keeps the default results.
        """
        continuous: ContinuousSearchOptions = {"method": "differential-evolution", "maximum_iterations": 3,
                                               "population_per_dimension": 2}
        first = AssignmentScheme([0, 0, 0])
        other = AssignmentScheme([0, 1, 2])
        target = AssignmentScheme([0, 0, 1])
        streams: FamilyOptimizationOptions[object, object] = {
            "continuous": continuous, "assignment_streams": {"per-assignment": {"seed": 7}},
        }
        after_first = solve([first, target], streams)
        after_other = solve([other, target], streams)
        design_after_first = after_first[1]["design"]
        design_after_other = after_other[1]["design"]
        assert design_after_first is not None and design_after_other is not None
        np.testing.assert_array_equal(design_after_first, design_after_other)
        self.assertEqual(after_first[1]["cost"], after_other[1]["cost"])

        default = solve([first, target], {"continuous": continuous})
        shared = solve([first, target], {"continuous": continuous, "assignment_streams": "shared"})
        for default_candidate, shared_candidate in zip(default, shared):
            self.assertEqual(default_candidate["cost"], shared_candidate["cost"])
        with self.assertRaises(ValueError):
            solve([first], {"assignment_streams": {"per-assignment": {}}})  # type: ignore[typeddict-item]


if __name__ == "__main__":
    unittest.main()
