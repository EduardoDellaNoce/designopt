# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check decomposition scores and signed replacement evidence in the Python interface."""

import unittest

import numpy as np

from designoptrs import DesignBox, decomposition_evolution
from designoptrs.contracts import DecompositionEvolutionIteration, FloatArray


class DecompositionEvolution(unittest.TestCase):
    """Check that the Python callbacks see the same decisions as the retained records."""

    def test_weighted_sum_progress_reports_only_improved_slots(self) -> None:
        """The child improves slots zero and two, and later ties leave signed padding."""
        observations = iter(
            [np.array([[3.0, 0.0], [2.0, 0.0], [2.0, 1.8]])]
            + [np.array([[0.0, 2.0]])] * 3
        )
        records: list[DecompositionEvolutionIteration] = []

        def objective(points: FloatArray) -> FloatArray:
            """Replay one initial batch and three single-child observations."""
            values = next(observations)
            self.assertEqual(points.shape, (len(values), 1))
            return values

        def observe(record: DecompositionEvolutionIteration) -> bool:
            """Keep the completed generation and request a stop."""
            records.append(record)
            return True

        result = decomposition_evolution(
            objective,
            DesignBox([0.0], [1.0]),
            options={
                "weights": [[1, 1], [2, 3], [9, 11]],
                "variation": "differential",
                "differential_weight": 0.25,
                "scalarization": "weighted-sum",
                "history": {"populations": True, "algorithm_details": True},
            },
            progress=observe,
            vectorized=True,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertFalse(result["success"])
        self.assertEqual(result["counts"]["subproblems"], 3)
        self.assertEqual(result["counts"]["objective"], 6)
        (retained,) = result["history"]
        (observed,) = records
        for record in (observed, retained):
            parents = record["parents"]
            replaced = record["replacements"]
            assert parents is not None and replaced is not None
            self.assertEqual(parents.shape, (3, 2))
            self.assertEqual(replaced.dtype, np.int64)
            np.testing.assert_array_equal(np.sort(replaced[0]), [0, 2])
            np.testing.assert_array_equal(replaced[1:], [[-1, -1], [-1, -1]])
            assert record["weights"] is not None
            np.testing.assert_allclose(
                record["weights"], [[0.5, 0.5], [0.4, 0.6], [0.45, 0.55]]
            )
            np.testing.assert_array_equal(record["ideal_point"], [0.0, 0.0])

    def test_invalid_options_stop_before_model_work(self) -> None:
        """Unknown fields and incompatible variation controls fail before sampling."""

        def unexpected(point: FloatArray) -> FloatArray:
            """Reject a callback before validation."""
            raise AssertionError("invalid options reached the model")

        bounds = DesignBox([0.0], [1.0])
        with self.assertRaisesRegex(ValueError, "neighbor_count"):
            decomposition_evolution(unexpected, bounds, options={"neighbor_count": 3})  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "differential_weight"):
            decomposition_evolution(unexpected, bounds, options={"differential_weight": 1.0})
