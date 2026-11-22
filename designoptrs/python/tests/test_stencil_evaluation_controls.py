"""Protect the evaluation controls of native stencil plans: row caps, call batches, known base rows, and metadata."""

from __future__ import annotations

import unittest

import numpy as np
from numpy.typing import NDArray

from designoptrs import FunctionEvaluation, StencilDifferentiationPlan
from designoptrs.contracts import StencilOptions

FloatArray = NDArray[np.float64]


def quadratic(points: FloatArray) -> list[FloatArray]:
    """Return one output group, the sum of squares of each row."""
    return [np.sum(points**2, axis=1, keepdims=True)]


class StencilEvaluationControls(unittest.TestCase):
    """Check that each new stencil key reaches the native plan and that results report the actual calls."""

    def test_batches_known_base_rows_and_metadata_reach_the_plan(self) -> None:
        """Batched calls keep the derivative, a known base row saves one model row, and metadata is kept per call.

        The forward stencil [0, 1] in two coordinates needs the base row and two probe rows. With the known
        base value the plan skips the base row, so the model evaluates two rows. A batch size of one sends
        them in two calls, and a model that returns FunctionEvaluation records one metadata map per call.
        Regression: the keys `max_evaluations`, `evaluation_batch_size`, `base_value`, or the renamed
        `use_relative_step_size` are rejected, or `batch_metadata` and `evaluations` are missing.
        """
        sample = np.array([[1.0, 2.0]])
        options: StencilOptions = {"relative_points": [0.0, 1.0], "use_relative_step_size": False,
                                   "step_size": [1e-6]}
        reference = StencilDifferentiationPlan(sample, options=options).evaluate(quadratic)[0]
        self.assertEqual(reference["evaluations"], 3)
        calls: list[int] = []

        def tagged(points: FloatArray) -> FunctionEvaluation:
            """Return the quadratic with one metadata entry that names the call."""
            calls.append(points.shape[0])
            return FunctionEvaluation(quadratic(points), metadata={"call": str(len(calls))})

        controlled: StencilOptions = {**options, "evaluation_batch_size": 1, "base_value": [[5.0]],
                                      "max_evaluations": 2}
        plan = StencilDifferentiationPlan(sample, options=controlled)
        self.assertTrue(plan.replaces_base_row)
        result = plan.evaluate(tagged)[0]
        self.assertEqual(calls, [1, 1])
        self.assertEqual(result["evaluations"], 2)
        self.assertEqual(result["batch_metadata"], [{"call": "1"}, {"call": "2"}])
        np.testing.assert_allclose(result["jacobian"], reference["jacobian"], rtol=0.0, atol=1e-12)
        stored = plan.from_group_values(0, quadratic(plan.evaluation_points)[0])
        np.testing.assert_allclose(stored["jacobian"], reference["jacobian"], rtol=0.0, atol=1e-12)
        with self.assertRaises(ValueError):
            StencilDifferentiationPlan(sample, options={**options, "max_evaluations": 1}).evaluate(quadratic)
        with self.assertRaisesRegex(ValueError, "unknown stencil option: relative_step"):
            StencilDifferentiationPlan(sample, options={"relative_step": False})  # type: ignore[typeddict-unknown-key]


if __name__ == "__main__":
    unittest.main()
