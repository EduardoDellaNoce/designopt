"""Protect native candidate-slice callback decisions without opening figures."""

import unittest

import numpy as np
from numpy.typing import NDArray

from designopt_rust import DesignBox, candidate_slice
from designopt_rust.contracts import FloatArray


class CandidateSliceCallbacks(unittest.TestCase):
    """Inspect detached geometry, callback batches, and original exception identity."""

    def test_equal_segments_batching_and_affine_intervals(self) -> None:
        """Step 0.3 queries five equal nodes in batches of two and places both interval endpoints exactly."""
        box = DesignBox([0.0], [1.0])
        batches: list[FloatArray] = []

        def classify(samples: FloatArray) -> tuple[NDArray[np.bool_], FloatArray]:
            """Record each query and return the signed score of the interval [0.2,0.7]."""
            batches.append(samples.copy())
            score = np.abs(samples[:, 0] - 0.45) - 0.25
            return score <= 0.0, score

        result = candidate_slice(box, box, [0], [np.nan], classify, step_size=0.3, membership_batch_size=2)
        self.assertEqual([len(batch) for batch in batches], [2, 2, 1])
        np.testing.assert_allclose(np.vstack(batches)[:, 0], [0.0, 0.25, 0.5, 0.75, 1.0])
        np.testing.assert_allclose(result.intervals, [[0.2, 0.7]], atol=1e-12)
        self.assertEqual(result.query_count, 5)
        self.assertEqual(result.classification_batches, 3)

    def test_grid_rejection_and_callback_failure_preserve_boundaries(self) -> None:
        """An oversized grid does no callback work, and an admitted callback failure propagates unchanged."""
        box = DesignBox([0.0, 0.0], [1.0, 1.0])
        sentinel = LookupError("candidate membership failed")
        calls = 0

        def classify(samples: FloatArray) -> tuple[NDArray[np.bool_], FloatArray]:
            """Count callback entry and raise one specific exception."""
            nonlocal calls
            calls += 1
            raise sentinel

        with self.assertRaises(ValueError):
            candidate_slice(box, box, [0, 1], [np.nan, np.nan], classify, step_size=0.5, maximum_grid_points=8)
        self.assertEqual(calls, 0)
        with self.assertRaises(LookupError) as context:
            candidate_slice(box, box, [0, 1], [np.nan, np.nan], classify, step_size=0.5)
        self.assertIs(context.exception, sentinel)
        self.assertEqual(calls, 1)


if __name__ == "__main__":
    unittest.main()
