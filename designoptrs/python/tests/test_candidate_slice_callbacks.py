"""Protect native candidate-slice callback decisions without opening figures."""

import unittest

import numpy as np
from numpy.typing import NDArray

from designoptrs import DesignBox, candidate_slice
from designoptrs.contracts import FloatArray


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

    def test_coarse_grid_stride_queries_fewer_nodes_with_the_same_disk(self) -> None:
        """A coarse grid stride keeps the triangles of a large disk and queries fewer designs; the default queries every node."""
        box = DesignBox([0.0, 0.0], [1.0, 1.0])

        def classify(samples: FloatArray) -> tuple[NDArray[np.bool_], FloatArray]:
            """Return the signed squared-radius score of a disk of radius 0.3."""
            score = np.sum((samples - 0.5) ** 2, axis=1) - 0.09
            return score <= 0.0, score

        full = candidate_slice(box, box, [0, 1], [np.nan, np.nan], classify, step_size=0.002)
        coarse = candidate_slice(box, box, [0, 1], [np.nan, np.nan], classify, step_size=0.002, coarse_grid_stride=8)
        self.assertEqual(full.query_count, 501 * 501)
        self.assertLess(2 * coarse.query_count, full.query_count)
        np.testing.assert_array_equal(np.asarray(coarse.filled_triangles), np.asarray(full.filled_triangles))

if __name__ == "__main__":
    unittest.main()
