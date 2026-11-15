"""Protect the batched first ray search of the core hit-and-run sampler and the region line search."""

from __future__ import annotations

import unittest

import numpy as np

from designoptrs import DesignBox, region_limit_line_search, sample_hit_and_run
from designoptrs.contracts import BoolArray, CoreHitAndRunOptions, FloatArray


def disk(rows: FloatArray) -> BoolArray:
    """Label each row by itself: inside the disk of radius 0.4 around the box center."""
    return np.asarray(np.sum((rows - 0.5) ** 2, axis=1) <= 0.16, dtype=np.bool_)


class BatchedFirstRaySearch(unittest.TestCase):
    """Check that one call for the initial probe ladder keeps the results of a row-independent criterion."""

    def test_batched_first_search_keeps_samples_and_endpoints_with_fewer_calls(self) -> None:
        """Protect against a batched ladder that changes samples or ray endpoints, or that saves no calls."""
        bounds = DesignBox([0.0, 0.0], [1.0, 1.0])
        options: CoreHitAndRunOptions = {"burn_in_steps": 2, "thinning_steps": 2, "ball_walk_probability": 0.0,
                                         "thinning_criterion": "last"}
        sequential = sample_hit_and_run(bounds, 3, disk, options=options, seed=5)
        batched = sample_hit_and_run(bounds, 3, disk, options={**options, "line_search_batched_first_search": True},
                                     seed=5)
        np.testing.assert_array_equal(batched["samples"], sequential["samples"])
        self.assertEqual(batched["transitions"], sequential["transitions"])
        self.assertLess(batched["calls"], sequential["calls"])

        initial = [[0.5, 0.5], [0.5, 0.5]]
        directions = [[1.0, 0.0], [0.0, 1.0]]
        line = region_limit_line_search(initial, directions, bounds, criterion=disk)
        batched_line = region_limit_line_search(initial, directions, bounds, criterion=disk,
                                                options={"batched_first_search": True})
        np.testing.assert_array_equal(batched_line["inside_step"], line["inside_step"])
        np.testing.assert_array_equal(batched_line["outside_step"], line["outside_step"])
        self.assertEqual(batched_line["termination"], line["termination"])
        self.assertLess(batched_line["criterion_calls"], line["criterion_calls"])


if __name__ == "__main__":
    unittest.main()
