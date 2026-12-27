# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check reference-line options and survivor evidence through the Python binding."""

import unittest

import numpy as np

from designoptrs import DesignBox, pareto_search, pareto_search_domain
from designoptrs.contracts import FloatArray, ParetoSearchOptions


class ReferenceDirectionSurvival(unittest.TestCase):
    """Check that the two Pareto entry points expose the same selection evidence."""

    def test_reference_lines_reach_both_pareto_searches(self) -> None:
        """Each supplied line has one exact candidate in the initial population."""
        bounds = DesignBox([0.0], [1.0])
        initial = [[0.0], [0.5], [1.0]]
        options: ParetoSearchOptions = {
            "survival": "reference-directions",
            "reference_directions": np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            "population_size": 3,
            "max_iterations": 1,
        }

        def tradeoff(x: FloatArray) -> FloatArray:
            """Minimize distances to the endpoints of the unit interval."""
            return np.array([x[0], 1.0 - x[0]])

        box = pareto_search(tradeoff, bounds, initial=initial, options=options)
        domain = pareto_search_domain(
            tradeoff, bounds, initial=initial, options=options
        )
        for record in (box["history"][0], domain["history"][0]):
            self.assertEqual(record["niche_selection_count"], 3)
            self.assertCountEqual(record["niche_indices"] or [], [0, 1, 2])
            self.assertEqual(record["niche_distances"], [0.0, 0.0, 0.0])
        population = box["history"][0]["population"]
        assert population is not None
        indices = box["history"][0]["niche_indices"]
        assert indices is not None
        np.testing.assert_array_equal(
            population["points"][:, 0], np.array([1.0, 0.0, 0.5])[indices]
        )


if __name__ == "__main__":
    unittest.main()
