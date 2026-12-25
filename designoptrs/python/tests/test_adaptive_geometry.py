# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check adaptive geometry evidence in native Pareto progress and history."""

import unittest

import numpy as np

from designoptrs import DesignBox, pareto_search, pareto_search_domain
from designoptrs.contracts import (
    FeasibleParetoIteration,
    FloatArray,
    ParetoIteration,
    ParetoSearchOptions,
)


class AdaptiveGeometry(unittest.TestCase):
    """Check both Pareto routes with the same three points on a quarter circle."""

    def test_progress_and_history_report_the_same_geometry(self) -> None:
        """Both observers receive the exponent and the two-chord score of the midpoint."""

        def circle(points: FloatArray) -> FloatArray:
            """Map design rows onto the unit quarter circle."""
            return np.sqrt(np.column_stack((points[:, 0], 1 - points[:, 0])))

        records: list[ParetoIteration | FeasibleParetoIteration] = []

        def observe(record: ParetoIteration | FeasibleParetoIteration) -> bool:
            """Keep the first generation and request a stop."""
            records.append(record)
            return True

        # The child can only duplicate one of the three parents.
        options: ParetoSearchOptions = {
            "survival": "adaptive-geometry",
            "population_size": 3,
            "offspring_size": 1,
            "crossover_rate": 0.0,
            "mutation_rate": 0.0,
        }
        bounds = DesignBox([0.0], [1.0])
        for method in (pareto_search, pareto_search_domain):
            records.clear()
            result = method(
                circle,
                bounds,
                initial=[[0.0], [0.5], [1.0]],
                options=options,
                progress=observe,
                vectorized=True,
            )
            self.assertEqual(len(records), 1)
            self.assertFalse(result["success"])
            self.assertEqual(result["status"], "stopped")
            record = result["history"][0]
            self.assertIsNone(record["selection_crowding"])
            exponent = record["geometry_exponent"]
            scores = record["survival_scores"]
            self.assertEqual(records[0]["geometry_exponent"], exponent)
            self.assertEqual(records[0]["survival_scores"], scores)
            assert exponent is not None and scores is not None
            self.assertAlmostEqual(exponent, 2.0)
            self.assertEqual(scores[:2], [np.finfo(float).max] * 2)
            self.assertAlmostEqual(scores[2], 2 * np.sqrt(2 - np.sqrt(2)))
