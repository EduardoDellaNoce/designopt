# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check reference-point options and diagnostics through the native Python interface."""

import unittest

import numpy as np

from designoptrs import DesignBox, pareto_search, pareto_search_domain
from designoptrs.contracts import FloatArray, ParetoSearchOptions


class ReferencePointPreference(unittest.TestCase):
    """Test both Pareto routes with a radius that covers the front."""

    def test_radius_and_aspiration_points_reach_survival(self) -> None:
        """One representative survives clearing and all survivors carry preference ranks."""

        def front(x: FloatArray) -> FloatArray:
            """Return two conflicting objectives."""
            return np.array([x[0], 1 - x[0]])

        options: ParetoSearchOptions = {
            "population_size": 4,
            "max_iterations": 1,
            "survival": "reference-points",
            "aspiration_points": np.array([[0.5, 0.5]]),
            "epsilon": 2.0,
        }
        bounds = DesignBox([0.0], [1.0])
        for result in (
            pareto_search(front, bounds, options=options),
            pareto_search_domain(front, bounds, options=options),
        ):
            record = result["history"][0]
            ranks = record["preference_ranks"]
            assert ranks is not None
            self.assertGreaterEqual(min(ranks), 1)
            self.assertEqual(record["cleared"], [False, True, True, True])
            self.assertIsNone(record["selection_crowding"])
