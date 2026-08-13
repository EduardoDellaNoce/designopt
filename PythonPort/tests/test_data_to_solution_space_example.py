"""End-to-end test for the native data-to-solution-space example.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import data_to_model_to_solution_space as example


class DataToSolutionSpaceExampleTests(unittest.TestCase):
    """Exercise data generation, validation, optimization, and independent checking."""

    def test_complete_seeded_workflow_returns_a_validated_box(self) -> None:
        """The example composes the native model and solution-space APIs."""

        result = example.run(
            seed=4,
            sso_iterations=4,
            sso_samples=80,
            validation_samples=500,
        )
        self.assertEqual(len(result.cross_validation.folds), 5)
        self.assertTrue(np.all(np.isfinite(result.cross_validation.metrics.rmse)))
        self.assertEqual(result.optimum.design.shape, (3,))
        self.assertEqual(result.solution_space.candidate_box.dimension, 3)
        self.assertGreaterEqual(result.validation_purity, 0.8)


if __name__ == "__main__":
    unittest.main()
