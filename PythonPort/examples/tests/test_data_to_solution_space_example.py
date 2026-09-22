"""End-to-end test for the native data-to-solution-space example.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import numpy as np
import pytest

import examples.simple_examples.data_to_model_to_solution_space as example


class DataToSolutionSpaceExampleTests(unittest.TestCase):
    """Exercise data generation, validation, optimization, and independent checking."""

    @pytest.mark.slow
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
        self.assertTrue(np.isfinite(result.validation_purity))
        # The affine noise-free system and small training noise should yield
        # a useful region; allow sampling/model error rather than accept zero purity.
        self.assertGreaterEqual(result.validation_purity, 0.9)
        measures = example.noise_free_system(result.optimum.design.reshape(1, -1))
        self.assertTrue(np.all((measures >= 0.70) & (measures <= 1.30)))
        self.assertLessEqual(result.validation_purity, 1.0)


if __name__ == "__main__":
    unittest.main()
