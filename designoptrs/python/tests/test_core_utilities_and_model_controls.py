"""Protect the affine rank, the masked-subset position conversion, and the neural early-stopping keys."""

from __future__ import annotations

import unittest
from typing import cast

import numpy as np

from designoptrs import Surrogate, compute_affine_rank, convert_index_base
from designoptrs.contracts import NeuralFitDiagnostics


class CoreUtilitiesAndModelControls(unittest.TestCase):
    """Check small native utilities and model options through fixed inputs."""

    def test_affine_rank_and_position_conversion_follow_the_native_rules(self) -> None:
        """Collinear points have rank one, and a full position outside the subset converts to NaN."""
        self.assertEqual(compute_affine_rank([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]), 1)
        self.assertEqual(compute_affine_rank([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), 2)
        mask = [True, False, True, True]
        to_full = convert_index_base(mask, [0, 2], "subset-to-full")
        self.assertEqual(to_full["positions"].tolist(), [0.0, 3.0])
        self.assertEqual(to_full["mask"].tolist(), [True, False, False, True])
        to_subset = convert_index_base(mask, [1, 2], "full-to-subset")
        self.assertTrue(np.isnan(to_subset["positions"][0]))
        self.assertEqual(to_subset["positions"][1], 1.0)
        with self.assertRaisesRegex(ValueError, "direction must be"):
            convert_index_base(mask, [0], "forward")  # type: ignore[arg-type]

    def test_empty_position_queries_keep_their_column_count(self) -> None:
        """An empty query converts to empty positions with the query's column count and an all-False mask."""
        mask = [True, False]
        vector = convert_index_base(mask, [], "subset-to-full")
        self.assertEqual(vector["positions"].shape, (0,))
        self.assertEqual(vector["mask"].tolist(), [False, False])
        matrix = convert_index_base(mask, np.zeros((0, 3), dtype=int), "subset-to-full")
        self.assertEqual(matrix["positions"].shape, (0, 3))
        self.assertEqual(matrix["mask"].shape, (2, 3))
        self.assertFalse(matrix["mask"].any())

    def test_neural_validation_keys_reach_the_training(self) -> None:
        """A held-out share records validation rows and losses, and a zero share leaves the validation diagnostics empty."""
        rng = np.random.default_rng(3)
        samples = rng.uniform(-1.0, 1.0, (40, 1))
        measures = np.sin(3.0 * samples)
        model = Surrogate("neural-network", options={"hidden_layer_sizes": [4], "validation_fraction": 0.25,
                                                     "validation_patience": 3, "maximum_iterations": 50})
        model.fit(samples, measures)
        diagnostics = cast(NeuralFitDiagnostics, model.diagnostics)
        validation_rows = diagnostics["validation_rows"]
        assert validation_rows is not None
        self.assertEqual(len(validation_rows), 10)
        self.assertIsNotNone(diagnostics["best_validation_loss"])
        plain = Surrogate("neural-network", options={"hidden_layer_sizes": [4], "maximum_iterations": 50})
        plain.fit(samples, measures)
        self.assertIsNone(cast(NeuralFitDiagnostics, plain.diagnostics)["validation_rows"])


if __name__ == "__main__":
    unittest.main()
