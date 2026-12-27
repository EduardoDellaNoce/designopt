# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check stochastic sample rows and progress through the Python binding."""

import unittest

import numpy as np
from numpy.typing import NDArray

from designoptrs import DesignBox, stochastic_gradient
from designoptrs.contracts import FloatArray, StochasticGradientIteration


class StochasticGradientTests(unittest.TestCase):
    """Cover the stochastic callback contract and final evidence."""

    def test_loss_column_and_stop_after_denied_diagnostic(self) -> None:
        """A denied loss must still deliver the finished epoch to the callback."""
        seen: list[int] = []

        def stop(row: StochasticGradientIteration) -> bool:
            seen.append(row["iteration"])
            self.assertIsNone(row["objective_value"])
            self.assertEqual(row["counts"]["gradient"], 4)
            row["point"][0] = -1.0
            return True

        targets = np.array([1.0, 3.0])
        result = stochastic_gradient(
            lambda x, i: 0.5 * (x - targets[i, None]) ** 2,
            lambda x, i: x - targets[i, None],
            2,
            [[0.0]],
            bounds=DesignBox([0.0], [1.0]),
            evaluation_budget=6,
            seed=7,
            options={
                "learning_rate": 1.0,
                "update": "nesterov",
                "schedule": "cosine",
                "record_full_objective": True,
            },
            progress=stop,
        )
        self.assertEqual(seen, [1])
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["n_iterations"], 1)
        self.assertIsNone(result["projected_gradient_norm"])
        self.assertIsNone(result["objective_value"])
        self.assertEqual(result["point"].tolist(), [1.0])
        self.assertEqual(result["history"][0]["point"].tolist(), [1.0])

    def test_short_batches_and_vector_losses(self) -> None:
        """The short batch receives the matching zero-based indices and design rows."""
        batches: list[list[int]] = []

        def gradient(x: FloatArray, indices: NDArray[np.uintp]) -> FloatArray:
            self.assertEqual(x.shape, (len(indices), 1))
            self.assertEqual(indices.dtype, np.uintp)
            batches.append(indices.tolist())
            return x - indices[:, None]

        result = stochastic_gradient(
            lambda x, i: 0.5 * (x[:, 0] - i) ** 2,
            gradient,
            3,
            [0.0],
            options={"batch_size": 2, "max_iterations": 1, "final_stationarity_check": False},
        )
        self.assertEqual([len(batch) for batch in batches], [2, 1])
        self.assertEqual(sorted(batches[0] + batches[1]), [0, 1, 2])
        self.assertEqual(result["status"], "max_iterations")
        self.assertEqual(result["counts"]["gradient"], 3)
        self.assertEqual(result["counts"]["objective"], 6)
        self.assertIsNotNone(result["initial_rng_state"])

    def test_loss_shape_and_callback_errors(self) -> None:
        """A row matrix must fail and the original gradient exception must propagate."""
        with self.assertRaisesRegex(ValueError, "objective"):
            stochastic_gradient(lambda x, i: x.T, lambda x, i: x, 2, [0.0])
        with self.assertRaisesRegex(LookupError, "sample missing"):
            stochastic_gradient(
                lambda x, i: x[:, 0],
                lambda x, i: self._fail_gradient(),
                2,
                [0.0],
            )

    @staticmethod
    def _fail_gradient() -> FloatArray:
        """Simulate an application failure in a sample callback."""
        raise LookupError("sample missing")
