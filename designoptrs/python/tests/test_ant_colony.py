# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check ant colony evidence through the native Python interface."""

import unittest

import numpy as np

from designoptrs import DesignBox, optimize_population_domain
from designoptrs.contracts import FeasiblePopulationIteration, FloatArray


class AntColony(unittest.TestCase):
    """Check kernel widths and option validation in the domain solver."""

    def test_trial_records_follow_the_selected_center(self) -> None:
        """One projected width and one objective record survive per sampled ant."""
        batches: list[int] = []

        def sphere(points: FloatArray) -> FloatArray:
            batches.append(len(points))
            return np.sum(points**2, axis=1)

        def stop(record: FeasiblePopulationIteration) -> bool:
            return record["iteration"] == 1

        result = optimize_population_domain(
            "ant-colony",
            sphere,
            DesignBox([0, 4, 0], [1, 4, 8]),
            initial=[[1, 4, 8], [0, 4, 1], [1, 4, 6]],
            seed=3,
            options={"archive_size": 3, "ants": 2, "xi": 0.6, "history": {"limit": 1}},
            feasibility={"retain_evaluations": True},
            progress=stop,
            vectorized=True,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(batches, [3, 2])
        details = result["history"][0]["details"]
        assert details is not None and details["kind"] == "ant-colony"
        archive = details["starting_population"][:, [0, 2]] / [1, 8]
        axes = details["directions"]
        records = details["trial_evaluations"]
        assert axes is not None and records is not None
        self.assertEqual(len(records), 2)
        for i, center in enumerate(details["center_indices"]):
            projected = (archive - archive[center]) @ axes[i].T
            widths = 0.6 * np.abs(np.delete(projected, center, axis=0)).mean(axis=0)
            np.testing.assert_allclose(details["standard_deviations"][i], widths)
            record = records[i]
            assert record is not None
            self.assertEqual(record["objective"], details["trial_objectives"][i])
            np.testing.assert_array_equal(record["point"], details["trials"][i])

    def test_unknown_option_is_rejected(self) -> None:
        """A misspelled archive size must fail before objective evaluation."""
        with self.assertRaisesRegex(ValueError, "archive_length"):
            optimize_population_domain(
                "ant-colony",
                lambda point: float(point[0]),
                DesignBox([0], [1]),
                options={"archive_length": 3},  # type: ignore[arg-type]
            )
