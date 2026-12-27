"""Check signed searches and retained Powell evidence at the Python boundary."""

# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

import unittest

import numpy as np

from designoptrs import ConstraintResiduals, PointBounds, brent_search, powell_conjugate_directions
from designoptrs.contracts import FloatArray, PowellConjugateDirectionsIteration


class PowellBindings(unittest.TestCase):
    """Check trial records, physical observations and progress callbacks."""

    def test_signed_search_keeps_interval_and_merit(self) -> None:
        """A reverse search must return the actual bounded endpoint and its residuals."""
        line = brent_search(
            lambda x: float(x[0]), [2.0], [2.0], np.inf,
            minimum_step=-np.inf, bounds=PointBounds([1.0], [4.0]),
            constraints=lambda x: ConstraintResiduals([x[0] - 4.0]),
        )
        self.assertTrue(line["interval_converged"])
        self.assertEqual(line["step_size"], -0.5)
        self.assertIsInstance(line["final_interval"], tuple)
        trial = line["accepted_trial"]
        evaluation = line["accepted_evaluation"]
        assert trial is not None and evaluation is not None
        self.assertIsInstance(trial["working_interval"], tuple)
        self.assertIsInstance(evaluation["constraints"], ConstraintResiduals)
        np.testing.assert_array_equal(evaluation["point"], [1.0])

    def test_progress_gets_a_complete_cycle(self) -> None:
        """A vectorized callback stop must preserve the accepted trial without its trace."""
        observed: list[PowellConjugateDirectionsIteration] = []

        def stop(cycle: PowellConjugateDirectionsIteration) -> bool:
            observed.append(cycle)
            return True

        def objective(points: FloatArray) -> FloatArray:
            return points[:, 0] ** 2

        result = powell_conjugate_directions(
            objective, [1.0, 3.0], PointBounds([-2.0, 3.0], [2.0, 3.0]),
            constraints=lambda points: [ConstraintResiduals([x[0] - 1.0]) for x in points],
            options={"line_search": {"retain_history": False}, "evaluation": {"penalty_constant": 1.0}},
            vectorized=True, progress=stop,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0]["directions"].shape, (1, 2))
        self.assertIsInstance(result["final_constraints"], ConstraintResiduals)
        line = result["history"][0]["line_searches"][0]
        self.assertEqual(line["iterations"], [])
        self.assertIsNotNone(line["accepted_trial"])
        self.assertEqual(result["counts"]["objective"], result["counts"]["constraints"])

    def test_strict_line_controls(self) -> None:
        """Booleans are invalid steps and nested tolerances must be finite."""
        with self.assertRaises(TypeError):
            brent_search(lambda x: float(x[0]), [0.0], [1.0], 1.0, minimum_step=False)
        with self.assertRaisesRegex(ValueError, "step_tolerance"):
            powell_conjugate_directions(
                lambda x: float(x[0]), [0.0], PointBounds([-1.0], [1.0]),
                options={"line_search": {"step_tolerance": np.inf}},
            )


if __name__ == "__main__":
    unittest.main()
