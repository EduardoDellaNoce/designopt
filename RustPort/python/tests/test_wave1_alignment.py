"""Protect native batch volumes and timing evidence through the public Python interface."""

from __future__ import annotations

import unittest

import numpy as np
from numpy.typing import NDArray

from designopt_rust import (
    BoxIteration,
    CandidateRegion,
    ComponentLayout,
    DesignBox,
    DesignEvaluation,
    box_volumes,
    optimize_box,
    trim_components_with_strategies,
)

FloatArray = NDArray[np.float64]


class Wave1AlignmentBehavior(unittest.TestCase):
    """Check numerical outputs and timing availability without assuming a minimum duration."""

    def test_batch_volumes_preserve_row_factors_and_empty_validation(self) -> None:
        """Measure finite strided boxes with scalar or row factors; reject invalid empty-batch factors."""
        lower = np.zeros((3, 4))[:, ::2]
        upper = np.array([[2.0, 99.0, 3.0, 99.0],
                          [5.0, 99.0, 1.0, 99.0],
                          [4.0, 99.0, 0.0, 99.0]])[:, ::2]
        factors = np.array([0.5, 99.0, 2.0, 99.0, 3.0, 99.0])[::2]
        np.testing.assert_array_equal(box_volumes(lower, upper), [6.0, 5.0, 0.0])
        np.testing.assert_array_equal(box_volumes(lower, upper, 0.5), [3.0, 2.5, 0.0])
        np.testing.assert_array_equal(box_volumes(lower, upper, [0.5]), [3.0, 2.5, 0.0])
        np.testing.assert_array_equal(box_volumes(lower, upper, factors), [3.0, 10.0, 0.0])
        empty = np.empty((0, 2))
        self.assertEqual(box_volumes(empty, empty).size, 0)
        with self.assertRaises(ValueError):
            box_volumes(empty, empty, -1.0)

    def test_box_timings_remain_available_to_progress_without_history(self) -> None:
        """Trim three fixed finite rows to width 0.8 and retain timing summaries with either history setting."""
        domain = DesignBox([-1.0], [1.0])

        def sampler(bounds: DesignBox, count: int, seed: int) -> FloatArray:
            """Return three finite scalar rows for the requested three-row batch."""
            del bounds, seed
            self.assertEqual(count, 3)
            return np.array([[-0.8], [0.0], [0.8]])

        def evaluator(samples: FloatArray) -> DesignEvaluation:
            """Accept only the middle row and mark every finite input row physically feasible."""
            return DesignEvaluation(np.abs(samples) - 0.4, -np.ones((len(samples), 1)))

        for retain_history in (True, False):
            with self.subTest(retain_history=retain_history):
                observed: list[BoxIteration] = []

                def progress(record: BoxIteration) -> bool:
                    """Retain one copied iteration record and continue the optimization."""
                    observed.append(record)
                    return False

                result = optimize_box(evaluator, domain, domain, sampler=sampler, progress=progress, options={
                    "number_samples": 3,
                    "maximum_exploration_iterations": 0,
                    "maximum_consolidation_iterations": 1,
                    "retain_history": retain_history,
                    "apply_leanness": "always",
                })
                self.assertEqual(result["n_iterations"], 1)
                self.assertEqual(len(result["iterations"]), int(retain_history))
                self.assertEqual(len(observed), 1)
                np.testing.assert_allclose(result["candidate_box"].lower, [-0.4], rtol=0.0, atol=1e-15)
                np.testing.assert_allclose(result["candidate_box"].upper, [0.4], rtol=0.0, atol=1e-15)
                timings = observed[0]["timings"]
                stages = [timings["generate"], timings["adapt_growth"], timings["evaluate"], timings["label"],
                          timings["trimming_order"], timings["trim"], timings["leanness"], timings["measure"]]
                self.assertTrue(all(np.isfinite(seconds) and seconds >= 0.0 for seconds in stages))
                self.assertTrue(np.isfinite(timings["total"]) and timings["total"] >= 0.0)
                self.assertLessEqual(sum(stages), timings["total"] + 0.01)
                self.assertLessEqual(timings["total"], result["elapsed_seconds"] + 0.01)

    def test_component_cut_timings_and_membership_remain_available_without_diagnostics(self) -> None:
        """Remove one rejected row under a one-construction cap and retain native timings and applied-box evidence."""
        domain = DesignBox([0.0], [1.0])
        samples = np.array([[0.2], [0.8], [1.0]])
        outcome = trim_components_with_strategies(
            [CandidateRegion.box_region(domain)], ComponentLayout([[0]], 1), samples,
            [True, True, False], [True, True, True], [-1.0, -1.0, 1.0],
            options={"passes": "single", "order": "score-ascending", "maximum_candidates": 1,
                     "retain_diagnostics": False},
        )
        trimmed = outcome["trimming"]
        self.assertIsNotNone(trimmed)
        assert trimmed is not None
        np.testing.assert_array_equal(trimmed["is_inside"], [True, True, False])
        np.testing.assert_array_equal(trimmed["candidate_regions"][0].contains(samples), [True, True, False])
        self.assertEqual(trimmed["applied_box_components"], [0])
        self.assertIsNone(trimmed["diagnostics"])
        self.assertEqual(outcome["work"]["trial_regions"], 0)
        self.assertEqual(outcome["work"]["final_regions"], 1)
        self.assertIn("trial_membership", [item["operation"] for item in outcome["work"]["membership_admissions"]])
        timings = trimmed["timings"]
        self.assertIsNotNone(timings)
        assert timings is not None
        self.assertTrue(all(np.isfinite(seconds) and seconds >= 0.0
                            for seconds in (timings["propose"], timings["rank"], timings["apply"])))
