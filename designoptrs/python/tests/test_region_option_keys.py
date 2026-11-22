"""Protect the region option keys of the binding: evidence bounding, the measure row cap, and score-free contains."""

from __future__ import annotations

import unittest
from typing import cast

import numpy as np

from designoptrs import CandidateRegion, DesignBox, estimate_region_measure
from designoptrs.contracts import BoxRegionOptions, HullRegionOptions, MeasureOptions


class RegionOptionKeyBehavior(unittest.TestCase):
    """Use small fixed regions to check that each new key reaches the native option it names."""

    def test_evidence_options_keep_geometry_and_reject_unknown_keys(self) -> None:
        """keep_defining_rows_only is accepted by box and hull factories and leaves their geometry unchanged."""
        domain = DesignBox([0.0, 0.0], [1.0, 1.0])
        samples = np.array([[0.2, 0.2], [0.8, 0.3], [0.5, 0.9], [0.5, 0.5], [0.95, 0.95]])
        inside = np.array([True, True, True, True, False])
        box_options: BoxRegionOptions = {"keep_defining_rows_only": True}
        hull_options: HullRegionOptions = {"keep_defining_rows_only": True}
        queries = np.array([[0.5, 0.4], [0.9, 0.9], [0.2, 0.2], [0.1, 0.8]])
        candidate = DesignBox([0.2, 0.2], [0.8, 0.8])
        for default, bounded in (
            (CandidateRegion.box_region(domain, candidate),
             CandidateRegion.box_region(domain, candidate, options=box_options)),
            (CandidateRegion.fit_box(domain, samples, inside),
             CandidateRegion.fit_box(domain, samples, inside, options=box_options)),
            (CandidateRegion.fit_hull(domain, samples, inside),
             CandidateRegion.fit_hull(domain, samples, inside, options=hull_options)),
        ):
            with self.subTest(kind=default.kind):
                np.testing.assert_array_equal(default.contains(queries), bounded.contains(queries))
                self.assertEqual(default.exact_measure(), bounded.exact_measure())
        with self.assertRaises(ValueError):
            CandidateRegion.box_region(domain, options=cast("BoxRegionOptions", {"keep_all_rows": True}))

    def test_measure_row_cap_rejects_an_unaffordable_estimate(self) -> None:
        """maximum_membership_rows below the requested count stops before classification with work-limit."""
        region = CandidateRegion.box_region(DesignBox([0.0], [1.0]), DesignBox([0.0], [0.5]))
        affordable: MeasureOptions = {"number_samples": 100, "prefer_exact": False, "maximum_membership_rows": 100}
        estimate = estimate_region_measure(region, options=affordable)
        self.assertEqual(estimate["evaluations"], 100)
        capped: MeasureOptions = {"number_samples": 100, "prefer_exact": False, "maximum_membership_rows": 99}
        with self.assertRaises(RuntimeError) as raised:
            estimate_region_measure(region, options=capped)
        self.assertEqual(getattr(raised.exception, "geometry_status", None), "work-limit")
        # The former key was renamed without an alias.
        with self.assertRaises(ValueError):
            estimate_region_measure(region, options=cast("MeasureOptions", {"maximum_evaluations": 100}))

    def test_proposal_slack_batch_size_and_witness_source_reach_the_native_options(self) -> None:
        """The new region keys reach native code: proposal-box slack, measure batches, and the witness source.

        A fitted box with slack one proposes in the box of the outside evidence, while membership stays. The
        measure echoes its batch size and keeps the estimate of one batch. A wrong witness source is a ValueError.
        Regression: `sampling_box_slack`, `evaluation_batch_size`, `witness_source`, or the geometry key
        `linear_program_tolerance` is rejected as unknown.
        """
        domain = DesignBox([0.0], [1.0])
        samples = np.array([[0.4], [0.5], [0.9]])
        inside = np.array([True, True, False])
        tight = CandidateRegion.fit_box(domain, samples, inside)
        loose = CandidateRegion.fit_box(domain, samples, inside, options={"sampling_box_slack": 1.0})
        self.assertGreater(loose.sampling_box.upper[0], tight.sampling_box.upper[0])
        np.testing.assert_array_equal(tight.contains(samples), loose.contains(samples))
        one: MeasureOptions = {"number_samples": 50, "prefer_exact": False}
        batched: MeasureOptions = {"number_samples": 50, "prefer_exact": False, "evaluation_batch_size": 7}
        reference = estimate_region_measure(tight, options=one)
        estimate = estimate_region_measure(tight, options=batched)
        self.assertEqual(estimate["evaluation_batch_size"], 7)
        self.assertEqual(estimate["value"], reference["value"])
        estimate_region_measure(tight, options=one, geometry_work={"linear_program_tolerance": 1e-8})
        with self.assertRaisesRegex(ValueError, "witness_source"):
            CandidateRegion.planar(DesignBox([0.0, 0.0], [1.0, 1.0]), [([0.5, 0.5], [1.0, 0.0], [1.0, 1.0])],
                                   options={"witness_source": "rows"})  # type: ignore[typeddict-item]

    def test_contains_gives_labels_where_scores_overflow(self) -> None:
        """contains returns the classify labels of a far row whose box score overflows, while classify fails."""
        region = CandidateRegion.box_region(DesignBox([-1e10], [1e10]), DesignBox([0.0], [1e-300]))
        rows = np.array([[1e10], [0.0]])
        np.testing.assert_array_equal(region.contains(rows), [False, True])
        with self.assertRaises(RuntimeError):
            region.classify(rows)


if __name__ == "__main__":
    unittest.main()
