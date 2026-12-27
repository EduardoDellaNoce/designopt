"""Protect full native Latin controls, direct-criterion chains, and complete-batch region sampling evidence."""

from __future__ import annotations

import unittest

import numpy as np
from numpy.typing import NDArray

from designoptrs import DesignBox, sample_box_region, sample_hit_and_run, sample_latin_hypercube_with_options
from designoptrs.contracts import CoreHitAndRunOptions

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


class CoreSamplingWorkflows(unittest.TestCase):
    """Keep sampling work counts, optional evidence, copied callbacks, and ordinary partial outcomes truthful."""

    def test_low_discrepancy_blocks_preserve_order_and_seed(self) -> None:
        """Check sequence selection, start index and scrambling through the Python binding."""
        from designoptrs import halton_sample, sobol_sample

        box = DesignBox([0.0], [1.0])
        for sample, expected in ((halton_sample, 0.25), (sobol_sample, 0.75)):
            self.assertEqual(sample(box, 1, start_index=2)[0, 0], expected)
            rows = sample(box, 5, scramble=True, seed=7)
            np.testing.assert_array_equal(rows[2:], sample(box, 3, start_index=2, scramble=True, seed=7))
            self.assertFalse(np.array_equal(rows, sample(box, 5, scramble=True, seed=8)))
            with self.assertRaises(TypeError):
                sample(box, 2, start_index=True)

    def test_modified_lloyd_keeps_actual_geometry_work_and_nonconverged_resource_caps(self) -> None:
        """Native vertex means retain outside vertices while rejected proposals and zero-work caps preserve valid samples."""
        from designoptrs import relax_lloyd_unit

        samples = np.array([[0.1, 0.1], [0.8, 0.15], [0.2, 0.75], [0.9, 0.9], [0.43, 0.4], [0.55, 0.8]])
        original = samples.copy()
        result = relax_lloyd_unit(samples, options={"maximum_iterations": 1, "tolerance": 0.0,
                                                  "retain_history": True, "retain_geometry": True})
        self.assertEqual(result["termination"], "maximum-iterations")
        self.assertFalse(result["converged"])
        self.assertEqual(result["iterations"], 1)
        np.testing.assert_array_equal(samples, original)
        work = result["work"]
        self.assertEqual(work["total"], work["triangulation_tests"] + work["simplex_tests"] + work["site_tests"]
                         + work["vertex_comparisons"] + work["separation_pairs"])
        self.assertGreater(work["triangulation_tests"], 0)
        geometry = result["last_geometry"]
        history = result["history"]
        assert geometry is not None and history is not None
        self.assertTrue(geometry["complete"] and geometry["committed"])
        self.assertEqual(geometry["sites"].shape, (7, 2))
        self.assertTrue(np.any((geometry["vertices"] < 0.0) | (geometry["vertices"] > 1.0)))
        self.assertEqual(history[0]["boundary_rejections"], 3)
        for row, accepted in enumerate(geometry["accepted"]):
            if not accepted:
                np.testing.assert_array_equal(result["samples"][row], original[row])
        limited = relax_lloyd_unit(samples, options={"maximum_geometry_work": 0})
        self.assertEqual(limited["termination"], "maximum-geometry-work")
        self.assertFalse(limited["converged"])
        self.assertEqual(limited["iterations"], 0)
        self.assertEqual(limited["work"]["total"], 0)
        self.assertIsNone(limited["initial_minimum_l1"])
        np.testing.assert_array_equal(limited["samples"], original)
        with self.assertRaises(TypeError):
            relax_lloyd_unit(samples, options={"maximum_iterations": True})

    def test_latin_lloyd_retains_every_candidate_cap_status_and_free_coordinate_mapping(self) -> None:
        """Latin integration preserves independent cap evidence and unit-to-physical column mapping without requiring candidate history."""
        bounds = DesignBox([0.0, 7.0, 0.0], [1.0, 7.0, 1.0])
        result = sample_latin_hypercube_with_options(bounds, 6, options={"iterations": 2,
                                                   "optimization": {"method": "lloyd", "options": {
                                                       "maximum_iterations": 1, "maximum_geometry_work": 0}}}, seed=2)
        self.assertIsNone(result["history"])
        self.assertEqual(result["lloyd_free_coordinates"], [0, 2])
        self.assertEqual(result["lloyd_terminations"], ["maximum-geometry-work", "maximum-geometry-work"])
        work = result["lloyd_work"]
        selected = result["lloyd"]
        assert work is not None and selected is not None
        self.assertEqual(work["total"], 0)
        self.assertFalse(selected["converged"])
        np.testing.assert_array_equal(selected["samples"], result["samples"][:, [0, 2]])
        np.testing.assert_array_equal(result["samples"][:, 1], np.full(6, 7.0))

    def test_latin_strength_two_strata_and_explicit_optimization_evidence(self) -> None:
        """Strength-two native designs retain Latin strata and fixed coordinates when optimization is explicitly disabled."""
        bounds = DesignBox([0.0, 0.0, 7.0], [1.0, 1.0, 7.0])
        result = sample_latin_hypercube_with_options(bounds, 9, options={"strength": 2, "scramble": False,
                                                   "criterion": "maximin", "optimization": "none", "iterations": 2,
                                                   "retain_history": True}, seed=4)
        self.assertEqual(result["candidates"], 2)
        self.assertEqual(result["proposed_swaps"], 0)
        self.assertEqual(result["accepted_swaps"], 0)
        history = result["history"]
        assert history is not None
        self.assertEqual(len(history), 2)
        self.assertIsNone(history[0]["discrepancy"])
        samples = result["samples"]
        for column in range(2):
            np.testing.assert_array_equal(np.sort(np.floor(samples[:, column] * 9).astype(int)), np.arange(9))
        coarse = np.floor(samples[:, :2] * 3).astype(int)
        self.assertEqual(len({tuple(row) for row in coarse}), 9)
        np.testing.assert_array_equal(samples[:, 2], np.full(9, 7.0))
        plain = sample_latin_hypercube_with_options(bounds, 3)
        self.assertIsNone(plain["history"])
        with self.assertRaises(TypeError):
            sample_latin_hypercube_with_options(bounds, True)
        self.assertRaises(TypeError, sample_latin_hypercube_with_options,
                          bounds, 3, options={"scramble": 1})

    def test_hit_and_run_budget_counts_and_original_callback_failure(self) -> None:
        """A zero predicate budget returns honest partial evidence and copied predicate arguments preserve source arrays."""
        bounds = DesignBox([0.0], [1.0])
        calls: list[int] = []
        failure = RuntimeError("original chain criterion")

        def accept(rows: FloatArray) -> BoolArray:
            """Accept copied rows and record actual batch sizes."""
            calls.append(len(rows))
            labels = np.ones(len(rows), dtype=np.bool_)
            rows[:] = -99.0
            return labels

        sampled = sample_hit_and_run(bounds, 2, accept, options={"burn_in_steps": 0, "thinning_steps": 1,
                                   "ball_walk_probability": 1.0, "ball_walk_ensure_in_box": True,
                                   "thinning_criterion": "last", "retain_history": True}, seed=2)
        self.assertEqual(sampled["termination"], "sample-count-reached")
        self.assertEqual(sampled["evaluations"], sum(calls))
        self.assertEqual(sampled["calls"], len(calls))
        self.assertTrue(np.all((sampled["samples"] >= 0.0) & (sampled["samples"] <= 1.0)))
        history = sampled["history"]
        assert history is not None
        self.assertEqual(len(history["labels"]), sampled["evaluations"])
        self.assertTrue(np.all(history["evaluated_points"] >= 0.0))

        def broken(_rows: FloatArray) -> BoolArray:
            """Raise one original failure without replacing its identity."""
            raise failure

        with self.assertRaises(RuntimeError) as raised:
            sample_hit_and_run(bounds, 1, broken)
        self.assertIs(raised.exception, failure)

    def test_region_sampling_full_batches_partial_result_and_zero_work(self) -> None:
        """Rejected batches keep original target size and expose partial work independently of Latin candidate evidence."""
        bounds = DesignBox([0.0], [1.0])
        calls: list[int] = []

        def first_only(rows: FloatArray) -> BoolArray:
            """Accept one row from each copied complete proposal batch."""
            calls.append(len(rows))
            labels = np.zeros(len(rows), dtype=np.bool_)
            labels[0] = True
            rows[:] = -10.0
            return labels

        with self.assertRaises(RuntimeError):
            sample_box_region(bounds, 3, criterion=first_only, method="latin-hypercube",
                              latin_options={"scramble": False}, options={"max_iterations": 2}, seed=1)
        calls.clear()
        result = sample_box_region(bounds, 3, criterion=first_only, method="latin-hypercube",
                                   latin_options={"scramble": False, "retain_history": True},
                                   options={"max_iterations": 3, "retain_history": True}, seed=1)
        sampling = result["sampling"]
        self.assertEqual(calls, [3, 3, 3])
        self.assertEqual(sampling["samples"].shape, (3, 1))
        self.assertEqual(sampling["proposals"], 9)
        self.assertEqual(sampling["batches"], 3)
        history = sampling["history"]
        latin = result["latin_batches"]
        assert history is not None and latin is not None
        self.assertEqual(len(latin), 3)
        self.assertEqual(history["proposals"].shape, (9, 1))
        self.assertTrue(np.all(sampling["samples"] >= 0.0))
        calls.clear()
        zero = sample_box_region(bounds, 0, criterion=first_only)
        self.assertEqual(calls, [])
        self.assertEqual(zero["sampling"]["proposals"], 0)
        self.assertIsNone(zero["sampling"]["history"])
        self.assertIsNone(zero["latin_batches"])

    def test_need_sized_uniform_batches_keep_the_samples_with_fewer_proposals(self) -> None:
        """adaptive_batch_size keeps the default samples with fewer proposals and rejects Latin hypercube sampling."""
        bounds = DesignBox([0.0], [1.0])

        def below(rows: FloatArray) -> BoolArray:
            """Accept each row with a coordinate below 0.9, independently of the other rows."""
            return rows[:, 0] < 0.9

        # About 90 percent of the box passes, so the default labels a second batch of 100 rows.
        # The option sizes that batch by the missing rows; both keep the same uniform stream.
        default = sample_box_region(bounds, 100, criterion=below, seed=4)["sampling"]
        adaptive = sample_box_region(bounds, 100, criterion=below, options={"adaptive_batch_size": True}, seed=4)["sampling"]
        np.testing.assert_array_equal(default["samples"], adaptive["samples"])
        self.assertEqual(default["proposals"], 200)
        self.assertLess(adaptive["proposals"], 150)
        with self.assertRaises(ValueError):
            sample_box_region(bounds, 3, criterion=below, method="latin-hypercube", options={"adaptive_batch_size": True})

    def test_pooled_thinning_metric_is_invariant_to_coordinate_units(self) -> None:
        """The pooled thinning distance metric of sample_hit_and_run selects the same states in any coordinate units."""

        def accept(rows: FloatArray) -> BoolArray:
            """Accept every copied row."""
            return np.ones(len(rows), dtype=np.bool_)

        options: CoreHitAndRunOptions = {"burn_in_steps": 20, "thinning_steps": 5, "thinning_normalize_dimensions": False,
                   "thinning_distance_metric": {"source": "pooled", "metric": "seuclidean"}}
        # The chain runs in unit coordinates, so one seed gives the same states in both boxes.
        # Pooled standardization divides each coordinate by its spread, so the selections agree.
        unit = sample_hit_and_run(DesignBox([0.0, 0.0], [1.0, 1.0]), 12, accept, options=options, seed=7)
        wide = sample_hit_and_run(DesignBox([0.0, 0.0], [1000.0, 1.0]), 12, accept, options=options, seed=7)
        np.testing.assert_allclose(wide["samples"] / [1000.0, 1.0], unit["samples"], rtol=0.0, atol=1e-9)
        with self.assertRaises(ValueError):
            # A fixed coordinate has zero pooled variance.
            sample_hit_and_run(DesignBox([0.0, 2.0], [1.0, 2.0]), 3, accept, options=options, seed=7)
        with self.assertRaisesRegex(ValueError, "pooled metrics require only source and metric"):
            sample_hit_and_run(DesignBox([0.0], [1.0]), 2, accept, options={
                "thinning_distance_metric": {"source": "pooled", "metric": "seuclidean", "power": 2.0}})


if __name__ == "__main__":
    unittest.main()
