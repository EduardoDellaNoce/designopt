"""Protect the run records, options, and samplers that box and component solution spaces return to Python."""

from __future__ import annotations

import unittest

import numpy as np
from numpy.typing import NDArray

from designoptrs import (
    CandidateRegion, ComponentLayout, DesignBox, DesignEvaluation, box_sso_defaults, initialize_component_regions,
    optimize_box, optimize_components, sample_all_feasible, sample_individual_feasible, sample_region, trim_box,
    trim_components,
)
from designoptrs.contracts import (
    BoxSsoOptions, ComponentIterationRecord, ComponentOptimizationResult, ComponentSsoOptions, ComponentTrimResult,
)

FloatArray = NDArray[np.float64]

STAGES = {
    "adapt_growth_rate", "grow", "generate", "evaluate", "label", "count", "shape", "prepare",
    "trimming_order", "trim", "leanness", "measure", "convergence", "total",
}


class SsoRunRecords(unittest.TestCase):
    """Check that the native records and options of solution space runs reach Python unchanged."""

    def test_box_run_reports_shared_stage_names_summary_and_metadata(self) -> None:
        """A box run reports the shared stage names, the run summary, the generator state, and evaluator metadata.

        The evaluator attaches one marker object to each evaluation. With `save_evaluation_metadata`, each
        iteration record returns that object unchanged. The options echo the three new controls.
        Regression: the old timing key `adapt_growth`, missing run-summary keys, or metadata that does not reach
        Python.
        """
        domain = DesignBox([-1.0], [1.0])
        marker = {"batch": "first"}

        def evaluator(samples: FloatArray) -> DesignEvaluation:
            """Accept the rows inside [-0.4, 0.4] and attach the marker object."""
            return DesignEvaluation(np.abs(samples) - 0.4, metadata=marker)

        result = optimize_box(evaluator, domain, domain, seed=3, options={
            "number_samples": 20, "maximum_exploration_iterations": 1, "maximum_consolidation_iterations": 1,
            "retain_history": True, "save_evaluation_metadata": True,
            "minimum_growth_exponent": 0.5, "leanness_order": "score-descending",
        })
        record = result["iterations"][0]
        self.assertEqual(set(record["timings"]), STAGES)
        self.assertIs(record["evaluation_metadata"], marker)
        self.assertIsNone(result["evaluator_snapshot"])
        summary = result["operation_summary"]
        self.assertEqual(summary["total_evaluations"], result["evaluated_rows"])
        self.assertEqual(summary["exploration_iterations"] + summary["consolidation_iterations"], result["n_iterations"])
        self.assertEqual(set(result["finalization_timings"]), {"leanness", "total"})
        state = result["initial_rng_state"]
        assert state is not None
        self.assertEqual(len(state["seed"]), 32)
        self.assertEqual(state["word_pos"], 0)
        self.assertEqual(result["options"]["minimum_growth_exponent"], 0.5)
        self.assertEqual(result["options"]["leanness_order"], "score-descending")
        self.assertIn("maximum_exploration_iterations", result["effective_options"])
        defaults = box_sso_defaults()
        self.assertEqual(defaults["minimum_growth_exponent"], 1.0)
        self.assertEqual(defaults["leanness_order"], "score-ascending")
        self.assertFalse(defaults["save_evaluation_metadata"])

    def test_evaluator_snapshot_runs_once_before_the_first_batch(self) -> None:
        """The snapshot callable sees the evaluator before any batch, and its object becomes the result key.

        The evaluator counts its calls, and the snapshot returns that count in a new dictionary. Box and component
        runs then report the dictionary itself with a count of zero; without the keyword the key is None, and an
        exception of the callable propagates unchanged.
        Regression: the `evaluator_snapshot` keyword is missing, the snapshot runs after a batch, or its object is
        copied or lost.
        """
        domain = DesignBox([-1.0], [1.0])
        calls: list[int] = []

        def evaluator(samples: FloatArray) -> DesignEvaluation:
            """Accept the rows inside [-0.4, 0.4] and count the call."""
            calls.append(len(samples))
            return DesignEvaluation(np.abs(samples) - 0.4)

        snapshots: list[dict[str, int]] = []

        def snapshot(source: object) -> dict[str, int]:
            """Record the evaluator call count when the run takes its snapshot."""
            self.assertIs(source, evaluator)
            snapshots.append({"calls": len(calls)})
            return snapshots[-1]

        options: BoxSsoOptions = {"number_samples": 10, "maximum_exploration_iterations": 1,
                                  "maximum_consolidation_iterations": 1}
        component_options: ComponentSsoOptions = {"number_samples": 10, "maximum_exploration_iterations": 1,
                                                  "maximum_consolidation_iterations": 1}
        box = optimize_box(evaluator, domain, domain, seed=3, options=options, evaluator_snapshot=snapshot)
        self.assertIs(box["evaluator_snapshot"], snapshots[0])
        self.assertEqual(snapshots[0], {"calls": 0})
        self.assertGreater(len(calls), 0)
        layout = ComponentLayout([[0]], 1)
        regions = initialize_component_regions(domain, domain, layout)
        calls.clear()
        component = optimize_components(evaluator, regions, domain, layout, seed=3, options=component_options,
                                        evaluator_snapshot=snapshot)
        self.assertEqual(len(snapshots), 2)
        self.assertIs(component["evaluator_snapshot"], snapshots[1])
        self.assertEqual(snapshots[1], {"calls": 0})
        self.assertIsNone(optimize_box(evaluator, domain, domain, seed=3, options=options)["evaluator_snapshot"])
        failure = LookupError("snapshot failed")

        def failing(source: object) -> object:
            """Raise the original snapshot failure."""
            raise failure

        with self.assertRaises(LookupError) as raised:
            optimize_box(evaluator, domain, domain, seed=3, options=options, evaluator_snapshot=failing)
        self.assertIs(raised.exception, failure)

    def test_component_records_report_removed_exclusions_and_their_typed_keys(self) -> None:
        """Component trim and iteration records report `all_requested_exclusions_removed`, and the typed records name it.

        A trim that removes the one rejected row reports True. An iteration with a trim reports a Boolean.
        The typed records declare the signal, the evaluator metadata keys, and the good and physically feasible
        sample counts that the runtime returns.
        Regression: the converters forget the native method-based signal, or `ComponentIterationRecord` and
        `ComponentOptimizationResult` omit `evaluation_metadata`, `evaluator_snapshot`, `number_good`, and
        `number_physically_feasible`.
        """
        domain = DesignBox([0.0], [1.0])
        layout = ComponentLayout([[0]], 1)
        regions = initialize_component_regions(domain, domain, layout)
        samples = np.array([[0.4], [0.5], [0.9]])
        trim = trim_components(regions, layout, samples, [True, True, False], [True, True, False], [0.0, 0.0, 1.0])
        self.assertEqual(trim["residual_exclusion_indices"], [])
        self.assertIs(trim["all_requested_exclusions_removed"], True)

        def evaluator(rows: FloatArray) -> DesignEvaluation:
            """Accept the rows inside [0.3, 0.7]."""
            return DesignEvaluation(np.abs(rows - 0.5) - 0.2)

        result = optimize_components(evaluator, regions, domain, layout, seed=4, options={
            "number_samples": 10, "maximum_exploration_iterations": 1, "maximum_consolidation_iterations": 1})
        record = result["iterations"][0]
        self.assertIsNotNone(record["residual_exclusion_indices"])
        self.assertIsInstance(record["all_requested_exclusions_removed"], bool)
        typed = {
            "ComponentTrimResult": (ComponentTrimResult, trim, {"all_requested_exclusions_removed"}),
            "ComponentIterationRecord": (ComponentIterationRecord, record,
                                         {"all_requested_exclusions_removed", "evaluation_metadata",
                                          "number_good", "number_physically_feasible"}),
            "ComponentOptimizationResult": (ComponentOptimizationResult, result, {"evaluator_snapshot"}),
        }
        for name, (contract, runtime, keys) in typed.items():
            with self.subTest(record=name):
                declared = contract.__required_keys__ | contract.__optional_keys__
                self.assertLessEqual(keys, declared)
                self.assertLessEqual(keys, set(runtime))

    def test_box_trimming_starts_from_the_sample_bounding_box_without_a_candidate(self) -> None:
        """Without a candidate box, trimming starts from the strict bounding box of the rows.

        Regression: `trim_box` requires a candidate, or the residual exclusion rows are missing from the record.
        """
        samples = np.array([[0.1], [0.5], [0.9]])
        result = trim_box(samples, [True, True, False], [[2]])
        np.testing.assert_allclose(result["candidate_box"].lower, [0.1])
        self.assertLess(result["candidate_box"].upper[0], 0.9)
        self.assertEqual(result["residual_exclusion_indices"], [])
        self.assertTrue(result["all_requested_exclusions_removed"])

    def test_component_samplers_accept_the_partition_and_joint_controls(self) -> None:
        """The joint sampler and the partial layout reach the native component samplers.

        Regression: `sample_all_feasible`, the partial `ComponentLayout`, or the per-component proposal cap is
        missing, or the renamed sampler keys `maximum_evaluations` and `maximum_refill_batch_size` are rejected.
        """
        regions = [CandidateRegion.box_region(DesignBox([0.0], [1.0])), CandidateRegion.box_region(DesignBox([0.0], [1.0]))]
        layout = ComponentLayout([[0], [1]], 2)
        joint = sample_all_feasible(regions, layout, 20, seed=3, options={"maximum_refill_batch_size": 7})
        self.assertEqual(joint["samples"].shape, (20, 2))
        self.assertEqual(joint["attempted_count"], 40)
        self.assertEqual(joint["batches"], 3)
        partial = ComponentLayout([[0]], 2, require_complete=False)
        self.assertFalse(partial.require_complete)
        with self.assertRaises(ValueError):
            ComponentLayout([[0]], 2)
        capped = sample_individual_feasible(
            regions, layout, 5, seed=3, maximum_evaluations_per_component=2,
            options={"maximum_evaluations": 100},
        )
        self.assertEqual(capped["termination"], "proposal-limit")
        with self.assertRaisesRegex(ValueError, "unknown sampling option: maximum_proposals"):
            sample_region(regions[0], 3, options={"maximum_proposals": 10})  # type: ignore[typeddict-unknown-key]


if __name__ == "__main__":
    unittest.main()
