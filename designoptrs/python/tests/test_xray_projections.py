"""Protect headless native projection alignment, producing inputs, and callback errors."""

import json
import unittest
from typing import TypedDict, cast

import numpy as np

from designoptrs import DesignBox, DesignEvaluation, XRayDomain, XRayEvaluation, compute_xray_projections
from designoptrs.contracts import FloatArray, XRayChunkedMetadata, XRayProjectionResult


class RetainedBatchMetadata(TypedDict):
    """Keep the complete caller payload type through retained projection batches."""

    opaque: LookupError
    uncertainty: FloatArray


class NativeXRayBehavior(unittest.TestCase):
    """Check sampled evidence without inferring continuous-region certification."""

    def test_default_variable_names_are_one_based_as_in_stored_data(self) -> None:
        """The domain constructor names the variables x1, x2, ..., as from_stored_data does."""
        domain = XRayDomain(DesignBox([0.0, 0.0], [1.0, 1.0]), DesignBox([0.2, 0.2], [0.4, 0.4]), ["q"])
        names = [variable["name"] for variable in json.loads(domain.configuration_json)["variables"]]
        self.assertEqual(names, ["x1", "x2"])

    def test_batch_across_pairs_reaches_the_native_run(self) -> None:
        """Batches across pairs cut the evaluator calls and keep the samples and labels."""
        box = DesignBox([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        results: dict[bool, XRayProjectionResult[None]] = {}
        calls = {}
        for batch in (False, True):
            domain = XRayDomain(box, box, ["p"], samples_per_pair=4, batch_size=12, batch_across_pairs=batch)
            count = 0

            def evaluator(samples: FloatArray) -> DesignEvaluation:
                """Return the first coordinate minus one half and count the calls."""
                nonlocal count
                count += 1
                return DesignEvaluation(samples[:, :1] - 0.5)

            results[batch] = compute_xray_projections(domain, evaluator, seed=3, maximum_seconds=5.0)
            calls[batch] = count
            self.assertIs(json.loads(results[batch]["configuration_json"])["batch_across_pairs"], batch)
        # Three pairs of four samples need three calls one pair at a time, and one call of 12 rows across pairs.
        self.assertEqual(calls, {False: 3, True: 1})
        for old, new in zip(results[False]["projections"], results[True]["projections"], strict=True):
            np.testing.assert_array_equal(new["samples"], old["samples"])
            np.testing.assert_array_equal(new["is_good_performance"], old["is_good_performance"])

    def test_projection_preserves_channels_work_and_inactive_model_rejection(self) -> None:
        """Activation changes labels while raw margins and positive-infinity rejection stay visible."""
        outer = DesignBox([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        solution = DesignBox([0.2, 0.2, 0.2], [0.4, 0.4, 0.4])
        domain = XRayDomain(outer, solution, ["performance"], desired_pairs=[[0, 1]], samples_per_pair=8, batch_size=3)
        config = json.loads(domain.configuration_json)
        config["quantities"][0]["active"] = False
        domain = XRayDomain.from_json(json.dumps(config))
        rows = 0
        calls = 0

        def evaluator(samples: FloatArray) -> XRayEvaluation[None]:
            """Return aligned raw measures and converted deficits from a copied sample batch."""
            nonlocal rows, calls
            calls += 1
            rows += samples.shape[0]
            measures = samples[:, :1].copy()
            deficits = np.ones((samples.shape[0], 1))
            deficits[0, 0] = np.inf
            result: XRayEvaluation[None] = XRayEvaluation(DesignEvaluation(deficits), performance_measure=measures)
            samples[:] = 999.0
            return result

        result = compute_xray_projections(domain, evaluator, seed=17, maximum_seconds=5.0)
        self.assertEqual(rows, 8)
        self.assertEqual(result["evaluation_batches"], calls)
        self.assertEqual(result["progress"]["evaluated_rows"], 8)
        self.assertEqual(result["progress"]["completed_pairs"], 1)
        self.assertEqual(result["work_plan"]["source_mode"], "model")
        self.assertEqual(result["work_plan"]["per_pair_counts"], [])
        self.assertEqual(json.loads(result["configuration_json"]), config)
        self.assertEqual(json.loads(result["producing_configuration"]["configuration"]), config)
        projection = result["projections"][0]
        self.assertTrue(np.all((projection["samples"][:, 2] >= 0.2) & (projection["samples"][:, 2] <= 0.4)))
        raw = projection["performance_measure"]
        assert raw is not None
        np.testing.assert_array_equal(raw, projection["samples"][:, :1])
        self.assertEqual(int(np.count_nonzero(projection["model_rejected"])), calls)
        rejected = projection["model_rejected"]
        self.assertTrue(np.all(np.isposinf(projection["performance_deficit"][rejected])))
        self.assertTrue(np.all(projection["performance_deficit"][~rejected] == 1.0))
        np.testing.assert_array_equal(projection["performance_active"], [False])
        self.assertIsNone(projection["physical_measure"])

    def test_projection_callback_errors_keep_identity_and_invalid_deadlines_do_no_work(self) -> None:
        """A model failure propagates intact; invalid time limits fail before evaluation."""
        domain = XRayDomain(DesignBox([0.0, 0.0], [1.0, 1.0]), DesignBox([0.2, 0.2], [0.4, 0.4]), ["p"], samples_per_pair=2)
        sentinel = LookupError("projection model failed")
        calls = 0

        def failed(samples: FloatArray) -> DesignEvaluation:
            """Raise one specific model exception and count entry."""
            nonlocal calls
            calls += 1
            raise sentinel

        with self.assertRaises(ValueError):
            compute_xray_projections(domain, failed, maximum_seconds=0.0)
        self.assertEqual(calls, 0)
        with self.assertRaises(LookupError) as context:
            compute_xray_projections(domain, failed)
        self.assertIs(context.exception, sentinel)
        self.assertEqual(calls, 1)

    def test_batch_metadata_preserves_opaque_payloads_and_exact_integer_channels(self) -> None:
        """Three one-row batches retain every metadata field and unsigned integers above float64 precision."""
        box = DesignBox([0.0, 0.0], [1.0, 1.0])
        domain = XRayDomain(box, box, ["p"], samples_per_pair=3, batch_size=1)
        payload = LookupError("retained opaque evidence")
        callbacks = 0

        def evaluator(samples: FloatArray) -> XRayEvaluation[RetainedBatchMetadata]:
            """Return row-aligned channels plus an opaque Python payload without serialization."""
            nonlocal callbacks
            callbacks += 1
            integers = np.array([[2**53 + callbacks]], dtype=np.uint64)
            return XRayEvaluation[RetainedBatchMetadata](
                DesignEvaluation(-np.ones((samples.shape[0], 1))),
                numeric_channels={"exact_integer": integers},
                metadata={"opaque": payload, "uncertainty": 10 * samples[:, :1]},
            )

        result = compute_xray_projections(domain, evaluator)
        projection = result["projections"][0]
        retained = projection["evaluator_output"]
        assert isinstance(retained, dict)
        metadata = cast(XRayChunkedMetadata[RetainedBatchMetadata], retained)
        self.assertEqual(metadata["chunk_lengths"], (1, 1, 1))
        self.assertEqual(len(metadata["batch_metadata"]), 3)
        for row, retained_batch in enumerate(metadata["batch_metadata"]):
            assert isinstance(retained_batch, dict)
            batch = cast(RetainedBatchMetadata, retained_batch)
            self.assertIs(batch["opaque"], payload)
            np.testing.assert_allclose(batch["uncertainty"], 10 * projection["samples"][row : row + 1, :1])
        integers = projection["numeric_channels"]["exact_integer"]
        np.testing.assert_array_equal(integers[:, 0], np.array([2**53 + 1, 2**53 + 2, 2**53 + 3], dtype=np.uint64))
        self.assertEqual(integers.dtype, np.dtype("uint64"))
        self.assertFalse(integers.flags.writeable)
        self.assertEqual(result["work_plan"]["retained_numeric_bytes"], 48)


if __name__ == "__main__":
    unittest.main()
