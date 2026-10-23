"""Protect headless native projection alignment, producing inputs, and callback errors."""

import json
import unittest

import numpy as np

from designopt_rust import DesignBox, DesignEvaluation, XRayDomain, XRayEvaluation, compute_xray_projections
from designopt_rust.contracts import FloatArray


class NativeXRayBehavior(unittest.TestCase):
    """Check sampled evidence without inferring continuous-region certification."""

    def test_projection_preserves_channels_work_and_inactive_model_rejection(self) -> None:
        """Activation changes ordinary limits while raw positive-infinity rejection stays visible."""
        outer = DesignBox([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        solution = DesignBox([0.2, 0.2, 0.2], [0.4, 0.4, 0.4])
        domain = XRayDomain(outer, solution, ["performance"], desired_pairs=[[0, 1]], samples_per_pair=8, batch_size=3)
        config = json.loads(domain.configuration_json)
        config["quantities"][0]["active"] = False
        domain = XRayDomain.from_json(json.dumps(config))
        rows = 0
        calls = 0

        def evaluator(samples: FloatArray) -> XRayEvaluation:
            """Return aligned raw measures and converted deficits from a copied sample batch."""
            nonlocal rows, calls
            calls += 1
            rows += samples.shape[0]
            measures = samples[:, :1].copy()
            deficits = np.ones((samples.shape[0], 1))
            deficits[0, 0] = np.inf
            result = XRayEvaluation(DesignEvaluation(deficits), performance_measure=measures)
            samples[:] = 999.0
            return result

        result = compute_xray_projections(domain, evaluator, seed=17, maximum_seconds=5.0)
        self.assertEqual(rows, 8)
        self.assertEqual(result["evaluation_batches"], calls)
        self.assertEqual(result["progress"]["evaluated_rows"], 8)
        self.assertEqual(result["progress"]["completed_pairs"], 1)
        self.assertFalse(result["work_plan"]["hard_deadline_enforced"])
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
        self.assertTrue(np.all(np.isneginf(projection["performance_deficit"][~rejected])))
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


if __name__ == "__main__":
    unittest.main()
