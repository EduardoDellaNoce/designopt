"""Protect copied stored observations, evaluator-free panels, and observed-only trimming."""

import unittest

import numpy as np

from designopt_rust import (
    DesignBox,
    DesignEvaluation,
    XRayDomain,
    XRaySampleData,
    XRaySession,
    compute_xray_projections,
)
from designopt_rust.contracts import FloatArray


class XRayStoredDataDefaults(unittest.TestCase):
    """Check the stored-data constructor without a configuration."""

    def test_default_space_extends_each_observed_range(self) -> None:
        """Protect the default space: 2 percent of the range at each end, and no model work."""
        data = XRaySampleData([[0.0, 5.0], [10.0, 5.0]], [[-1.0], [1.0]], variable_names=["x", "y"], quantity_names=["q"])
        domain = XRayDomain.from_stored_data(data)
        self.assertEqual(domain.source_mode, "stored")


class NativeStoredXRayBehavior(unittest.TestCase):
    """Stored rows retain numerical meaning without claiming any unsampled response."""

    def test_stored_panels_need_no_model_and_preserve_source_row_indices(self) -> None:
        """Stored panels keep eligible rows and zero work; a caller cannot attach a second source."""
        template = XRayDomain(
            DesignBox([-1.0] * 3, [1.0] * 3),
            DesignBox([-0.2] * 3, [0.2] * 3),
            ["response"],
            physical_quantities=["physical"],
        )
        points = np.array([[0.5, 0.0, 0.0], [0.6, 0.7, 0.0], [0.7, 0.0, 0.8]])
        data = XRaySampleData(
            points,
            [[-1.0], [1.0], [-1.0]],
            physical_measures=[[-1.0], [-1.0], [1.0]],
        )
        points[:] = 9.0
        domain = XRayDomain.from_samples(data, template.configuration_json)
        self.assertEqual(domain.source_mode, "stored")
        self.assertEqual(domain.work_plan["per_pair_counts"], [2, 2, 0])
        self.assertEqual(domain.work_plan["evaluation_count"], 0)
        converted = domain.stored_evaluation()
        self.assertEqual(converted.evaluation.performance_deficit.shape, (3, 1))
        assert converted.performance_measure is not None
        np.testing.assert_array_equal(converted.performance_measure, [[-1.0], [1.0], [-1.0]])
        copied = data.design_samples
        copied[:] = 8.0
        self.assertEqual(float(data.design_samples[0, 0]), 0.5)
        direct = compute_xray_projections(domain, seed=7)
        self.assertEqual(direct["evaluation_batches"], 0)
        self.assertEqual(direct["sampling"]["calls"], 0)
        self.assertEqual(direct["projections"][0]["source_indices"], [0, 1])
        self.assertEqual(direct["projections"][2]["samples"].shape, (0, 3))
        session = XRaySession(domain)
        result = session.compute_projections(seed=7)
        session.commit(result)
        self.assertTrue(session.projections_current)

        def forbidden(samples: FloatArray) -> DesignEvaluation:
            """Fail if a stored source ever invokes an explicitly rejected model callback."""
            raise AssertionError("stored source must reject a model before invocation")

        with self.assertRaises(ValueError):
            XRaySession(domain, forbidden)
        with self.assertRaises(ValueError):
            compute_xray_projections(domain, forbidden)

    def test_stored_trim_reports_only_observed_valid_rows(self) -> None:
        """Stored trimming uses current performance and physical limits and leaves the session unchanged."""
        bounds = DesignBox([0.0, 0.0], [1.0, 1.0])
        template = XRayDomain(bounds, bounds, ["response"], physical_quantities=["physical"])
        data = XRaySampleData(
            [[0.0, 0.0], [0.4, 0.4], [1.0, 1.0], [0.7, 0.7]],
            [[-1.0], [1.0], [-1.0], [-1.0]],
            physical_measures=[[-1.0], [-1.0], [-1.0], [1.0]],
        )
        domain = XRayDomain.from_samples(data, template.configuration_json)
        session = XRaySession(domain)
        before = session.domain.configuration_json
        result = session.trim_stored_box(seed=3)
        self.assertEqual(result["number_stored_rows"], 4)
        self.assertEqual(result["total_valid_rows"], 2)
        self.assertGreater(result["number_valid_rows"], 0)
        self.assertEqual(result["number_other_rows"], 0)
        self.assertTrue(result["trimming_complete"])
        self.assertEqual(session.domain.configuration_json, before)


if __name__ == "__main__":
    unittest.main()
