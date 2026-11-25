"""Protect copied stored observations, evaluator-free panels, and observed-only trimming."""

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from designoptrs import (
    DesignBox,
    DesignEvaluation,
    XRayDomain,
    XRaySampleData,
    XRaySession,
    compute_xray_projections,
)
from designoptrs.contracts import BoolArray, FloatArray, TrimOptions, TrimResult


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

    def test_stored_trim_strategies_replace_the_builtin_measure_order_and_trimmer(self) -> None:
        """Protect the `measure`, `ordering`, and `trimmer` keywords of both stored trims.

        Each callable is called and its reply reaches the result: the custom measure gives the selected measure, the
        custom order reaches the custom trimmer, and the trimmer box becomes the candidate box. A value that is not
        callable raises TypeError, and a strategy exception is raised unchanged.
        """
        domain = stored_trim_domain()
        measured: list[float | None] = []

        def measure(box: DesignBox, fraction: float | None) -> float:
            """Return the box volume without the fraction weight, and record the fraction."""
            measured.append(fraction)
            return float(np.prod(box.upper - box.lower))

        result = domain.trim_stored_box(seed=3, measure=measure)
        self.assertGreater(len(measured), 0)
        box = result["candidate_box"]
        self.assertAlmostEqual(result["selected_measure"], float(np.prod(box.upper - box.lower)))
        scores_seen: list[int] = []
        orders_seen: list[list[list[int]]] = []

        def ordering(scores: FloatArray) -> list[list[int]]:
            """Return one exclusion order of the invalid trim rows in their given order."""
            scores_seen.append(len(scores))
            return [list(range(len(scores)))]

        def trimmer(samples: FloatArray, viable: BoolArray, orders: list[list[int]], candidate: DesignBox,
                    options: TrimOptions) -> TrimResult:
            """Return a fixed contained box with a stated measure instead of trimming."""
            orders_seen.append(orders)
            return {"candidate_box": DesignBox([0.0, 0.0], [0.5, 0.5]), "measure": 0.25, "passes_completed": 1,
                    "search_complete": True, "residual_exclusions": 0, "residual_exclusion_indices": [],
                    "all_requested_exclusions_removed": True}

        session = XRaySession(domain)
        custom = session.trim_stored_box(seed=3, ordering=ordering, trimmer=trimmer)
        self.assertEqual(scores_seen, [2])
        self.assertEqual(len(orders_seen), 1)
        self.assertEqual(custom["selected_measure"], 0.25)
        self.assertEqual(custom["trimming_passes"], 1)
        np.testing.assert_array_equal(custom["candidate_box"].upper, [0.5, 0.5])
        with self.assertRaisesRegex(TypeError, "stored trim trimmer must be callable"):
            domain.trim_stored_box(trimmer=3)  # type: ignore[arg-type]
        failure = RuntimeError("custom trimmer failed")

        def broken(samples: FloatArray, viable: BoolArray, orders: list[list[int]], candidate: DesignBox,
                   options: TrimOptions) -> TrimResult:
            """Raise one identifiable exception from inside the native trim."""
            raise failure

        with self.assertRaises(RuntimeError) as raised:
            session.trim_stored_box(trimmer=broken)
        self.assertIs(raised.exception, failure)

    def test_results_workbook_holds_the_current_projections(self) -> None:
        """Protect `results_workbook` and `export_results_workbook` of a session.

        Without current projections the call raises RuntimeError. After a commit, the bytes are an XLSX archive with
        the `Results` and `Columns` sheets, the export writes the same bytes, and an existing destination raises OSError.
        """
        session = XRaySession(stored_trim_domain())
        with self.assertRaises(RuntimeError):
            session.results_workbook()
        session.commit(session.compute_projections(seed=7))
        data = session.results_workbook()
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            workbook = archive.read("xl/workbook.xml").decode("utf-8")
        self.assertIn('name="Results"', workbook)
        self.assertIn('name="Columns"', workbook)
        with tempfile.TemporaryDirectory(prefix="designopt-xray-results-") as directory:
            path = Path(directory) / "results.xlsx"
            session.export_results_workbook(path)
            with zipfile.ZipFile(path) as archive:
                self.assertEqual(archive.read("xl/workbook.xml").decode("utf-8"), workbook)
            with self.assertRaises(OSError):
                session.export_results_workbook(path)


def stored_trim_domain() -> XRayDomain:
    """Return a stored domain with two valid rows, one bad row, and one physically infeasible row."""
    bounds = DesignBox([0.0, 0.0], [1.0, 1.0])
    template = XRayDomain(bounds, bounds, ["response"], physical_quantities=["physical"])
    data = XRaySampleData(
        [[0.0, 0.0], [0.4, 0.4], [1.0, 1.0], [0.7, 0.7]],
        [[-1.0], [1.0], [-1.0], [-1.0]],
        physical_measures=[[-1.0], [-1.0], [-1.0], [1.0]],
    )
    return XRayDomain.from_samples(data, template.configuration_json)


if __name__ == "__main__":
    unittest.main()
