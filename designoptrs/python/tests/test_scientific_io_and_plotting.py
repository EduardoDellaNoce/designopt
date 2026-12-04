"""Check native file-value semantics, grouped output rollback, and numerical SVG evidence."""

import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from designoptrs import (
    PreparedDistanceMetric, RunArchive, Scene3d, Workbook, WorkbookCell,
    contours_2d, diagnostic_svg, ellipsoid_scene, format_spreadsheet_value,
    heatmap_svg, isosurface_scene, isosurfaces_3d, parse_spreadsheet_value,
    read_csv, read_numeric_csv, staged_output_files, svg_grid, truss_diagnostic_svg,
    write_csv, write_numeric_csv,
)


class ScientificIoAndPlottingBehavior(unittest.TestCase):
    """Keep unavailable values and native numerical evidence explicit across useful workflows."""

    def test_stored_archive_compression_keeps_array_bits_in_a_larger_file(self) -> None:
        """The "stored" archive compression keeps the array bits and skips compression, so the file is larger."""
        labels = np.zeros(4096)
        archive = RunArchive({"labels": labels})
        deflated = archive.encode()
        stored = archive.encode(compression="stored")
        self.assertGreater(len(stored), len(deflated))
        np.testing.assert_array_equal(RunArchive.decode(stored).arrays["labels"].view(np.uint64),
            labels.view(np.uint64))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "stored.zip"
            archive.write(path, compression="stored")
            self.assertGreater(path.stat().st_size, len(deflated))
            np.testing.assert_array_equal(RunArchive.read(path).arrays["labels"], labels)
        with self.assertRaises(ValueError):
            archive.encode(compression="zstd")

    def test_archive_preserves_array_bits_and_workbook_cells_keep_their_types(self) -> None:
        """Native archives preserve NaN payloads; workbooks preserve literal typed values."""
        bits = np.array([0x8000000000000000, 0x7FF8000000000042, 0x7FF0000000000000], dtype=np.uint64)
        values = bits.view(np.float64).copy()
        archive = RunArchive({"evidence": values, "empty": np.empty((0, 3))},
            metadata={"unavailable": None, "flag": True, "iterations": 0, "scale": float("inf")})
        values[:] = 0.0
        decoded = RunArchive.decode(archive.encode())
        np.testing.assert_array_equal(decoded.arrays["evidence"].view(np.uint64), bits)
        self.assertEqual(decoded.arrays["empty"].shape, (0, 3))
        self.assertIsNone(decoded.metadata["unavailable"])
        self.assertIs(decoded.metadata["flag"], True)
        scale = decoded.metadata["scale"]
        assert isinstance(scale, float)
        self.assertTrue(np.isposinf(scale))
        with self.assertRaises(TypeError):
            archive.encode(limits={"max_arrays": True})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "training.xlsx"
            book = Workbook({"data": [
                [WorkbookCell("text", "x"), WorkbookCell("text", "response")],
                [WorkbookCell("number", 2.0), WorkbookCell("number", float("inf"))],
                [WorkbookCell("bool", True), WorkbookCell("empty")],
                [WorkbookCell("text", "=1+2"), WorkbookCell("error", "#DIV/0!")],
            ]})
            book.write(path)
            read = Workbook.read(path)
            self.assertEqual(read.sheets["data"][3][0].value, "=1+2")
            self.assertEqual(read.sheets["data"][3][1].kind, "error")
            data = read.model_data([1])
            np.testing.assert_allclose(data["design_samples"][:2], [[2.0], [1.0]])
            self.assertTrue(np.isposinf(data["measure_samples"][0, 0]))
            self.assertTrue(np.isnan(data["measure_samples"][1, 0]))

    def test_text_tables_take_the_width_rule_and_numeric_tables_reject_it(self) -> None:
        """Only the text CSV functions accept the rectangular switch; numeric tables are always rectangular."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ragged.csv"
            write_csv(path, [["a", "b"], ["c"]], rectangular=False)
            self.assertEqual(read_csv(path, rectangular=False), [["a", "b"], ["c"]])
            with self.assertRaises(ValueError):
                read_csv(path)
            with self.assertRaisesRegex(ValueError, "unknown CSV option: rectangular"):
                read_numeric_csv(path, options={"rectangular": False})  # type: ignore[typeddict-unknown-key]

    def test_native_numeric_tables_literals_and_staged_outputs_preserve_missing_evidence(self) -> None:
        """Absent cells differ from NaN and a failed output group restores prior files."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "values.csv"
            write_numeric_csv(path, [[None, float("nan"), float("inf"), -0.0]])
            row = read_numeric_csv(path)[0]
            self.assertIsNone(row[0])
            missing_number, positive_infinity, negative_zero = row[1:]
            assert missing_number is not None
            assert positive_infinity is not None
            assert negative_zero is not None
            self.assertTrue(np.isnan(missing_number))
            self.assertTrue(np.isposinf(positive_infinity))
            self.assertTrue(np.signbit(negative_zero))
            destination = Path(folder) / "evidence.txt"
            destination.write_text("prior", encoding="utf-8")
            error = LookupError("output callback")

            def failed(paths: list[str]) -> None:
                """Write only to the native stage, then raise the original callback error."""
                Path(paths[0]).write_text("partial", encoding="utf-8")
                raise error

            with self.assertRaises(LookupError) as caught:
                staged_output_files([destination], failed)
            self.assertIs(caught.exception, error)
            self.assertEqual(destination.read_text(encoding="utf-8"), "prior")
            marker: list[str] = ["opaque callback result"]

            def completed(paths: list[str]) -> list[str]:
                """Write the staged output and retain an opaque callback return by identity."""
                Path(paths[0]).write_text("complete", encoding="utf-8")
                return marker

            self.assertIs(staged_output_files([destination], completed), marker)
            self.assertEqual(destination.read_text(encoding="utf-8"), "complete")
        literal = parse_spreadsheet_value("{[1,2;3,4],true;'plain',Inf}")
        self.assertEqual(literal.kind, "cells")
        reparsed = parse_spreadsheet_value(format_spreadsheet_value(literal))
        cells = reparsed.value
        assert isinstance(cells, list)
        self.assertEqual(cells[0][0].kind, "matrix")
        np.testing.assert_array_equal(cells[0][0].value, [[1.0, 2.0], [3.0, 4.0]])

    def test_native_rendering_counts_missing_records_and_retains_sampled_geometry(self) -> None:
        """Native SVG remains XML and sampled boundaries retain their mathematical axes."""
        plot = diagnostic_svg([{"points": [[0.0, 1.0], [1.0, float("nan")], [2.0, 3.0]],
            "label": "model < measured", "style": "line-and-markers", "order": "strictly-increasing"}])
        self.assertEqual((plot.plotted, plot.skipped), (2, 1))
        contour = contours_2d([0.0, 1.0], [0.0, 1.0], [[0.0, 1.0], [0.0, 1.0]], [0.5])
        self.assertGreater(len(contour.segments), 0)
        for segment in contour.segments:
            np.testing.assert_allclose(np.asarray(segment["points"])[:, 0], 0.5)
        surface = isosurfaces_3d([0.0, 1.0], [0.0, 1.0], [0.0, 1.0],
            np.array([[[0.0, 1.0], [0.0, 1.0]], [[0.0, 1.0], [0.0, 1.0]]]), [0.5])
        self.assertGreater(len(surface.triangles), 0)
        for triangle in surface.triangles:
            np.testing.assert_allclose(np.asarray(triangle["points"])[:, 0], 0.5)
        plots = [plot, contour.svg(), isosurface_scene(surface).svg(),
            heatmap_svg([0.0, 1.0], [0.0, 1.0], [[float("nan")]], options={"color_label": "stress [Pa]"}),
            ellipsoid_scene([0.0, 0.0, 0.0], np.eye(3), latitude=3, longitude=4).svg(),
            truss_diagnostic_svg([[0.0, 0.0], [1.0, 0.0]], [[0, 1]], cross_section_areas=[1.0], element_response=[2.0])]
        for rendered in plots + [svg_grid(plots, 2)]:
            self.assertEqual(ElementTree.fromstring(rendered.svg).tag, "{http://www.w3.org/2000/svg}svg")
        with self.assertRaises(TypeError):
            Scene3d(points=[{"position": [0.0, 0.0, 0.0], "radius": True}])

    def test_statistical_metrics_reject_unresolved_geometry_and_keep_owned_parameters(self) -> None:
        """Singular or ill-conditioned metrics fail; accepted pooled parameters stay owned."""
        for smallest in [0.0, np.finfo(np.float64).eps]:
            with self.assertRaises(ValueError):
                PreparedDistanceMetric(2, options={"metric": "mahalanobis", "inverse_covariance": [[1.0, 0.0], [0.0, smallest]]})
        pooled = PreparedDistanceMetric.from_population([[0.0, 0.0], [1.0, 2.0], [2.0, 1.0], [3.0, 3.0]])
        parameters = pooled.metric
        assert parameters["metric"] == "mahalanobis"
        saved = parameters["inverse_covariance"]
        saved[:] = 0.0
        self.assertGreater(pooled.distance([0.0, 0.0], [1.0, 0.0]), 0.0)


if __name__ == "__main__":
    unittest.main()
