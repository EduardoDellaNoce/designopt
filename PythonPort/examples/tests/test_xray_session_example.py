"""End-to-end test for the Box X-Ray car-crash example.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import csv
import tempfile
import unittest

import numpy as np

import examples.application_examples.xray_session as example


class XRaySessionExampleTests(unittest.TestCase):
    """Exercise the headless workbook parse/evaluate path and its exports."""

    def test_headless_run_parses_workbook_and_evaluates_all_projections(self) -> None:
        """The default call needs no display and evaluates every desired pair."""

        result = example.run(rng=np.random.default_rng(1))
        self.assertIsNone(result.saved_directory)
        self.assertEqual(
            result.domain.get_design_variable_names(),
            ("F_1", "F_2", "m", "d1c", "d2c"),
        )
        self.assertEqual(
            result.domain.get_quantities_of_interest_names(),
            ("E_rem", "a_max", "order"),
        )
        self.assertEqual(len(result.session.projections), 10)
        for projection in result.session.projections:
            self.assertEqual(projection.samples.shape[1], 5)

    def test_optimize_updates_the_retained_solution_box(self) -> None:
        """Requesting optimization retains a box-SSO trace on the session."""

        result = example.run(optimize=True, rng=np.random.default_rng(2))
        self.assertIsNotNone(result.session.optimization)
        assert result.session.optimization is not None
        self.assertGreater(len(result.session.optimization.iterations), 0)
        for projection in result.session.projections:
            np.testing.assert_allclose(
                projection.solution_box.lower, result.domain.solution_box.lower
            )
            np.testing.assert_allclose(
                projection.solution_box.upper, result.domain.solution_box.upper
            )

    def test_save_directory_writes_the_full_restored_export_bundle(self) -> None:
        """save_directory produces per-axis images, a results table, and an archive."""

        with tempfile.TemporaryDirectory() as directory:
            result = example.run(save_directory=directory, rng=np.random.default_rng(3))
            assert result.saved_directory is not None
            folder = result.saved_directory
            self.assertTrue((folder / "projections.png").is_file())
            self.assertTrue((folder / "data.npz").is_file())
            self.assertTrue((folder / "results.csv").is_file())
            axis_images = list(folder.glob("plot_axis_x-*_y-*.png"))
            self.assertEqual(len(axis_images), 10)

            with np.load(folder / "data.npz") as archive:
                self.assertIn("projection_0_requirement_violated", archive.files)
                self.assertIn("projection_0_performance_deficit", archive.files)

            with (folder / "results.csv").open(encoding="utf-8") as stream:
                rows = list(csv.reader(stream))
            header = rows[0]
            expected_samples = np.vstack(
                [projection.samples for projection in result.session.projections]
            )
            self.assertGreater(expected_samples.shape[0], 0)
            self.assertEqual(len(rows) - 1, expected_samples.shape[0])
            self.assertTrue(
                {
                    "F_1",
                    "F_2",
                    "m",
                    "d1c",
                    "d2c",
                    "deficit_E_rem",
                    "deficit_a_max",
                    "deficit_order",
                    "classification",
                }
                <= set(header)
            )
            classification = header.index("classification")
            design_columns = [
                header.index(name) for name in result.domain.get_design_variable_names()
            ]
            exported_samples = np.array(
                [[float(row[column]) for column in design_columns] for row in rows[1:]]
            )
            np.testing.assert_allclose(exported_samples, expected_samples, rtol=1e-12, atol=1e-12)
            self.assertTrue(all(row[classification] in {"Good", "Bad"} for row in rows[1:]))


if __name__ == "__main__":
    unittest.main()
