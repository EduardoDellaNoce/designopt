"""Check workbook-configured car-crash projections, box optimization, and exports.

Verify evaluated crash measures and compare archived numeric evidence with the session
results.

unittest.TestCase groups tests with optional setUp preparation and tearDown cleanup
before and after each test.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from itertools import combinations

import numpy as np
import pytest

import examples.application_examples.xray_session as example


class XRaySessionExampleTests(unittest.TestCase):
    """Exercise the workbook parsing and evaluation without a display and its exports."""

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
        expected_pairs = set(combinations(range(len(result.domain.variables)), 2))
        self.assertEqual(
            {projection.dimensions for projection in result.session.projections}, expected_pairs
        )
        np.testing.assert_allclose(result.domain.get_design_parameters(), [15.4], atol=1e-12)
        # Kinetic energy minus absorbed work, maximum acceleration and force order.
        anchor = result.domain.effective_evaluator().evaluate(
            np.array(
                [
                    [350e3, 350e3, 2000, 0.3, 0.3],
                    [300e3, 400e3, 1500, 0.2, 0.4],
                ]
            )
        )
        np.testing.assert_allclose(
            anchor.performance_deficit,
            [
                [27160, -0.453125, 0],
                [-42130, -1 / 6, -100000],
            ],
            rtol=1e-12,
            atol=1e-8,
        )
        for projection, evaluation in zip(
            result.session.projections, result.session.evaluation_data, strict=True
        ):
            self.assertEqual(
                projection.samples.shape,
                (result.domain.number_samples_per_plot, len(result.domain.variables)),
            )
            self.assertGreater(len(projection.samples), 0)
            force_1, force_2, mass, stroke_1, stroke_2 = projection.samples[:3].T
            energy = 0.5 * mass * 15.4**2 - force_1 * stroke_1 - force_2 * stroke_2
            acceleration = force_2 / mass
            expected = np.column_stack(
                (
                    energy,
                    np.maximum(-acceleration, acceleration - 320) / 320,
                    force_1 - force_2,
                )
            )
            np.testing.assert_allclose(
                evaluation.performance_deficit[:3], expected, rtol=1e-12, atol=1e-8
            )

    @pytest.mark.slow
    def test_optimize_updates_the_retained_solution_box(self) -> None:
        """Requesting optimization retains a box Solution Space Optimization (SSO) trace on the
        session.
        """

        initial_domain, _ = example.parse_xray_workbook(example.WORKBOOK)
        initial_box = initial_domain.get_design_box()
        result = example.run(optimize=True, rng=np.random.default_rng(2))
        self.assertIsNotNone(result.session.optimization)
        assert result.session.optimization is not None
        self.assertGreater(len(result.session.optimization.iterations), 0)
        box = result.domain.solution_box
        self.assertFalse(np.allclose(box.as_array(), initial_box))
        self.assertTrue(np.all(box.lengths > 0))
        self.assertTrue(np.all(result.domain.design_space.classify(box.as_array())[0]))
        center = (box.lower + box.upper) / 2
        force_1, force_2, mass, stroke_1, stroke_2 = center
        # The returned nondegenerate region must contain a useful feasible design.
        self.assertLessEqual(0.5 * mass * 15.4**2 - force_1 * stroke_1 - force_2 * stroke_2, 0)
        self.assertLessEqual(force_2 / mass, 320)
        self.assertLessEqual(force_1 - force_2, 0)
        unit_samples = np.random.default_rng(19).uniform(size=(512, 5))

        def acceptable_fraction(bounds: np.ndarray) -> float:
            """Measure crash feasibility on the same independent validation designs."""
            samples = bounds[0] + unit_samples * (bounds[1] - bounds[0])
            force_1, force_2, mass, stroke_1, stroke_2 = samples.T
            accepted = (
                (0.5 * mass * 15.4**2 <= force_1 * stroke_1 + force_2 * stroke_2)
                & (force_2 <= 320 * mass)
                & (force_1 <= force_2)
            )
            return float(np.mean(accepted))

        self.assertGreater(acceptable_fraction(box.as_array()), acceptable_fraction(initial_box))
        self.assertIsNotNone(result.session.optimization.final_measure)
        np.testing.assert_allclose(
            result.session.optimization.final_measure, np.prod(box.lengths), rtol=1e-12
        )
        for projection in result.session.projections:
            np.testing.assert_allclose(
                projection.solution_box.lower, result.domain.solution_box.lower
            )
            np.testing.assert_allclose(
                projection.solution_box.upper, result.domain.solution_box.upper
            )

    @pytest.mark.slow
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
            self.assertEqual(
                len(axis_images),
                len({projection.dimensions for projection in result.session.projections}),
            )

            with np.load(folder / "data.npz") as archive:
                self.assertIn("projection_0_requirement_violated", archive.files)
                self.assertIn("projection_0_performance_deficit", archive.files)
                for index, (projection, evaluation) in enumerate(
                    zip(
                        result.session.projections,
                        result.session.evaluation_data,
                        strict=True,
                    )
                ):
                    np.testing.assert_allclose(
                        archive[f"projection_{index}_samples"], projection.samples, rtol=1e-12
                    )
                    np.testing.assert_allclose(
                        archive[f"projection_{index}_performance_deficit"],
                        evaluation.performance_deficit,
                        rtol=1e-12,
                    )
                    np.testing.assert_array_equal(
                        archive[f"projection_{index}_requirement_violated"],
                        projection.requirement_violated,
                    )
                    np.testing.assert_array_equal(
                        archive[f"projection_{index}_is_good"], projection.is_good
                    )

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
            expected_deficits = np.vstack(
                [item.performance_deficit for item in result.session.evaluation_data]
            )
            deficit_columns = [
                header.index(f"deficit_{name}")
                for name in result.domain.get_quantities_of_interest_names()
            ]
            exported_deficits = np.array(
                [[float(row[column]) for column in deficit_columns] for row in rows[1:]]
            )
            np.testing.assert_allclose(exported_deficits, expected_deficits, rtol=1e-12, atol=1e-12)
            expected_labels = [
                "Good" if good else "Bad"
                for projection in result.session.projections
                for good in projection.is_good
            ]
            self.assertEqual([row[classification] for row in rows[1:]], expected_labels)


if __name__ == "__main__":
    unittest.main()
