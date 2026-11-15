"""Protect native truss batch broadcasting, row rejection, optional measures, and callback ownership."""

from __future__ import annotations

import math
import unittest
from typing import cast

import numpy as np
from numpy.typing import NDArray

from designoptrs import (
    TrussApplicationDefinition, evaluate_movable_node_truss,
    evaluate_truss_bar_properties, evaluate_truss_bar_properties_fixed_material,
    two_bar_definition,
)

FloatArray = NDArray[np.float64]


class TrussBatchBehavior(unittest.TestCase):
    """Check parametric native engineering behavior without reproducing the structural solver."""

    def test_tube_batches_keep_native_column_order_mass_and_rejected_rows(self) -> None:
        """Positive tube properties produce the analytic mass; a thick wall rejects only its own design row."""
        definition = two_bar_definition(-1.0)
        block = [0.1, 0.01, 100.0, 2.0, 10.0]
        designs = np.array([block + block, [0.1, 0.2, 100.0, 2.0, 10.0] + block])
        result = evaluate_truss_bar_properties(designs, definition, keep_diagnostics=True)
        self.assertEqual(result["performance"].shape, (2, 6))
        self.assertEqual(result["physical_feasibility"].shape, (2, 3))
        self.assertEqual(len(result["performance_names"]), 6)
        expected_mass = 2.0 * 2.0 * math.pi * 0.01 * (0.2 - 0.01) * math.sqrt(1.25)
        self.assertAlmostEqual(result["performance"][0, 1], expected_mass)
        self.assertTrue(np.isneginf(result["physical_feasibility"][0, -1]))
        self.assertTrue(np.all(np.isposinf(result["performance"][1])))
        self.assertTrue(np.isposinf(result["physical_feasibility"][1, -1]))
        diagnostics = result["diagnostics"]
        assert diagnostics is not None
        self.assertIsNotNone(diagnostics["responses"][0])
        self.assertIsNone(diagnostics["rejection_reasons"][0])
        self.assertIsNone(diagnostics["responses"][1])
        self.assertIsNotNone(diagnostics["rejection_reasons"][1])

    def test_fixed_material_broadcasts_and_validates_properties_for_empty_batches(self) -> None:
        """Scalar and sample-element fixed properties agree; an empty batch still validates fixed material shape."""
        definition = two_bar_definition(-1.0)
        designs = np.array([[0.1, 0.01, 100.0] * 2, [0.2, 0.02, 200.0] * 2])
        scalar = evaluate_truss_bar_properties_fixed_material(designs, definition, 2.0, 10.0)
        matrix = evaluate_truss_bar_properties_fixed_material(designs, definition,
            np.full((2, 2), 2.0), np.full((2, 2), 10.0))
        np.testing.assert_array_equal(scalar["performance"], matrix["performance"])
        np.testing.assert_array_equal(scalar["physical_feasibility"], matrix["physical_feasibility"])
        self.assertIsNone(scalar["diagnostics"])
        empty = evaluate_truss_bar_properties_fixed_material(np.empty((0, 6)), definition, 2.0, [10.0, 10.0])
        self.assertEqual(empty["performance"].shape, (0, 6))
        self.assertEqual(empty["physical_feasibility"].shape, (0, 3))
        with self.assertRaises(ValueError):
            evaluate_truss_bar_properties_fixed_material(np.empty((0, 6)), definition, [2.0], 10.0)
        with self.assertRaises(TypeError):
            evaluate_truss_bar_properties_fixed_material(designs, definition, True, 10.0)
        with self.assertRaises(TypeError):
            evaluate_truss_bar_properties_fixed_material(designs, definition, 2.0, 10.0,
                keep_diagnostics=cast(bool, 1))

    def test_material_callback_arrays_are_owned_and_original_errors_survive(self) -> None:
        """Callback edits cannot alter native material properties, and callback failure preserves its Python identity."""
        definition = two_bar_definition(-1.0)
        designs = np.array([[0.1, 0.01, 100.0, 2.0, 10.0] * 2])
        before = designs.copy()

        def material(moduli: FloatArray, density: FloatArray) -> FloatArray:
            """Edit callback copies and return one satisfied physical deficit per element."""
            moduli[:] = 999.0
            density[:] = 999.0
            return -np.ones(2)

        baseline = evaluate_truss_bar_properties(designs, definition)
        result = evaluate_truss_bar_properties(designs, definition, material_feasibility_estimator=material)
        np.testing.assert_array_equal(result["performance"], baseline["performance"])
        np.testing.assert_array_equal(designs, before)
        self.assertEqual(result["physical_feasibility"].shape, (1, 5))
        self.assertTrue(np.all(result["physical_feasibility"][0, 2:4] == -1.0))
        failure = RuntimeError("material callback marker")

        def broken(moduli: FloatArray, density: FloatArray) -> FloatArray:
            """Raise the known exception from a material callback frame."""
            del moduli, density
            raise failure

        try:
            evaluate_truss_bar_properties(designs, definition, material_feasibility_estimator=broken)
        except RuntimeError as caught:
            self.assertIs(caught, failure)
            names: list[str] = []
            trace = caught.__traceback__
            while trace is not None:
                names.append(trace.tb_frame.f_code.co_name)
                trace = trace.tb_next
            self.assertIn("broken", names)
        else:
            self.fail("the original material callback exception was not raised")

    def test_batch_material_callback_gives_per_row_deficits_in_one_call(self) -> None:
        """Protect the batch material contract: one call per batch and the deficits of the per-row form."""
        definition = two_bar_definition(-1.0)
        designs = np.array([[0.1, 0.01, 100.0, 2.0, 10.0] * 2, [0.1, 0.01, 50.0, 3.0, 10.0] * 2,
            [0.1, 0.2, 80.0, 1.0, 10.0] * 2])
        shapes: list[tuple[int, ...]] = []

        def per_row(moduli: FloatArray, density: FloatArray) -> FloatArray:
            """Return one row-independent deficit per element."""
            return density - moduli / 25.0

        def batch(moduli: FloatArray, density: FloatArray) -> FloatArray:
            """Record the request shape and return the per-row deficits of every row at once."""
            shapes.append(moduli.shape)
            return density - moduli / 25.0

        rows = evaluate_truss_bar_properties(designs, definition, material_feasibility_estimator=per_row)
        batched = evaluate_truss_bar_properties(designs, definition,
            material_feasibility_estimator_batch=batch)
        self.assertEqual(shapes, [(3, 2)])
        np.testing.assert_array_equal(batched["physical_feasibility"], rows["physical_feasibility"])
        np.testing.assert_array_equal(batched["performance"], rows["performance"])
        with self.assertRaises(ValueError):
            evaluate_truss_bar_properties(designs, definition, material_feasibility_estimator=per_row,
                material_feasibility_estimator_batch=batch)

    def test_movable_geometry_rejection_and_optional_columns_stay_row_aligned(self) -> None:
        """A collapsed movable design rejects independently; optional density and inertia add their native columns."""
        fixed = two_bar_definition(-1.0)
        positions = fixed.node_positions
        positions[2, :] = np.nan
        definition = TrussApplicationDefinition(positions, fixed.prescribed_displacements,
            fixed.node_forces, fixed.connectivity)
        positions[:] = 99.0
        result = evaluate_movable_node_truss([[1.0, 0.5], [0.0, 0.0]], definition, 0.01, 100.0,
            keep_diagnostics=True)
        self.assertEqual(result["performance"].shape, (2, 3))
        self.assertEqual(result["physical_feasibility"].shape, (2, 1))
        self.assertTrue(np.isneginf(result["physical_feasibility"][0, 0]))
        self.assertTrue(np.isposinf(result["physical_feasibility"][1, 0]))
        diagnostics = result["diagnostics"]
        assert diagnostics is not None
        self.assertIsNone(diagnostics["responses"][1])
        extended = evaluate_movable_node_truss([[1.0, 0.5]], definition, 0.01, 100.0,
            density=2.0, moments_of_inertia=0.0001)
        self.assertEqual(extended["performance"].shape, (1, 6))
        self.assertIsNone(extended["diagnostics"])

    def test_row_threads_return_the_serial_batch_and_reject_zero_workers(self) -> None:
        """Three native row threads give the serial measures, deficits, and rejections; zero workers raise.

        Regression: a dropped workers keyword, or a threaded batch that differs from the serial batch.
        """
        definition = two_bar_definition(-1.0)
        rows = 600
        block = np.column_stack([0.05 + 0.0001 * np.arange(rows), np.full(rows, 0.01), np.full(rows, 100.0)])
        designs = np.hstack([block, block])
        designs[::7, 1] = 0.2
        serial = evaluate_truss_bar_properties_fixed_material(designs, definition, 2.0, 10.0,
            keep_diagnostics=True)
        threaded = evaluate_truss_bar_properties_fixed_material(designs, definition, 2.0, 10.0,
            keep_diagnostics=True, workers=3)
        np.testing.assert_array_equal(serial["performance"], threaded["performance"])
        np.testing.assert_array_equal(serial["physical_feasibility"], threaded["physical_feasibility"])
        serial_diagnostics = serial["diagnostics"]
        threaded_diagnostics = threaded["diagnostics"]
        assert serial_diagnostics is not None and threaded_diagnostics is not None
        self.assertEqual(serial_diagnostics["rejection_reasons"], threaded_diagnostics["rejection_reasons"])
        with self.assertRaises(ValueError):
            evaluate_movable_node_truss(np.empty((0, 0)), definition, 1.0, 1.0, workers=0)
