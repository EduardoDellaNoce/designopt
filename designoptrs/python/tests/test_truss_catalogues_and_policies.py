"""Protect the truss catalogues, tube sections, nonfinite material policy, and movable-node bar properties."""

from __future__ import annotations

import unittest

import numpy as np
from numpy.typing import NDArray

from designoptrs import (
    BAR_PROPERTY_TRUSS_STUDY_NAMES, MOVABLE_NODE_TRUSS_STUDY_NAMES, TRUSS_TOPOLOGY_NAMES,
    bar_property_truss_study, evaluate_truss_bar_properties, evaluate_truss_bar_properties_movable_nodes,
    movable_node_truss_study, truss_performance_names, truss_topology, tube_section_properties, two_bar_definition,
)

FloatArray = NDArray[np.float64]


class TrussCataloguesAndPolicies(unittest.TestCase):
    """Check the new native truss functions through small fixed inputs."""

    def test_catalogues_and_sections_reach_python(self) -> None:
        """The three catalogues return their records, and tube sections follow the closed-form formulas.

        Regression: a catalogue or its name tuple is missing, or the section formulas or the invalid-section
        markers (NaN area, positive-infinity deficit) differ from the native rule.
        """
        self.assertEqual(len(TRUSS_TOPOLOGY_NAMES), 10)
        self.assertEqual(len(BAR_PROPERTY_TRUSS_STUDY_NAMES), 8)
        self.assertEqual(len(MOVABLE_NODE_TRUSS_STUDY_NAMES), 7)
        topology = truss_topology("4-bar-planar")
        self.assertEqual(topology["initial_design"].tolist(), [1.0, 0.5])
        self.assertIsNotNone(topology["design_space"])
        self.assertEqual(bar_property_truss_study("38-bar-planar")["trimming_passes"], "reduced")
        study = movable_node_truss_study("4-coordinate-planar")
        self.assertEqual(study["units"]["length"], "mm")
        with self.assertRaises(ValueError):
            truss_topology("5-bar-planar")
        section = tube_section_properties([2.0, 1.0], [1.0, 2.0])
        np.testing.assert_allclose(section["area"][0], np.pi * 1.0 * 3.0)
        np.testing.assert_allclose(section["moment_of_inertia"][0], np.pi * 3.0 * (4.0 + 1.0) / 4.0)
        self.assertTrue(np.isnan(section["area"][1]))
        self.assertEqual(section["geometry_deficit"].tolist(), [-1.0, 1.0])

    def test_material_policy_and_movable_node_bar_properties(self) -> None:
        """The reject policy turns a NaN material score into an infeasible design, and material relations run.

        Regression: `nonfinite_material_policy` is rejected or ignored, the movable-node bar evaluator is
        missing, or a Poisson ratio does not add the local buckling columns of `truss_performance_names`.
        """
        definition = two_bar_definition(-1000.0)
        design = np.array([[0.02, 0.002, 2.1e11, 7850.0, 2.5e8] * 2])

        def nan_score(modulus: FloatArray, density: FloatArray) -> FloatArray:
            """Return a NaN material deficit for every element."""
            del density
            return np.full_like(modulus, np.nan)

        with self.assertRaises(ValueError):
            evaluate_truss_bar_properties(design, definition, material_feasibility_estimator=nan_score)
        rejected = evaluate_truss_bar_properties(design, definition, material_feasibility_estimator=nan_score,
                                                 nonfinite_material_policy="reject")
        self.assertTrue(np.all(np.isposinf(rejected["physical_feasibility"][0, 2:4])))
        calls: list[int] = []

        def density_of(modulus: FloatArray) -> FloatArray:
            """Return a density that grows with the modulus and record the call."""
            calls.append(modulus.shape[0])
            return modulus / 2.1e11 * 7850.0

        movable = evaluate_truss_bar_properties_movable_nodes(
            np.array([[0.02, 0.002, 2.1e11] * 2]), definition, density=density_of, yield_strength=2.5e8,
            poisson_ratio=0.3,
        )
        self.assertEqual(calls, [1])
        self.assertEqual(movable["performance_names"],
                         truss_performance_names(definition, local_buckling=True))
        self.assertEqual(movable["performance"].shape, (1, 2 + 3 * 2))


if __name__ == "__main__":
    unittest.main()
