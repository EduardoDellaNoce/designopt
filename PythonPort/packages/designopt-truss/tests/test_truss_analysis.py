"""Test sparse direct-stiffness analysis and geometric strain and stress helpers.

These tests cover truss-analysis and deformed-response behavior. Python uses connectivity
starting at node index zero and (n_node, dimension) coordinate arrays. Boolean support arrays
fix True coordinates; numeric NaN values mark free coordinates. Compare responses with analytic
bar solutions and reject invalid geometry or materials.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import numpy as np

from designopt.truss.analysis import TrussModel, analyze_truss, truss_strain, truss_stress


class TrussAnalysisTests(unittest.TestCase):
    """Verify equilibrium responses across spatial dimension, scale, and bar connections."""

    def test_stable_one_dimensional_bar(self) -> None:
        """Verify one bar reproduces the analytic displacement, reaction, strain, and stress."""

        model = TrussModel(
            node_positions=np.array([[0.0], [1.0]]),
            connectivity=np.array([[0, 1]]),
            cross_section_areas=np.array(1.0),
            young_moduli=np.array(1.0),
            node_forces=np.array([[0.0], [1.0]]),
            prescribed_displacements=np.array([[True], [False]]),
        )

        result = analyze_truss(model)

        np.testing.assert_allclose(result.displacements, [[0.0], [1.0]], atol=1e-12)
        np.testing.assert_allclose(result.reactions, [[-1.0], [0.0]], atol=1e-12)
        np.testing.assert_allclose(result.axial_forces, [[-1.0, 1.0]], atol=1e-12)

    def test_large_chain_with_element_properties(self) -> None:
        """Verify a 500-node chain uses each element property in its sparse equilibrium response."""

        n_node = 500
        node_positions = np.arange(n_node, dtype=np.float64).reshape(-1, 1)
        connectivity = np.column_stack(
            (np.arange(n_node - 1), np.arange(1, n_node)),
        )
        prescribed = np.full((n_node, 1), np.nan)
        prescribed[0] = 0.0
        node_forces = np.zeros((n_node, 1))
        node_forces[-1] = 1.0
        cross_section_areas = np.linspace(1.0, 2.0, n_node - 1)
        young_moduli = np.full(n_node - 1, 2.0)

        model = TrussModel(
            node_positions=node_positions,
            connectivity=connectivity,
            cross_section_areas=cross_section_areas,
            young_moduli=young_moduli,
            node_forces=node_forces,
            prescribed_displacements=prescribed,
        )
        result = analyze_truss(model)

        expected_displacement = np.concatenate(
            ([0.0], np.cumsum(1.0 / (cross_section_areas * young_moduli))),
        ).reshape(-1, 1)
        np.testing.assert_allclose(result.displacements, expected_displacement, rtol=1e-10)
        self.assertAlmostEqual(float(result.reactions[0, 0]), -1.0, delta=1e-10)
        np.testing.assert_allclose(result.reactions[1:], np.zeros((n_node - 1, 1)), atol=1e-10)
        np.testing.assert_allclose(
            result.axial_forces,
            np.tile([-1.0, 1.0], (n_node - 1, 1)),
            atol=1e-10,
        )

    def test_inclined_two_dimensional_bar(self) -> None:
        """Verify two-dimensional displacement indexing matches the analytic inclined-bar solution.

        Each degree of freedom (DOF) corresponds to one nodal coordinate.
        """

        model = TrussModel(
            node_positions=np.array([[0.0, 0.0], [1.0, 1.0]]),
            connectivity=np.array([[0, 1]]),
            cross_section_areas=np.array(1.0),
            young_moduli=np.array(1.0),
            node_forces=np.array([[0.0, 0.0], [1.0, 0.0]]),
            prescribed_displacements=np.array([[True, True], [False, True]]),
        )

        result = analyze_truss(model)

        np.testing.assert_allclose(
            result.displacements, [[0.0, 0.0], [2 * np.sqrt(2), 0.0]], atol=1e-12
        )
        np.testing.assert_allclose(result.reactions, [[-1.0, -1.0], [0.0, 1.0]], atol=1e-12)
        np.testing.assert_allclose(result.axial_forces, [[-np.sqrt(2), np.sqrt(2)]], atol=1e-12)

    def test_reaction_includes_load_applied_to_fixed_degree(self) -> None:
        """Verify loads applied at fixed coordinates contribute to support reactions."""

        model = TrussModel(
            node_positions=np.array([[0.0], [1.0]]),
            connectivity=np.array([[0, 1]]),
            cross_section_areas=np.array(1.0),
            young_moduli=np.array(1.0),
            node_forces=np.array([[5.0], [1.0]]),
            prescribed_displacements=np.array([[True], [False]]),
        )

        result = analyze_truss(model)

        np.testing.assert_allclose(result.reactions, [[-6.0], [0.0]], atol=1e-12)

    def test_zero_length_element_is_rejected(self) -> None:
        """Verify coincident endpoints are rejected as a zero-length element."""

        model = TrussModel(
            node_positions=np.array([[0.0], [0.0]]),
            connectivity=np.array([[0, 1]]),
            cross_section_areas=np.array(1.0),
            young_moduli=np.array(1.0),
            node_forces=np.array([[0.0], [1.0]]),
            prescribed_displacements=np.array([[True], [False]]),
        )

        with self.assertRaisesRegex(ValueError, "length tolerance"):
            analyze_truss(model)

    def test_invalid_connectivity_is_rejected(self) -> None:
        """Verify out-of-range node indices are rejected before stiffness assembly."""

        with self.assertRaisesRegex(ValueError, "connectivity"):
            TrussModel(
                node_positions=np.array([[0.0], [1.0]]),
                connectivity=np.array([[0, 2]]),
                cross_section_areas=np.array(1.0),
                young_moduli=np.array(1.0),
                node_forces=np.array([[0.0], [1.0]]),
                prescribed_displacements=np.array([[True], [False]]),
            )

    def test_invalid_cross_section_area_is_rejected(self) -> None:
        """Verify nonpositive cross-section areas are rejected before stiffness assembly."""

        with self.assertRaisesRegex(ValueError, "cross_section_areas"):
            TrussModel(
                node_positions=np.array([[0.0], [1.0]]),
                connectivity=np.array([[0, 1]]),
                cross_section_areas=np.array(0.0),
                young_moduli=np.array(1.0),
                node_forces=np.array([[0.0], [1.0]]),
                prescribed_displacements=np.array([[True], [False]]),
            )

    def test_mechanism_is_rejected_as_singular(self) -> None:
        """Verify an unsupported displacement coordinate is rejected as a structural mechanism."""

        model = TrussModel(
            node_positions=np.array([[0.0, 0.0], [1.0, 0.0]]),
            connectivity=np.array([[0, 1]]),
            cross_section_areas=np.array(1.0),
            young_moduli=np.array(1.0),
            node_forces=np.array([[0.0, 0.0], [0.0, 0.0]]),
            prescribed_displacements=np.array([[True, True], [False, False]]),
        )

        with self.assertRaisesRegex(ValueError, "singular"):
            analyze_truss(model)

    def test_short_element_at_large_coordinate_offset_is_resolvable(self) -> None:
        """Verify a resolvable short element far from the origin returns finite responses."""

        model = TrussModel(
            node_positions=np.array([[1e9], [1e9 + 1e-3]]),
            connectivity=np.array([[0, 1]]),
            cross_section_areas=np.array(1.0),
            young_moduli=np.array(1.0),
            node_forces=np.array([[0.0], [1.0]]),
            prescribed_displacements=np.array([[True], [False]]),
        )

        result = analyze_truss(model)

        np.testing.assert_allclose(
            result.displacements,
            [[0.0], [0.001000046730041504]],
            rtol=1e-12,
            atol=1e-15,
        )
        np.testing.assert_allclose(result.reactions, [[-1.0], [0.0]], atol=1e-12)
        np.testing.assert_allclose(result.axial_forces, [[-1.0, 1.0]], atol=1e-12)
        self.assertTrue(np.isfinite(result.displacements).all())


class TrussDeformedResponseTests(unittest.TestCase):
    """Verify the standalone strain and stress helper functions."""

    def test_stress_uses_first_local_force_and_element_area(self) -> None:
        """Verify stress uses the negative first local endpoint force divided by element area."""

        element_axial_force = [[-20.0, 20.0], [15.0, -15.0]]
        cross_section_areas = [4.0, 3.0]

        stress = truss_stress(element_axial_force, cross_section_areas)

        np.testing.assert_allclose(stress, [5.0, -5.0])

    def test_strain_matches_deformed_length_change(self) -> None:
        """Verify geometric strain equals relative deformed-length change."""

        node_positions = [[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]]
        node_displacements = [[0.0, 0.0], [0.0, 1.0], [3.0, 0.0]]
        connectivity = [[0, 1], [1, 2]]

        strain = truss_strain(node_positions, node_displacements, connectivity)

        np.testing.assert_allclose(
            strain,
            [np.sqrt(10) / 3 - 1, np.sqrt(18) / 4 - 1],
            atol=1e-12,
        )

    def test_zero_displacement_has_zero_strain(self) -> None:
        """Verify zero displacement gives zero geometric strain in each element."""

        node_positions = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]
        connectivity = [[0, 1], [1, 2]]

        strain = truss_strain(node_positions, np.zeros((3, 2)), connectivity)

        np.testing.assert_allclose(strain, [0.0, 0.0], atol=1e-12)

    def test_strain_rejects_dimension_and_connectivity_errors(self) -> None:
        """Verify strain calculation rejects invalid dimensions, connectivity, and zero lengths."""

        node_positions = [[0.0, 0.0], [1.0, 0.0]]

        with self.assertRaisesRegex(ValueError, "node_displacements"):
            truss_strain(node_positions, np.zeros((2, 1)), [[0, 1]])
        with self.assertRaisesRegex(ValueError, "connectivity"):
            truss_strain(node_positions, np.zeros((2, 2)), [[0, 2]])
        with self.assertRaisesRegex(ValueError, "length"):
            truss_strain(node_positions, np.zeros((2, 2)), [[0, 0]])

    def test_stress_rejects_dimension_and_area_errors(self) -> None:
        """Verify stress calculation rejects incorrect force width and invalid element areas."""

        element_axial_force = [[-20.0, 20.0], [15.0, -15.0]]

        with self.assertRaisesRegex(ValueError, "cross_section_areas"):
            truss_stress(element_axial_force, [2.0, 3.0, 4.0])
        with self.assertRaisesRegex(ValueError, "cross_section_areas"):
            truss_stress(element_axial_force, [2.0, 0.0])
        with self.assertRaisesRegex(ValueError, "element_axial_force"):
            truss_stress([[-20.0], [15.0]], [2.0, 3.0])


if __name__ == "__main__":
    unittest.main()
