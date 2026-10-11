"""Test truss responses against analytic direct-stiffness solutions.

Known bar extensions and prescribed displacements check signs and equilibrium. Unsupported
motion checks whether the solver rejects a mechanism.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import numpy as np
from numpy.testing import assert_allclose

from designopt.truss import TrussModel, analyze_truss, truss_strain, truss_stress


class TrussTests(unittest.TestCase):
    """Exercise direct stiffness, prescribed degrees of freedom (DOFs), meaning fixed nodal
    displacement coordinates, signs, and mechanisms.
    """

    def test_one_dimensional_bar(self) -> None:
        """Verify tensile displacement, force signs, strain, and stress for one supported bar.

        Axial stiffness E*A/L is 100, so force ten gives extension 0.1.
        Equal-and-opposite end forces give tensile stress five and strain 0.05.
        """
        model = TrussModel(
            node_positions=np.array([[0.0], [2.0]]),
            connectivity=np.array([[0, 1]]),
            cross_section_areas=np.array([2.0]),
            young_moduli=np.array([100.0]),
            node_forces=np.array([[0.0], [10.0]]),
            prescribed_displacements=np.array([[0.0], [np.nan]]),
        )
        result = analyze_truss(model)
        assert_allclose(result.displacements, [[0.0], [0.1]])
        assert_allclose(result.reactions, [[-10.0], [0.0]])
        assert_allclose(result.axial_forces, [[-10.0, 10.0]])
        assert_allclose(result.strain, [0.05])
        assert_allclose(result.stress, [5.0])

    def test_prescribed_displacement_and_helpers(self) -> None:
        """Verify support forces and geometric strain for prescribed bar extension.

        Unit length and extension 0.1 give strain 0.1. Modulus ten gives stress one.
        Area two gives equal-and-opposite reaction forces of magnitude two.
        """
        model = TrussModel(
            node_positions=np.array([[0.0], [1.0]]),
            connectivity=np.array([[0, 1]]),
            cross_section_areas=2.0,
            young_moduli=10.0,
            node_forces=np.zeros((2, 1)),
            prescribed_displacements=np.array([[0.0], [0.1]]),
        )
        result = analyze_truss(model)
        assert_allclose(result.reactions, [[-2.0], [2.0]])
        assert_allclose(
            truss_strain(model.node_positions, result.displacements, model.connectivity), [0.1]
        )
        assert_allclose(truss_stress(result.axial_forces, 2.0), [1.0])

    def test_mechanism_is_rejected(self) -> None:
        """Verify unsupported transverse motion rejects an unloaded horizontal bar.

        Transverse displacement causes no first-order axial extension, so equilibrium is not unique.
        This structural mechanism exists even when every applied force is zero.
        """
        model = TrussModel(
            node_positions=np.array([[0.0, 0.0], [1.0, 0.0]]),
            connectivity=np.array([[0, 1]]),
            cross_section_areas=1.0,
            young_moduli=1.0,
            node_forces=np.zeros((2, 2)),
            prescribed_displacements=np.array([[0.0, 0.0], [np.nan, np.nan]]),
        )
        with self.assertRaisesRegex(ValueError, "singular"):
            analyze_truss(model)

    def test_fractional_and_nonfinite_connectivity_are_rejected(self) -> None:
        """Verify mechanics functions reject fractional, NaN, or infinite indices before integer
        conversion.
        """

        positions = np.array([[0.0], [1.0]])
        displacements = np.array([[0.0], [0.1]])
        for connectivity in (
            np.array([[0.0, 1.9]]),
            np.array([[0.0, np.nan]]),
            np.array([[0.0, np.inf]]),
        ):
            with (
                self.subTest(connectivity=connectivity),
                self.assertRaisesRegex(ValueError, "connectivity"),
            ):
                truss_strain(positions, displacements, connectivity)

        with self.assertRaisesRegex(ValueError, "connectivity"):
            TrussModel(
                node_positions=positions,
                connectivity=np.array([[0.0, 1.9]]),
                cross_section_areas=1.0,
                young_moduli=1.0,
                node_forces=np.zeros((2, 1)),
                prescribed_displacements=np.array([[0.0], [np.nan]]),
            )


if __name__ == "__main__":
    unittest.main()
