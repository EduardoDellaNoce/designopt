"""Check linear truss strain, stress under stiffness changes, and result array ownership.

Linear constitutive strain equals stress divided by Young modulus. A statically determinate
truss carries its loads by equilibrium alone, so a stiffer material changes displacements but
not stresses. A result stores read-only copies of caller arrays.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose

from designopt.truss import TrussModel, TrussResult, analyze_truss, prepare_truss_geometry


def _inclined_bar() -> TrussModel:
    """Return a unit-modulus, unit-area bar from (0, 0) to (1, 1) with only x free at its end.

    A unit x load on the free coordinate gives axial force sqrt(2) along the bar.
    """
    return TrussModel(
        [[0.0, 0.0], [1.0, 1.0]],
        [[0, 1]],
        [1.0],
        [1.0],
        [[0.0, 0.0], [1.0, 0.0]],
        [[True, True], [False, True]],
    )


def test_inclined_bar_linear_strain_equals_stress_over_unit_modulus() -> None:
    """Projecting axial stiffness onto the free x coordinate halves it, so x moves 2*sqrt(2)."""
    result = analyze_truss(_inclined_bar())
    assert_allclose(result.displacements, [[0, 0], [2 * np.sqrt(2), 0]], atol=1e-12)
    assert_allclose(result.stress, [np.sqrt(2)], atol=1e-12)
    assert_allclose(result.strain, result.stress, atol=1e-12)


def test_stiffer_material_on_reused_geometry_halves_displacement_and_keeps_stress() -> None:
    model = _inclined_bar()
    geometry = prepare_truss_geometry(model)
    result = analyze_truss(model, geometry=geometry)
    stiffened = analyze_truss(replace(model, young_moduli=np.array([2.0])), geometry=geometry)
    assert_allclose(stiffened.displacements, result.displacements / 2, atol=1e-12)
    assert_allclose(stiffened.stress, result.stress, atol=1e-12)


def test_truss_result_does_not_alias_caller_arrays() -> None:
    source = np.array([[1.0, 2.0]])
    result = TrussResult(source, source, source, source[0], source[0])
    source[:] = 9.0
    assert_allclose(result.displacements, [[1.0, 2.0]], rtol=1e-14, atol=1e-14)
    for array in (
        result.displacements,
        result.reactions,
        result.axial_forces,
        result.strain,
        result.stress,
    ):
        assert not array.flags.writeable
