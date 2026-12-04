# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test stress under stiffness changes and the ownership of result arrays.

A statically determinate truss has stresses set by equilibrium alone.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose

from designoptpy.truss import TrussModel, TrussResult, analyze_truss, prepare_truss_geometry


def _inclined_bar() -> TrussModel:
    """Return a unit bar from (0, 0) to (1, 1) with E = A = 1 and only x free at its end."""
    return TrussModel(
        [[0.0, 0.0], [1.0, 1.0]],
        [[0, 1]],
        [1.0],
        [1.0],
        [[0.0, 0.0], [1.0, 0.0]],
        [[True, True], [False, True]],
    )


def test_stiffer_material_on_reused_geometry_halves_displacement_and_keeps_stress() -> None:
    """Reused geometry with doubled modulus halves displacement and keeps the stress."""
    model = _inclined_bar()
    geometry = prepare_truss_geometry(model)
    result = analyze_truss(model, geometry=geometry)
    stiffened = analyze_truss(replace(model, young_moduli=np.array([2.0])), geometry=geometry)
    assert_allclose(stiffened.displacements, result.displacements / 2, atol=1e-12)
    # The single-bar force follows from equilibrium alone.
    assert_allclose(stiffened.stress, result.stress, atol=1e-12)


def test_truss_result_does_not_alias_caller_arrays() -> None:
    """Truss results copy caller arrays and expose them as read-only."""
    source = np.array([[1.0, 2.0]])
    result = TrussResult(source, source, source[0], source[0], source[0])
    source[:] = 9.0
    assert_allclose(result.displacements, [[1.0, 2.0]], rtol=1e-14, atol=1e-14)
    for array in (
        result.displacements,
        result.reactions,
        result.axial_force,
        result.strain,
        result.stress,
    ):
        assert not array.flags.writeable
