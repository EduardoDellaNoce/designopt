# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check stress under stiffness changes and result array ownership.

A statically determinate truss carries its loads by equilibrium alone, so a stiffer material
changes displacements but not stresses. A result stores read-only copies of caller arrays.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose

from designoptpy.truss import TrussModel, TrussResult, analyze_truss, prepare_truss_geometry


def _inclined_bar() -> TrussModel:
    """Return a unit-modulus, unit-area bar from (0, 0) to (1, 1) with only x free at its end.

    No inputs.

    Returns
    -------
    TrussModel
        Truss geometry, supports, loads, and properties specified above.

    Notes
    -----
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


def test_stiffer_material_on_reused_geometry_halves_displacement_and_keeps_stress() -> None:
    """Check reused geometry with doubled modulus and unchanged equilibrium-determined stress.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Axial displacement is inversely proportional to modulus. The single-bar force follows from
    equilibrium alone.

    Regression: Prevent reused geometry from retaining stale stiffness or changing
    equilibrium-determined stresses.
    """
    model = _inclined_bar()
    geometry = prepare_truss_geometry(model)
    result = analyze_truss(model, geometry=geometry)
    stiffened = analyze_truss(replace(model, young_moduli=np.array([2.0])), geometry=geometry)
    assert_allclose(stiffened.displacements, result.displacements / 2, atol=1e-12)
    assert_allclose(stiffened.stress, result.stress, atol=1e-12)


def test_truss_result_does_not_alias_caller_arrays() -> None:
    """Check that truss results copy caller arrays and expose them as read-only.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Changing the source after construction must leave stored displacements unchanged.

    Regression: Prevent caller mutation or writable result exposure from changing stored truss
    responses.
    """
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
