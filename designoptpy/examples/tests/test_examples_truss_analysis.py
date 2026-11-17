# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the truss-analysis application example against hand statics and its tube sampling domain.

The three-bar truss is statically determinate, so joint equilibrium gives its bar stresses by
hand. The example samples tube radii and wall fractions inside a bounded domain. Every sampled
tube must give finite measures and satisfied geometry deficits.
"""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose

from examples.application_examples.truss_analysis import (
    run,
    run_tube_designs,
    three_bar_member_forces,
)


def test_three_bar_truss_stresses_match_hand_statics() -> None:
    """Check three-bar stresses and member forces against joint equilibrium.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The bars carry 33.33 MPa tension (bottom) and 60.09 MPa compression (inclined).

    Each support carries half of the 10 kN load. Each inclined bar, of length L =
    sqrt(0.5**2 + 0.75**2) m, carries that half vertically, so its force is -10 kN * L / (2
    * 0.75 m). The bottom bar balances the horizontal part at the roller: 10 kN * 0.5 m / (2
    * 0.75 m). Every bar area is 1e-4 m². The call passes ``results_folder=None``, so it
    writes no run folder.

    Regression: the truss example changing force signs or disagreeing with joint equilibrium.
    """
    inclined = -10_000.0 * np.hypot(0.5, 0.75) / 1.5
    bottom = 10_000.0 * 0.5 / 1.5
    result = run(results_folder=None)
    assert_allclose(result.stress, np.array([bottom, inclined, inclined]) / 1e-4, rtol=1e-12)
    assert_allclose(three_bar_member_forces(), result.axial_force, rtol=1e-12)


def test_bounded_radius_wall_fraction_lesson_produces_evaluable_tubes() -> None:
    """The sampling domain returns finite measures and satisfied tube geometry deficits.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Positive radii and bounded wall fractions produce strictly satisfied geometry deficits.

    Regression: the tube lesson sampling invalid geometry or losing named stress evidence.
    """
    result = run_tube_designs(number_samples=3)
    assert np.isfinite(result.performance).all()
    assert np.all(result.physical_feasibility < 0.0)
    assert "stress_to_yield_ratio[0]" in result.metadata
