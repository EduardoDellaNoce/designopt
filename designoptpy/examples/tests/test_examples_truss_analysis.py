# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the truss-analysis example against hand statics and its tube sampling domain."""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose

from examples.application_examples.truss_analysis import (
    run,
    run_tube_designs,
    three_bar_member_forces,
)


def test_three_bar_truss_stresses_match_hand_statics() -> None:
    """Three-bar stresses and member forces match joint equilibrium, with their signs."""
    # Each support carries half of the 10 kN load. An inclined bar of length L carries that half
    # vertically, so its force is -10 kN * L / (2 * 0.75 m). The bottom bar balances the horizontal
    # part at the roller. Every bar area is 1e-4 m^2.
    inclined = -10_000.0 * np.hypot(0.5, 0.75) / 1.5
    bottom = 10_000.0 * 0.5 / 1.5
    result = run(results_folder=None)
    assert_allclose(result.stress, np.array([bottom, inclined, inclined]) / 1e-4, rtol=1e-12)
    assert_allclose(three_bar_member_forces(), result.axial_force, rtol=1e-12)


def test_bounded_radius_wall_fraction_lesson_produces_evaluable_tubes() -> None:
    """Every sampled tube gives finite measures and strictly satisfied geometry deficits."""
    result = run_tube_designs(number_samples=3)
    assert np.isfinite(result.performance).all()
    assert np.all(result.physical_feasibility < 0.0)
    assert "stress_to_yield_ratio[0]" in result.metadata
