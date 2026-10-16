"""Check the truss-analysis application example over its prescribed tube sampling domain.

The example samples tube radii and wall fractions inside a bounded domain. Every sampled tube
must give finite measures and satisfied geometry deficits.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from examples.application_examples.truss_analysis import run_tube_designs


def test_bounded_radius_wall_fraction_lesson_produces_evaluable_tubes() -> None:
    """The prescribed sampling domain returns finite channels and satisfied tube deficits."""
    result = run_tube_designs(number_samples=3)
    assert np.isfinite(result.performance).all()
    assert np.all(result.physical_feasibility < 0.0)
    assert "stress_to_yield_ratio[0]" in result.performance_names
