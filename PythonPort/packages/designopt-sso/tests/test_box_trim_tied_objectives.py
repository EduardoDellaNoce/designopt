"""Check box trimming when equal objectives cannot distinguish sample retention.

Requested exclusions take priority over unchanged boundaries. Viable sample counts then
distinguish equally measured cuts. A fixed coordinate makes every box volume zero.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.sso import Box, TrimmingPasses, trim_box


@pytest.mark.parametrize("passes", list(TrimmingPasses))
def test_fixed_coordinate_removes_rejection_without_losing_viable_rows(
    passes: TrimmingPasses,
) -> None:
    """Retain both viable rows and remove an exterior rejection in a zero-volume box."""
    samples = np.array([[0.0, 0.2], [0.0, 0.4], [0.0, 0.9]])
    result = trim_box(
        samples,
        [True, True, False],
        [2],
        Box(np.array([0.0, 0.0]), np.array([0.0, 1.0])),
        passes=passes,
    )
    np.testing.assert_array_equal(result.candidate_box.classify(samples)[0], [True, True, False])
    assert result.residual_exclusions == 0
    assert result.measure == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("passes", list(TrimmingPasses))
def test_zero_volume_keeps_larger_viable_group_after_excluding_interior_rejection(
    passes: TrimmingPasses,
) -> None:
    """Remove an interior rejection and keep the two-row viable group among tied cuts."""
    samples = np.array([[0.0, 0.05], [0.0, 0.1], [0.0, 0.5], [0.0, 0.6]])
    result = trim_box(
        samples,
        [True, False, True, True],
        [1],
        Box(np.array([0.0, 0.0]), np.array([0.0, 1.0])),
        passes=passes,
    )
    np.testing.assert_array_equal(
        result.candidate_box.classify(samples)[0], [False, False, True, True]
    )
    assert result.residual_exclusions == 0
