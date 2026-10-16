"""Check that box trimming counts every order/anchor pass, including exact duplicate passes.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.sso import Box, BoxTrimmingControls, TrimmingPasses, trim_box


def test_anchored_passes_inside_the_unanchored_box_count_as_completed() -> None:
    """Every viable anchor stays inside the unanchored result, so all four passes count."""
    result = trim_box(
        [[0.1], [0.3], [0.5], [0.9]], [True, True, True, False], [3], Box([0.0], [1.0])
    )
    # The upper cut halfway between 0.5 and 0.9 keeps all three viable rows.
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0.0], [0.7]], atol=1e-12)
    assert result.measure == pytest.approx(0.7, abs=1e-12)
    assert result.passes_completed == 4
    assert result.search_complete
    assert result.residual_exclusions == 0


@pytest.mark.parametrize(
    ("passes", "maximum_passes", "completed", "complete"),
    [
        (TrimmingPasses.FULL, None, 4, True),
        (TrimmingPasses.REDUCED, None, 4, True),
        (TrimmingPasses.FULL, 3, 3, False),
    ],
)
def test_mixed_duplicate_and_new_anchored_passes_keep_counts_and_box(
    passes: TrimmingPasses, maximum_passes: int | None, completed: int, complete: bool
) -> None:
    """Anchors 0.6 and 0.9 repeat the unanchored pass; anchor 0.1 needs a new pass."""
    result = trim_box(
        [[0.1], [0.4], [0.6], [0.9]],
        [True, False, True, True],
        [1],
        Box([0.0], [1.0]),
        passes=passes,
        controls=BoxTrimmingControls(maximum_passes=maximum_passes),
    )
    # The lower cut at 0.5 (measure 0.5) beats the anchor-0.1 upper cut at 0.25.
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0.5], [1.0]], atol=1e-12)
    assert result.measure == pytest.approx(0.5, abs=1e-12)
    assert result.passes_completed == completed
    assert result.search_complete is complete
    assert result.residual_exclusions == 0
