"""Check set-walk movement with fixed coordinates and tiny finite directions.

Fixed proposal coordinates must stay fixed without preventing movement elsewhere.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.sso import (
    BoundingBoxRegion,
    Box,
    ComponentLayout,
    sample_set_hit_and_run,
)


@pytest.mark.parametrize("magnitude", [1.0, 1e-310])
def test_set_walk_moves_only_in_free_coordinates(magnitude: float) -> None:
    """Move inside a horizontal interval for ordinary and tiny directions.

    Both supplied direction coordinates are nonzero. The fixed coordinate
    must be masked before normalization and bounded chord construction.
    """
    region = BoundingBoxRegion(Box([0, 0], [1, 1])).generated([[0.2, 0.4], [0.8, 0.4]])

    def directions(box: Box, number_samples: int, rng: np.random.Generator) -> np.ndarray:
        """Return controlled equal direction components for each requested row."""
        del box, rng
        return np.full((number_samples, 2), magnitude)

    result = sample_set_hit_and_run(
        (region,),
        ComponentLayout(([0, 1],), 2),
        8,
        np.random.default_rng(31),
        sampler=directions,
        steps_per_sample=1,
        selection="random",
    )
    np.testing.assert_allclose(result.samples[:, 1], 0.4, atol=1e-12)
    assert np.all((result.samples[:, 0] > 0.2) & (result.samples[:, 0] < 0.8))
    assert np.ptp(result.samples[:, 0]) > 0.1
    assert region.classify(result.samples).is_inside.all()


def test_set_walk_preserves_a_single_point_candidate() -> None:
    """Return a fixed candidate point when its proposal box has no free coordinate.

    A zero-dimensional proposal box has no chord direction. Its retained seed
    remains the only valid chain state.
    """
    region = BoundingBoxRegion(Box([0, 0], [1, 1])).generated([[0.3, 0.4]])
    result = sample_set_hit_and_run(
        (region,),
        ComponentLayout(([0, 1],), 2),
        3,
        np.random.default_rng(31),
        selection="random",
    )
    np.testing.assert_allclose(result.samples, [[0.3, 0.4]] * 3, atol=1e-12)
