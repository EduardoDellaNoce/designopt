"""Test common-design search through the product-family package.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.sso.family import find_common_design
from designopt.sso.models import Box
from designopt.sso.regions import AnalyticalRegion


def test_known_design_in_both_regions_is_a_common_design() -> None:
    """A supplied design inside the intersection of two regions is accepted."""
    regions = [AnalyticalRegion(Box([0.0], [1.0])), AnalyticalRegion(Box([0.5], [1.5]))]
    result = find_common_design(
        regions, known_designs=np.array([[0.75]]), check_score_optimization=False
    )
    assert result.feasible
    np.testing.assert_allclose(result.design, [0.75], atol=1e-12)
