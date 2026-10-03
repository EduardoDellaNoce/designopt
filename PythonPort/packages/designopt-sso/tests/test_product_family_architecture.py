"""Test common-design search through the public component-family interface.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.sso.family import components
from designopt.sso.models import Box
from designopt.sso.regions import AnalyticalRegion


def test_family_facade_finds_a_known_common_design() -> None:
    """The public interface evaluates a supplied design in intersecting regions."""
    regions = [AnalyticalRegion(Box([0.0], [1.0])), AnalyticalRegion(Box([0.5], [1.5]))]
    result = components.find_common_design(
        regions, known_designs=np.array([[0.75]]), check_score_optimization=False
    )
    assert result.feasible
    np.testing.assert_allclose(result.design, [0.75], atol=1e-12)
