"""Behavioral compatibility of the public family import surfaces.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.sso import family
from designopt.sso.family import common, search


@pytest.mark.parametrize("api", [family, common])
def test_assignment_facades_enumerate_all_three_variant_partitions(api: object) -> None:
    """Both supported imports enumerate the five distinct partitions of three."""
    schemes = api.all_assignment_schemes(3)
    assert {scheme.groups for scheme in schemes} == {
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 0),
        (0, 1, 1),
        (0, 1, 2),
    }


@pytest.mark.parametrize("api", [family, search])
def test_optimizer_facades_find_a_bounded_quadratic_minimum(api: object) -> None:
    """Both supported imports minimize a convex objective within supplied bounds."""
    result = api.scipy_bounded_optimizer(
        lambda design: float((design[0] - 0.25) ** 2),
        np.array([0.9]),
        np.array([0.0]),
        np.array([1.0]),
        None,
    )
    np.testing.assert_allclose(result.design, [0.25], atol=1e-6)
    assert result.cost == pytest.approx(0.0, abs=1e-10)
