"""Test the bounded optimizer exported by the product-family package.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.sso.family import scipy_bounded_optimizer


def test_scipy_bounded_optimizer_finds_a_bounded_quadratic_minimum() -> None:
    """The adapter minimizes a convex objective within supplied bounds."""
    result = scipy_bounded_optimizer(
        lambda design: float((design[0] - 0.25) ** 2),
        np.array([0.9]),
        np.array([0.0]),
        np.array([1.0]),
        None,
    )
    # The analytic minimizer of (x - 0.25)**2 on [0, 1] is x = 0.25 with cost 0.
    np.testing.assert_allclose(result.design, [0.25], atol=1e-6)
    assert result.cost == pytest.approx(0.0, abs=1e-10)
