"""Behavior of the public solver entry point and its owning workflow module.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

import designopt.point as point
from designopt.point.workflow_dispatch import solve as dispatch_solve


def test_public_and_direct_solver_find_the_bounded_minimum() -> None:
    """Public workflow entry points support native problem construction and solving."""
    problem = point.OptimizationProblem(
        lambda samples: (samples[:, 0] - 0.25) ** 2, np.array([[0.8]]), point.Bounds([0.0], [1.0])
    )
    for solve in (point.solve, dispatch_solve):
        result = solve(problem, "scipy-minimize")
        assert result.success
        np.testing.assert_allclose(result.point, [0.25], atol=1e-5)
