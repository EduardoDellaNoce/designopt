"""Check bounded minimization through public and direct workflow entry points.

Both entry points solve the same scalar quadratic.
Its known minimum verifies that dispatch and the owning workflow preserve observable solver
behavior.

Selecting a solver from the supplied name is dispatch.
The direct entry point calls the same solver function without that selection step.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

import designopt.point as point
from designopt.point.workflow_dispatch import solve as dispatch_solve


def test_public_and_direct_solver_find_the_bounded_minimum() -> None:
    """Public workflow entry points support Python problem construction and solving."""
    problem = point.OptimizationProblem(
        lambda samples: (samples[:, 0] - 0.25) ** 2, np.array([[0.8]]), point.Bounds([0.0], [1.0])
    )
    for solve in (point.solve, dispatch_solve):
        result = solve(problem, "scipy-minimize")
        assert result.success
        np.testing.assert_allclose(result.point, [0.25], atol=1e-5)
