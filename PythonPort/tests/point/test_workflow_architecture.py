"""Import contracts for decomposed point-workflow capabilities.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

import designopt.point as point
from designopt.point import workflows as facade


def test_workflow_facades_solve_the_same_bounded_problem() -> None:
    """Public workflow entry points support native problem construction and solving."""
    problem = point.OptimizationProblem(
        lambda samples: (samples[:, 0] - 0.25) ** 2, np.array([[0.8]]), point.Bounds([0.0], [1.0])
    )
    for solve in (point.solve, facade.solve):
        result = solve(problem, "scipy-minimize")
        assert result.success
        np.testing.assert_allclose(result.x, [0.25], atol=1e-5)
