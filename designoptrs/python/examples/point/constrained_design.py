# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How does an active constraint move the minimum?

Minimize squared distance from (1, 1) subject to x + y <= 1. A positive
residual means the sum exceeds the limit. The nearest point lies on the
boundary. Symmetry gives equal coordinates there.

Try run(limit=1.5). Compare the returned point with the new midpoint.
"""

import numpy as np

from designoptrs import ConstraintResiduals, DesignBox, solve
from designoptrs.contracts import FloatArray, SolveResult


def run(*, limit: float = 1.0) -> SolveResult:
    """Return the constrained search record. A sum limit outside [0.5, 2] raises ValueError."""
    if not 0.5 <= limit <= 2:
        raise ValueError("Choose a limit in [0.5, 2] to start feasible and end on the boundary.")

    def residuals(point: FloatArray) -> ConstraintResiduals:
        return ConstraintResiduals([point.sum() - limit])

    # Sequential quadratic programming (SQP) solves a local model at each step.
    result = solve(
        lambda point: float(np.sum((point - 1) ** 2)),
        [0.2, 0.2],
        DesignBox([0, 0], [2, 2]),
        constraints=residuals,
        solver="sqp",
        log_evaluations=True,
    )
    print(result["status"], "success", result["success"], "feasible", result["feasible"])
    if not result["success"] or not result["feasible"]:
        raise RuntimeError(result["message"])
    point = result["point"]
    print("Design", point, "sum minus limit", point.sum() - limit)
    print("Constraint evaluations", result["counts"]["constraints"])
    np.testing.assert_allclose(point, limit / 2, atol=1e-6)
    return result


if __name__ == "__main__":
    run()
