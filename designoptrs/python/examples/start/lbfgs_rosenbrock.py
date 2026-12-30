# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How much work does an analytic gradient save?

Limited-memory Broyden–Fletcher–Goldfarb–Shanno (L-BFGS) uses recent steps
and gradient changes to choose a direction. The Rosenbrock valley bends toward
(1, 1), where both squared terms vanish. Convergence checks local stationarity.

Try changing the early stop from 3 to 10 iterations. Compare the point with the converged one.
"""

import numpy as np

from designoptrs import DesignBox, limited_memory_bfgs
from designoptrs.contracts import FloatArray, PointIteration, PointOptimizationResult


def run() -> tuple[PointOptimizationResult, PointOptimizationResult]:
    """Compare analytic and numerical gradients and return both solver records."""

    def objective(point: FloatArray) -> float:
        x, y = point
        return float((1 - x) ** 2 + 100 * (y - x**2) ** 2)

    def gradient(point: FloatArray) -> FloatArray:
        x, y = point
        return np.array([2 * (x - 1) - 400 * x * (y - x**2), 200 * (y - x**2)])

    def progress(step: PointIteration) -> bool:
        if step["iteration"] % 10 == 0:
            print("Iteration", step["iteration"], "cost", step["objective_value"])
        return False  # True asks the solver to stop.

    bounds = DesignBox([-2, -1], [2, 3])
    early = limited_memory_bfgs(
        objective, [-1.2, 1], bounds, gradient=gradient, options={"max_iterations": 3}
    )
    print("Early stop", early["status"], "success", early["success"], "point", early["point"])
    if early["success"] or early["status"] != "max_iterations":
        raise RuntimeError("The short run did not stop at the iteration limit.")
    analytic = limited_memory_bfgs(
        objective,
        [-1.2, 1],
        bounds,
        gradient=gradient,
        progress=progress,
        options={"max_iterations": 400, "retain_history": True},
    )
    numerical = limited_memory_bfgs(
        objective,
        [-1.2, 1],
        bounds,
        options={"max_iterations": 400},
    )
    for name, result in (("Analytic", analytic), ("Numerical", numerical)):
        print(
            name,
            result["status"],
            "success",
            result["success"],
            "feasible",
            result["feasible"],
            "point",
            result["point"],
            "objective calls",
            result["counts"]["objective"],
        )
        if not result["success"] or not result["feasible"] or result["objective_value"] is None:
            raise RuntimeError(result["message"])
        np.testing.assert_allclose(objective(result["point"]), result["objective_value"])
        np.testing.assert_allclose(result["point"], [1, 1], atol=1e-3)
    return analytic, numerical


if __name__ == "__main__":
    run()
