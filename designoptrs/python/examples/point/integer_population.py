# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How do we search over whole modules and a continuous setting?

One module count n and a common power setting p produce n*p units.
Differential evolution combines population members, then projects coordinate
zero to an integer. The loss penalizes both missed demand and extra modules.

Try doubling max_iterations. Check whether the loss improves for this seed.
"""

import numpy as np

from designoptrs import DesignBox, optimize_population_domain
from designoptrs.contracts import FeasiblePopulationResult, FloatArray


def run() -> FeasiblePopulationResult:
    """Search for a module count and setting and return the best observed candidate and history."""

    def loss(point: FloatArray) -> float:
        n, power = point
        return float((n * power - 3.3) ** 2 + 0.01 * n)

    domain = DesignBox([1, 0.1], [6, 1])
    result = optimize_population_domain(
        "differential-evolution",
        loss,
        domain,
        integer_variables=[0],
        seed=2,
        options={"population": {"population_size": 16, "max_iterations": 20}},
    )
    print(result["status"], "success", result["success"], "feasible", result["feasible"])
    point = result["point"]
    if point is None or result["objective_value"] is None or not result["feasible"]:
        raise RuntimeError("The search returned no feasible candidate with a cost.")
    n, power = point
    if n != round(n) or not domain.contains(point[None, :])[0]:
        raise ArithmeticError("The candidate violates the mixed-integer domain.")
    np.testing.assert_allclose(loss(point), result["objective_value"])
    print(f"{n:.0f} modules at {power:.4f}, output {n * power:.4f}, loss {loss(point):.6g}")
    return result


if __name__ == "__main__":
    run()
