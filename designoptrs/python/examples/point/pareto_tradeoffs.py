# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Which compromise should we choose between two competing targets?

Each x in [0, 1] has costs x² and (1-x)². Improving either cost increases
the other. The Pareto archive holds observed tradeoffs. Here the preference
is to minimize the larger cost, whose exact minimum occurs at x = 0.5.

Try changing the population size. How close is the selected design to 0.5?
"""

import numpy as np

from designoptrs import DesignBox, pareto_search
from designoptrs.contracts import FloatArray, ParetoResult


def run() -> ParetoResult:
    """Print the observed compromise and return the search record with its archive."""

    def costs(point: FloatArray) -> FloatArray:
        x = point[0]
        return np.array([x**2, (1 - x) ** 2])

    result = pareto_search(
        costs,
        DesignBox([0], [1]),
        seed=2,
        options={"population_size": 16, "max_iterations": 6},
    )
    designs = result["pareto_designs"]
    values = result["pareto_objectives"]
    if not len(designs):
        raise RuntimeError("The search returned an empty archive.")
    np.testing.assert_allclose(np.sqrt(values).sum(axis=1), 1.0)
    np.testing.assert_allclose(values[:, 0], designs[:, 0] ** 2)
    chosen = np.argmin(np.max(values, axis=1))
    print(
        result["status"],
        "success",
        result["success"],
        len(designs),
        "archived designs after",
        result["evaluations"],
        "evaluations",
    )
    print("Best observed compromise", designs[chosen], "costs", values[chosen])
    return result


if __name__ == "__main__":
    run()
