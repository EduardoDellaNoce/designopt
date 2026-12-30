# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Where should the next expensive trial go?

Use a cheap stand-in for an experiment with a known minimum at x = 0.37.
Bayesian optimization fits a surrogate to the observations and ranks new
trials by expected improvement. A useful observation can precede a budget stop.

Try adding two iterations. Compare the best observed cost with zero.
"""

import numpy as np

from designoptrs import DesignBox, bayesian_optimization
from designoptrs.contracts import BayesianOptimizationResult, FloatArray


def run() -> BayesianOptimizationResult:
    """Show the trial sequence and return the fitted model and observation record."""

    def experiment(point: FloatArray) -> float:
        return float((point[0] - 0.37) ** 2)

    result = bayesian_optimization(
        experiment,
        DesignBox([0], [1]),
        seed=2,
        acquisition_function="expected_improvement",
        options={"initial_evaluations": 4, "max_iterations": 3, "trial_batch_size": 3},
    )
    costs = result["evaluated_objectives"]
    if not result["feasible"] or result["selected_observation_index"] is None:
        raise RuntimeError(result["message"])
    print("Trial positions and observed costs")
    print(np.column_stack((result["evaluated_points"], costs)))
    print(result["status"], "success", result["success"], "best observed point", result["point"])
    np.testing.assert_allclose(experiment(result["point"]), costs.min())
    np.testing.assert_allclose(
        result["point"], result["evaluated_points"][result["selected_observation_index"]]
    )
    np.testing.assert_equal(len(costs), result["counts"]["objective"])
    return result


if __name__ == "__main__":
    run()
