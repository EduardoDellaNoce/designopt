# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How do physical requirements change the treatment of the same designs?

Performance requires |x| <= 0.6. Physical feasibility requires x >= 0.
The search trims around unacceptable rows. Purity is the fraction of acceptable
rows. Useful rows support the retained geometry. Omega0 ignores physical feasibility.
Omega1 requires both tests for acceptance. Omega2 accepts good rows.
Omega3 accepts good rows and all physically infeasible rows.
Only physically feasible rows are useful under Omega2 and Omega3.

Try changing the physical limit to 0.3. Compare the counts across rules.
"""

from typing import Literal

import numpy as np

from designoptrs import DesignBox, DesignEvaluation, optimize_box
from designoptrs.contracts import BoxIteration, FloatArray


def run() -> dict[str, BoxIteration]:
    """Apply four rules to the same first sample and return the retained steps."""

    physical_limit = 0.0

    def evaluate(rows: FloatArray) -> DesignEvaluation:
        return DesignEvaluation(abs(rows) - 0.6, physical_limit - rows)

    domain = DesignBox([-1], [1])
    steps: dict[str, BoxIteration] = {}
    rules: tuple[Literal["Omega0", "Omega1", "Omega2", "Omega3"], ...] = (
        "Omega0",
        "Omega1",
        "Omega2",
        "Omega3",
    )
    for rule in rules:
        result = optimize_box(
            evaluate,
            domain,
            domain,
            seed=9,
            options={
                "requirement_space": rule,
                "number_samples": 40,
                "save_evaluated_samples": True,
                "maximum_exploration_iterations": 1,
                "maximum_consolidation_iterations": 0,
            },
        )
        step = result["iterations"][0]
        steps[rule] = step
        samples = step["samples"]
        if samples is None:
            raise RuntimeError("The search did not retain the requested samples.")
        np.testing.assert_array_equal(samples, steps["Omega0"]["samples"])
        good = abs(samples[:, 0]) <= 0.6
        physical = samples[:, 0] >= physical_limit
        acceptable = good
        if rule == "Omega1":
            acceptable = good & physical
        elif rule == "Omega3":
            acceptable = good | ~physical
        useful = physical if rule in ("Omega2", "Omega3") else np.ones_like(good)
        np.testing.assert_equal(step["number_acceptable"], int(acceptable.sum()))
        np.testing.assert_equal(step["number_useful"], int(useful.sum()))
        np.testing.assert_allclose(step["purity"], acceptable.mean())
        print(
            rule,
            "good",
            step["number_good"],
            "physically feasible",
            step["number_physically_feasible"],
            "acceptable",
            step["number_acceptable"],
            "useful",
            step["number_useful"],
            "purity",
            step["purity"],
        )
    return steps


if __name__ == "__main__":
    run()
