# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Can a good design be physically infeasible?

Each sample row holds a position x and a fixed clearance c. Performance requires
x² <= 1. Physical feasibility requires x >= c. Each signed deficit is positive
when its requirement fails. A valid row passes both tests.

Try run(clearance=1.2). Which labels can still be true?
"""

import numpy as np

from designoptrs import DesignBox, DesignEvaluation, sample_box, score_deficits
from designoptrs.contracts import BooleanArray, FloatArray


def run(*, clearance: float = 0.5) -> tuple[FloatArray, BooleanArray, BooleanArray]:
    """Fix a finite clearance and return the rows, good labels and physical feasibility labels."""
    domain = DesignBox([-2.0, clearance], [2.0, clearance])
    samples = sample_box(domain, 24, seed=17)
    x, c = samples.T
    evaluation = DesignEvaluation((x**2 - 1)[:, None], (c - x)[:, None])
    good, _ = score_deficits(evaluation.performance_deficit)
    physical, _ = score_deficits(evaluation.physical_feasibility_deficit)
    valid = good & physical
    np.testing.assert_array_equal(valid, (abs(x) <= 1) & (x >= clearance))
    print(
        f"{len(x)} rows, {good.sum()} good, {physical.sum()} physically feasible, {valid.sum()} valid"
    )
    print("Good but physically infeasible positions", x[good & ~physical])
    return samples, good, physical


if __name__ == "__main__":
    run()
