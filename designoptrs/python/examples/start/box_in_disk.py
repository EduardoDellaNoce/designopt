# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Does a box that passes a sample check fit inside the unit disk?

The search grows a box and trims it using rows with positive deficits.
Fresh samples can reveal a missed violation. Here we can also check the
whole box. Each squared coordinate is largest at one of its endpoints,
so the corner farthest from the origin gives the largest squared radius.

Try run(number_samples=200). Compare the worst deficit and evaluation count.
"""

from itertools import product

import numpy as np

from designoptrs import DesignBox, DesignEvaluation, optimize_box, sample_box
from designoptrs.contracts import BoxOptimizationResult, FloatArray


def run(*, number_samples: int = 100) -> BoxOptimizationResult:
    """Search with a positive number of rows per step and return the box and run evidence."""

    def disk(rows: FloatArray) -> DesignEvaluation:
        return DesignEvaluation(np.sum(rows**2, axis=1, keepdims=True) - 1)

    domain = DesignBox([-1.2, -1.2], [1.2, 1.2])
    result = optimize_box(
        disk,
        DesignBox([-0.1, -0.1], [0.1, 0.1]),
        domain,
        seed=7,
        options={"number_samples": number_samples, "retain_history": True},
    )
    for step in result["iterations"]:
        if not np.array_equal(step["interval_size_before_trim"], step["interval_size_after_trim"]):
            print(
                "First trim at iteration",
                step["iteration"],
                "acceptable rows",
                step["number_acceptable"],
            )
            print(
                "Widths before and after trimming",
                step["interval_size_before_trim"],
                step["interval_size_after_trim"],
                "rolled back",
                step["rolled_back"],
            )
            break
    box = result["candidate_box"]
    np.testing.assert_array_equal(domain.contains([box.lower, box.upper]), True)
    check = sample_box(box, 10_000, seed=912)
    deficits = disk(check).performance_deficit
    farthest = np.maximum(abs(box.lower), abs(box.upper))
    radius_squared = float(farthest @ farthest)
    corners = np.array(list(product(*zip(box.lower, box.upper, strict=True))))
    np.testing.assert_allclose(radius_squared, np.sum(corners**2, axis=1).max())
    worst = radius_squared - 1
    if np.max(deficits) > worst + 1e-14:
        raise ArithmeticError("A sampled deficit exceeds the corner bound.")
    print(
        result["termination_reason"],
        result["evaluated_rows"],
        "search rows in",
        result["evaluation_batches"],
        "batches",
    )
    print("Box bounds", box.lower, box.upper)
    print("Largest squared radius", radius_squared)
    print(f"{(deficits > 0).sum()} of {len(check)} fresh rows outside the disk")
    print("Estimated purity (fraction of good rows)", np.mean(deficits <= 0))
    print(
        f"Worst corner deficit {worst:.6g}. Whole box inside disk at computed precision? {worst <= 0}"
    )
    return result


if __name__ == "__main__":
    run()
