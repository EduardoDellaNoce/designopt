# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How can two coordinates vary together while a third varies independently?

The first component must satisfy x² + y² <= 1. A planar region can trim
oblique corners that a box would keep. The second component has the
independent requirement |z| <= 0.6. A fresh sample checks their product.

Try replacing "planar" with "bounding-box". Compare the estimated measures.
"""

import numpy as np

from designoptrs import (
    ComponentLayout,
    DesignBox,
    DesignEvaluation,
    optimize_components_from_box,
    sample_region,
)
from designoptrs.contracts import ComponentOptimizationResult, FloatArray


def run() -> ComponentOptimizationResult:
    """Search two component regions and return their geometry and diagnostic record."""

    def evaluate(rows: FloatArray) -> DesignEvaluation:
        x, y, z = rows.T
        return DesignEvaluation(np.column_stack((x**2 + y**2 - 1, abs(z) - 0.6)))

    result = optimize_components_from_box(
        evaluate,
        DesignBox([-0.5] * 3, [0.5] * 3),
        DesignBox([-1] * 3, [1] * 3),
        ComponentLayout([[0, 1], [2]], 3),
        kinds=["planar", "bounding-box"],
        seed=4,
        options={
            "number_samples": 40,
            "maximum_exploration_iterations": 4,
            "maximum_consolidation_iterations": 2,
        },
    )
    parts: list[FloatArray] = []
    for index, region in enumerate(result["candidate_regions"]):
        draw = sample_region(region, 100, seed=10 + index)
        if draw["termination"] != "complete":
            raise RuntimeError(draw["termination"])
        rows = draw["samples"]
        np.testing.assert_array_equal(region.classify(rows)["is_inside"], True)
        parts.append(rows)
    deficits = evaluate(np.column_stack(parts)).performance_deficit
    print(result["termination_reason"], "product measure", result["final_measure"])
    print("Bad rows in 100 fresh designs", np.any(deficits > 0, axis=1).sum())
    return result


if __name__ == "__main__":
    run()
