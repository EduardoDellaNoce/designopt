# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Which product variants can use the same part?

Each variant permits an interval of part lengths. A group can share a part
only if all its intervals intersect. Cost counts distinct parts, so a minimum
cost design uses the fewest compatible groups. The first and last intervals
are disjoint. The first two overlap, so two groups suffice.

Try moving the second lower bound to 1.1. Which variants can still share?
"""

from designoptrs import AssignmentScheme, DesignBox, optimize_product_family
from designoptrs.contracts import FamilyOptimizationResult, FloatArray


def run() -> FamilyOptimizationResult:
    """Minimize the number of part sizes and return the assignment search evidence."""

    def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
        # The exact length within an intersection does not affect the tooling cost.
        return float(assignment.number_of_groups)

    boxes = [DesignBox([0.5], [1.0]), DesignBox([0.8], [1.4]), DesignBox([1.2], [1.6])]
    result = optimize_product_family(
        cost,
        boxes=boxes,
        seed=4,
        options={"continuous": {"method": "coordinate-poll", "maximum_iterations": 0}},
    )
    best = result["best"]
    if best is None or best["outcome"] != "feasible":
        raise RuntimeError("No compatible assignment was returned.")
    if boxes[0].upper[0] >= boxes[-1].lower[0] or best["cost"] != 2:
        raise ArithmeticError("Two sizes suffice because the middle interval overlaps a neighbor.")
    groups = best["assignment"].groups
    for group in set(groups):
        members = [box for box, label in zip(boxes, groups, strict=True) if label == group]
        lower = max(box.lower[0] for box in members)
        upper = min(box.upper[0] for box in members)
        if lower > upper:
            raise ArithmeticError("A group has no shared length.")
        print(f"Group {group} can use lengths from {lower} to {upper}")
    print("Group per variant", groups, "cost", best["cost"])
    print(result["termination"], "complete traversal", result["traversal_complete"])
    return result


if __name__ == "__main__":
    run()
