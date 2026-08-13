"""Optimize a three-product family with shared one-dimensional components.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.product_family import (
    AssignmentScheme,
    BoxExhaustiveResult,
    BoxGrouping,
    group_boxes,
    optimize_box_product_family_exhaustive,
)


def sharing_cost(design: np.ndarray, assignment: AssignmentScheme) -> float:
    """Penalize component variants, then prefer smaller feasible designs."""

    return float(assignment.number_of_groups + 0.01 * np.sum(design**2))


def run() -> tuple[BoxGrouping, BoxExhaustiveResult]:
    """Group compatible product intervals and optimize every assignment."""

    boxes = np.array(
        [
            [[0.0, 0.5, 2.0]],
            [[1.0, 1.5, 3.0]],
        ]
    )
    grouping = group_boxes(boxes, ((0,),))[0]
    optimization = optimize_box_product_family_exhaustive(
        sharing_cost,
        boxes,
        component_indices=((0,),),
    )
    return grouping, optimization


if __name__ == "__main__":
    heuristic, result = run()
    best = result.best_by_component[0]
    print("heuristic assignment:", heuristic.assignment.groups)
    print("optimal assignment:", best.assignment.groups)
    print("optimal design:", best.optimization.design)
    print("optimal cost:", best.optimization.cost)
