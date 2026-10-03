"""Compare component sharing for three products with one-dimensional feasible intervals.

Group compatible intervals heuristically and optimize all allowed sharing assignments
with a common
cost function.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.sso.family import (
    AssignmentScheme,
    BoxExhaustiveResult,
    BoxGrouping,
    group_boxes,
    optimize_box_product_family_exhaustive,
)


def sharing_cost(design: np.ndarray, assignment: AssignmentScheme) -> float:
    """Return a cost combining component-group count and design magnitude.

    Add ``0.01`` times the squared Euclidean norm to the number of groups.
    Fewer variants reduce the first term; smaller component values reduce the second.
    This weighted sum trades both terms together rather than imposing a lexicographic
    ordering.

    Parameters
    ----------
    design : ndarray
        Candidate values selected for all component groups in the assignment.
        The exhaustive optimizer determines its exact flattened shape.
    assignment : AssignmentScheme
        Product-to-group allocation whose number of distinct groups measures
        how many component variants the family must manufacture.

    Returns
    -------
    float
        Number of component groups plus ``0.01`` times the squared Euclidean
        norm of ``design``. The group-count term encourages shared components.
        The magnitude term also affects the total cost.

    Notes
    -----
    Lexicographic ordering gives strict priority to the first objective before
    considering the next.
    The weighted sum can instead accept a change in either term when the total
    decreases.
    """

    return float(assignment.number_of_groups + 0.01 * np.sum(design**2))


def run() -> tuple[BoxGrouping, BoxExhaustiveResult]:
    """Return heuristic interval grouping and exhaustive product-family optimization results.

    Three products have one-dimensional feasible intervals. Products can share a
    component value
    where their intervals intersect.
    The heuristic proposes compatible groups. The exhaustive optimizer considers every
    allowed
    assignment using sharing_cost.

    Returns
    -------
    grouping : BoxGrouping
        First heuristic grouping proposed for the single component.
    optimization : BoxExhaustiveResult
        Exhaustive results, including the best assignment and continuous
        component design for each requested component count.
    """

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
