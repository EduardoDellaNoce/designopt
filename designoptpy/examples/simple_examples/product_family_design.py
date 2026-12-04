# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare component sharing for three products with one-dimensional good intervals.

Group compatible intervals heuristically and optimize all
allowed sharing assignments with a common cost function.
Products can share a component value only inside the intersection of their good intervals.
The cost adds the number of component variants and 0.01 times the squared design magnitude, so
fewer variants compete with smaller designs. The other ``product_family_*`` lessons of this
folder check further family steps against exact references.

A call of :func:`run`, and also direct execution, prints the heuristic and the optimal
assignments. It records this console output in a new ``RESULTS/product_family_design/<timestamp>``
folder below the current folder. ``results_folder=None``, or the script option ``--no-save``,
writes no file. The example draws no figure.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from designoptpy.core.io import RunArchive
from designoptpy.sso.family import (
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
    This weighted sum trades both terms together rather than imposing a lexicographic ordering.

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
    Lexicographic ordering gives strict priority to the first objective before considering the next.
    The weighted sum can instead accept a change in either term when the total decreases.
    """

    return float(assignment.number_of_groups + 0.01 * np.sum(design**2))


def run(
    *, results_folder: str | Path | None = "RESULTS"
) -> tuple[BoxGrouping, BoxExhaustiveResult]:
    """Print and return heuristic interval grouping and exhaustive product-family results.

    Three products have one-dimensional good intervals: ``[0, 1]``, ``[0.5, 1.5]``,
    and ``[2, 3]``. Products can share a component value where their intervals intersect.
    The heuristic proposes compatible groups.
    For this single component, enumerate all product-to-group assignments and solve each
    continuous design problem that has a solution using :func:`sharing_cost`.
    The function prints both assignments, the optimal design, and its cost.

    Parameters
    ----------
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/product_family_design/<timestamp>`` run folder. A
        relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call. None writes no file.

    Returns
    -------
    grouping : BoxGrouping
        First heuristic grouping proposed for the single component.
    optimization : BoxExhaustiveResult
        Assignment candidates and diagnostics per component.
        ``best_by_component`` selects the lowest-cost eligible candidate for each component.
        This example requests one component; the result is not a cost curve over variant counts.

    Notes
    -----
    Exhaustive means enumerating the discrete assignments.
    For each assignment with a solution, the default continuous solver uses local Sequential Least
    Squares Programming (SLSQP). It does not certify global optimality for arbitrary costs.

    This toy problem has an independent analytic optimum.
    Products 0 and 1 share ``0.5``; product 2 uses ``2.0``.
    Their shared interval is ``[0.5, 1]``; product 2 cannot share with either product.
    At least two groups are therefore necessary.
    Within these nonnegative intervals, the positive quadratic term is smallest at each lower bound.
    The two-group cost is ``2 + 0.01 * (0.5**2 + 2.0**2) = 2.0425``.
    Every three-group cost is at least three, so this two-group design is the global optimum here.
    The printed optimal labels refer to this analytic reference, not a general solver guarantee.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("product_family_design", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)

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
        best = optimization.best_by_component[0]
        print("heuristic assignment:", grouping.assignment.groups)
        print("optimal assignment:", best.assignment.groups)
        print("optimal design:", best.optimization.design)
        print("optimal cost:", best.optimization.cost)
    return grouping, optimization


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare component sharing for three products and record the run below RESULTS "
            "in the current folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    run(results_folder=None if parser.parse_args().no_save else "RESULTS")
