# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare component sharing for three products with one-dimensional good intervals.

Three products have the good intervals ``[0, 1]``, ``[0.5, 1.5]``, and ``[2, 3]`` for one
component. Products can share a component value only inside the intersection of their good
intervals. A heuristic proposes compatible groups. The exhaustive optimizer enumerates all
allowed product-to-group assignments and solves the continuous design problem of each
assignment that has a solution, with one common cost function. The cost adds the number of
component variants and 0.01 times the squared design magnitude, so fewer variants compete with
smaller designs. The default continuous solver is local Sequential Least Squares Programming
(SLSQP), so in general the exhaustive search does not certify a global optimum.

This toy problem has an independent analytic optimum. Products 0 and 1 share the interval
``[0.5, 1]``; product 2 cannot share with either product. At least two groups are therefore
necessary. In these nonnegative intervals, the quadratic term is smallest at each lower bound.
Products 0 and 1 share ``0.5``, product 2 uses ``2.0``, and the cost is
``2 + 0.01 * (0.5**2 + 2.0**2) = 2.0425``. Every three-group cost is at least three, so this
two-group design is the global optimum. The printed "optimal" labels refer to this analytic
reference, not to a general solver guarantee. The other ``product_family_*`` lessons of this
folder check further family steps against exact references.

A call of :func:`run`, and also direct execution, prints the heuristic and the optimal
assignments, the optimal design, and its cost. It records this console output in a new
``RESULTS/product_family_design/<timestamp>`` folder below the current folder.
``results_folder=None``, or the script option ``--no-save``, writes no file. The example draws
no figure.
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
    """Return the number of component groups plus 0.01 times the squared design norm.

    Parameters
    ----------
    design : ndarray
        Candidate values of all component groups in the assignment. The exhaustive optimizer
        sets its flattened shape.
    assignment : AssignmentScheme
        Product-to-group allocation. Its number of groups is the number of component variants
        that the family must manufacture.

    Returns
    -------
    float
        Weighted sum of the group count and the squared Euclidean norm of ``design``.

    Notes
    -----
    A weighted sum accepts a change in either term when the total decreases. A lexicographic
    ordering would instead give the group count strict priority over the magnitude.
    """

    return float(assignment.number_of_groups + 0.01 * np.sum(design**2))


def run(
    *, results_folder: str | Path | None = "RESULTS"
) -> tuple[BoxGrouping, BoxExhaustiveResult]:
    """Print and return the heuristic grouping and the exhaustive product-family result.

    The exhaustive search uses :func:`sharing_cost`. The module docstring describes the
    problem and its analytic optimum.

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
        ``best_by_component`` holds the lowest-cost candidate with a design for each component.
        This example requests one component; the result is not a cost curve over variant counts.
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
