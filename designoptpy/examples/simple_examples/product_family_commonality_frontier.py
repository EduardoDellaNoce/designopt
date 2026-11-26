# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Grow commonality patterns level by level, and skip every superset of a failed pattern.

Problem: before a product family is optimized, a validation decides which product subsets can
share one component design. A subset is a commonality pattern: a Boolean mask with one entry per
product. The validation starts with the singletons and grows the patterns that were not proven
infeasible by one product per level. This lesson shows the growth step and its use.

Part 1, the expansion step. The cardinality of a mask is its number of selected products.
:func:`~designoptpy.sso.family.increase_binary_cardinality` turns each zero of each row into a
one and keeps every resulting mask once, in descending binary order. All input rows must have one
cardinality. The lesson checks seven cases, including duplicates, full and empty inputs, and the
error for mixed cardinalities.

Part 2, the commonality frontier. Three products are closed intervals, and a design is inside a
product exactly in its interval. The common-design search skips retained samples and replaces
the numerical solver by a midpoint rule (:func:`midpoint_optimizer`): the proposal is the midpoint
of the search bounds, the common bounds of the subset. The family workflow verifies the proposal
as usual. A subset whose common bounds are empty is certified infeasible, and every superset of
it is pruned without a search.

A call of :func:`run`, and also direct execution, prints the expansion cases, the frontier table
of two interval families, and why the pruning is exact. It records the console output in a new
``RESULTS/product_family_commonality_frontier/<timestamp>`` folder below the current folder.
``results_folder=None``, or the script option ``--no-save``, writes no file. The lesson draws no
figure. Every printed value is checked against its hand-calculated reference.

Printed product numbers are one-based ("products 2 and 3"). Arrays, pattern masks, and
assignment group labels are zero-based, as the library returns them; mask ``011`` selects
products 2 and 3.
"""

from __future__ import annotations

import argparse
import logging
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.sso import AnalyticalRegion
from designoptpy.sso.family import (
    CommonalityValidationResult,
    CommonDesignOptions,
    SubproblemResult,
    all_binary_vectors,
    increase_binary_cardinality,
    validate_component_commonality,
)
from designoptpy.sso.family.search_adapters import (
    EqualityConstraint,
    InequalityConstraint,
    ScalarObjective,
)

#: Explicit pattern checks of the frontier validation. Three products have seven nonempty
#: subsets, so the budget permits every pattern.
FRONTIER_CHECK_BUDGET: Final = 7

# Interval families of part 2, one row (lower, upper) per product.
_MIXED_INTERVALS: Final = ((0.0, 4.0), (1.0, 3.0), (3.5, 5.0))
_DISJOINT_INTERVALS: Final = ((0.0, 1.0), (2.0, 3.0), (4.0, 5.0))

# Expected frontier of each family: witnessed patterns with (witness, lower, upper), failed
# patterns, explicit checks, and pruned patterns. No pattern of either family is unresolved.
type _Frontier = tuple[dict[str, tuple[float, float, float]], tuple[str, ...], int, int]
_MIXED_FRONTIER: Final[_Frontier] = (
    {
        "100": (2.0, 0.0, 4.0),
        "010": (2.0, 1.0, 3.0),
        "001": (4.25, 3.5, 5.0),
        "110": (2.0, 1.0, 3.0),
        "101": (3.75, 3.5, 4.0),
    },
    ("011",),
    6,
    1,
)
_DISJOINT_FRONTIER: Final[_Frontier] = (
    {"100": (0.5, 0.0, 1.0), "010": (2.5, 2.0, 3.0), "001": (4.5, 4.0, 5.0)},
    ("110", "101", "011"),
    6,
    0,
)


def midpoint_optimizer(
    objective: ScalarObjective,
    initial_design: FloatArray,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: InequalityConstraint | None,
    equality_constraint: EqualityConstraint | None = None,
    **options: object,
) -> SubproblemResult:
    """Propose the midpoint of the search bounds, a solver replacement for exact intervals.

    The function implements the :class:`~designoptpy.sso.family.BoundedOptimizer` protocol.
    Its proposal is ``0.5 * (lower_bounds + upper_bounds)``. The rule defines the proposal by
    the bounds alone, so the start design does not change it. The reported cost is positive
    infinity when ``constraint`` exists and any of its residuals at the midpoint is positive,
    else ``objective(midpoint)``.

    Parameters
    ----------
    objective : ScalarObjective
        Scalar objective of one design vector.
    initial_design : FloatArray
        Start vector of the protocol; the rule does not use it.
    lower_bounds, upper_bounds : FloatArray
        Finite bound vectors of one width, lower bounds not above upper bounds.
    constraint : InequalityConstraint | None
        Inequality residuals that are feasible at or below zero, or ``None``.
    equality_constraint : EqualityConstraint | None, default=None
        Must be ``None``: the midpoint rule cannot satisfy equality constraints.
    **options : object
        Must be empty: the midpoint rule takes no options.

    Returns
    -------
    SubproblemResult
        The midpoint and its reported cost. The family workflow ignores the reported cost,
        verifies the midpoint, and recomputes its cost.

    Raises
    ------
    ValueError
        If ``equality_constraint`` is given.
    TypeError
        If a keyword option is given.

    Notes
    -----
    For one-dimensional intervals, the common bounds of a subset are exactly its intersection.
    The midpoint of a nonempty intersection is therefore inside every member interval, so the
    rule always finds a witness when one exists. This exact case replaces a numerical solver,
    which would need iterations and tolerances to reach the same point.
    """
    del initial_design
    if equality_constraint is not None:
        raise ValueError("the midpoint rule cannot satisfy equality constraints")
    if options:
        raise TypeError("the midpoint rule takes no options")
    design = 0.5 * (np.asarray(lower_bounds, dtype=np.float64) + upper_bounds)
    if constraint is not None and np.any(np.asarray(constraint(design)) > 0.0):
        return SubproblemResult(design, np.inf)
    return SubproblemResult(design, float(objective(design)))


def interval_regions(bounds: FloatArray) -> tuple[AnalyticalRegion, ...]:
    """Return one product region per interval: inside exactly in its closed interval.

    Parameters
    ----------
    bounds : FloatArray
        Finite interval bounds of shape ``(n_products, 2)``, one ``(lower, upper)`` row per
        product with ``lower <= upper``.

    Returns
    -------
    tuple[AnalyticalRegion, ...]
        Regions without a score function. Their declared bounds are the intervals, so the
        membership box decides membership exactly.

    Raises
    ------
    ValueError
        If ``bounds`` does not have shape ``(n_products, 2)``, or a row is not an ordered finite
        interval.
    """
    values = np.asarray(bounds, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("bounds must have one (lower, upper) row per product")
    return tuple(AnalyticalRegion(Box(row[:1], row[1:])) for row in values)


def interval_commonality_frontier(bounds: FloatArray) -> CommonalityValidationResult:
    """Validate every commonality pattern of interval products with the midpoint rule.

    The function runs :func:`~designoptpy.sso.family.validate_component_commonality` on
    :func:`interval_regions` with :data:`FRONTIER_CHECK_BUDGET` explicit checks. The
    common-design search skips retained samples and uses :func:`midpoint_optimizer`.

    Parameters
    ----------
    bounds : FloatArray
        Finite interval bounds of shape ``(n_products, 2)``.

    Returns
    -------
    CommonalityValidationResult
        Witnessed patterns with witnesses and common bounds, certified-infeasible patterns,
        unresolved patterns, and the stop status, in level order.

    Raises
    ------
    ValueError
        If ``bounds`` is not a valid interval matrix.
    """
    return validate_component_commonality(
        interval_regions(bounds),
        common_design=CommonDesignOptions(
            check_existing_samples=False, score_optimizer=midpoint_optimizer
        ),
        evaluation_budget=FRONTIER_CHECK_BUDGET,
    )


@dataclass(frozen=True, slots=True, eq=False)
class CommonalityFrontierResult(ImmutableArrayRecord):
    """Results of the commonality-frontier lesson.

    Attributes
    ----------
    expansions : tuple[tuple[str, BoolArray, BoolArray], ...]
        Case name, input rows, and output rows of each accepted expansion case.
    mixed_cardinality_message : str
        Error message of the expansion of rows with different cardinalities.
    mixed : CommonalityValidationResult
        Frontier of the intervals ``[0, 4]``, ``[1, 3]``, and ``[3.5, 5]``.
    disjoint : CommonalityValidationResult
        Frontier of the intervals ``[0, 1]``, ``[2, 3]``, and ``[4, 5]``.
    """

    expansions: tuple[tuple[str, BoolArray, BoolArray], ...]
    mixed_cardinality_message: str
    mixed: CommonalityValidationResult
    disjoint: CommonalityValidationResult


def _rows(masks: tuple[str, ...], width: int) -> BoolArray:
    """Return text masks such as ``"1001"`` as a Boolean matrix.

    Parameters
    ----------
    masks : tuple[str, ...]
        Masks of one width, ``"1"`` for a selected entry.
    width : int
        Number of columns, also for zero masks.

    Returns
    -------
    BoolArray
        Matrix of shape ``(len(masks), width)``.
    """
    if not masks:
        return np.empty((0, width), dtype=np.bool_)
    return np.array([[digit == "1" for digit in mask] for mask in masks], dtype=np.bool_)


def _mask(pattern: BoolArray) -> str:
    """Return a pattern row as a text mask such as ``"101"``.

    Parameters
    ----------
    pattern : BoolArray
        One pattern row.

    Returns
    -------
    str
        One digit per entry, ``"1"`` for a selected entry.
    """
    return "".join("1" if selected else "0" for selected in pattern)


def _masks(rows: BoolArray) -> str:
    """Return the rows of a Boolean matrix as comma-separated text masks.

    Parameters
    ----------
    rows : BoolArray
        Matrix with one mask per row.

    Returns
    -------
    str
        The masks, or ``"no row"`` for zero rows.
    """
    return ", ".join(_mask(row) for row in rows) if rows.shape[0] else "no row"


def _check_rows(name: str, actual: BoolArray, expected: BoolArray) -> None:
    """Raise when a Boolean matrix differs from its reference in shape or order.

    Parameters
    ----------
    name : str
        Name of the checked case, for the error message.
    actual, expected : BoolArray
        Computed and reference matrices.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    RuntimeError
        If the shapes or values differ.
    """
    if actual.shape != expected.shape or not np.array_equal(actual, expected):
        raise RuntimeError(f"the {name} case must match its reference")


def _check_frontier(name: str, result: CommonalityValidationResult, expected: _Frontier) -> None:
    """Raise when a frontier differs from its hand-calculated reference.

    Witnesses and bounds are compared within an absolute ``1e-12``; patterns, counts, and the
    stop reason exactly. Patterns are compared as sets, because the result lists them in level
    order.

    Parameters
    ----------
    name : str
        Name of the interval family, for the error message.
    result : CommonalityValidationResult
        Computed frontier.
    expected : _Frontier
        Witnessed patterns with ``(witness, lower, upper)``, failed patterns, checks, and pruned
        patterns.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    RuntimeError
        If any listed value differs.
    """
    witnessed, failed, checks, pruned = expected
    found = {
        _mask(pattern): (float(design[0]), float(lower[0]), float(upper[0]))
        for pattern, design, lower, upper in zip(
            result.patterns, result.designs, result.lower_bounds, result.upper_bounds, strict=True
        )
    }
    if (
        set(found) != set(witnessed)
        or any(
            not np.allclose(found[mask], witnessed[mask], rtol=0.0, atol=1e-12)
            for mask in witnessed
        )
        or {_mask(row) for row in result.failed_patterns} != set(failed)
        or result.unresolved_patterns.shape[0] != 0
        or result.number_evaluations != checks
        or result.number_pruned != pruned
        or result.stop_reason != "completed"
    ):
        raise RuntimeError(f"the {name} frontier must match its interval reference")


def _print_frontier(result: CommonalityValidationResult, bounds: FloatArray) -> None:
    """Print the frontier table: witnessed rows first, then failed rows with the plain intersection.

    Parameters
    ----------
    result : CommonalityValidationResult
        Frontier of the interval family.
    bounds : FloatArray
        Interval bounds of shape ``(n_products, 2)``.

    Returns
    -------
    None
        No return value; the function prints with ``flush=True``.
    """
    print(f"  {'mask':<6} {'lower':>8} {'upper':>8} {'verified':>9} {'witness':>8}", flush=True)
    for pattern, design, lower, upper in zip(
        result.patterns, result.designs, result.lower_bounds, result.upper_bounds, strict=True
    ):
        print(
            f"  {_mask(pattern):<6} {lower[0]:>8g} {upper[0]:>8g} {'yes':>9} {design[0]:>8g}",
            flush=True,
        )
    for pattern in result.failed_patterns:
        # The plain intersection: the largest selected lower and the smallest selected upper.
        lower = float(np.max(bounds[pattern, 0]))
        upper = float(np.min(bounds[pattern, 1]))
        print(f"  {_mask(pattern):<6} {lower:>8g} {upper:>8g} {'no':>9} {'none':>8}", flush=True)
    print(
        f"  checks {result.number_evaluations}, pruned {result.number_pruned}, "
        f"unresolved {result.unresolved_patterns.shape[0]}, stop reason {result.stop_reason}",
        flush=True,
    )


def run(*, results_folder: str | Path | None = "RESULTS") -> CommonalityFrontierResult:
    """Show the cardinality expansion and the commonality frontier of two interval families.

    The call checks seven expansion cases and three binary-vector cases, prints them, and then
    validates the commonality patterns of two interval families with the midpoint rule. Every
    printed value is checked against its hand-calculated reference.

    Parameters
    ----------
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/product_family_commonality_frontier/<timestamp>``
        run folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output. None writes no file.

    Returns
    -------
    CommonalityFrontierResult
        The accepted expansion cases, the message of the mixed-cardinality case, and the two
        frontiers.

    Raises
    ------
    RuntimeError
        If an expansion, a binary-vector matrix, or a frontier differs from its reference. A
        correct library never raises it.

    Notes
    -----
    Expansion cases (input rows, then output rows): ``1001, 0011, 0101`` give
    ``1101, 1011, 0111``; ``1010`` gives ``1110, 1011``; the ten rows of width 5 and
    cardinality 2 give the ten rows of cardinality 3; ``1001, 1001, 0011`` give
    ``1101, 1011, 0111``; ``1111`` gives no row; no row gives no row; ``100, 110`` raises,
    because the rows have different cardinalities.

    Mixed family ``[0, 4]``, ``[1, 3]``, ``[3.5, 5]``: the pair of products 2 and 3 has the
    empty intersection ``[3.5, 3]``, so it is certified infeasible. The triple contains this
    pair, so it is pruned without a search: adding a product can only shrink an intersection.
    Disjoint family ``[0, 1]``, ``[2, 3]``, ``[4, 5]``: every pair fails, so the next level is
    empty and no triple is generated. This exact one-dimensional case does not show the
    completeness of a nonlinear search, where a search miss stays inconclusive and prunes
    nothing.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("product_family_commonality_frontier", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)

        # Part 1: the expansion step, checked against hand-calculated rows.
        cases: tuple[tuple[str, BoolArray, BoolArray], ...] = (
            ("example", _rows(("1001", "0011", "0101"), 4), _rows(("1101", "1011", "0111"), 4)),
            ("single", _rows(("1010",), 4), _rows(("1110", "1011"), 4)),
            ("full level", all_binary_vectors(5, 2), all_binary_vectors(5, 3)),
            ("duplicates", _rows(("1001", "1001", "0011"), 4), _rows(("1101", "1011", "0111"), 4)),
            ("full cardinality", _rows(("1111",), 4), _rows((), 4)),
            ("empty", _rows((), 4), _rows((), 4)),
        )
        expansions = []
        for name, rows, expected in cases:
            grown = increase_binary_cardinality(rows)
            _check_rows(name, grown, expected)
            expansions.append((name, rows, grown))
        example_input, example_output = expansions[0][1], expansions[0][2]
        proposals = int(np.sum(~example_input))
        print(f"Expansion input: {_masks(example_input)}", flush=True)
        print(f"Expansion output: {_masks(example_output)}", flush=True)
        print(
            f"{proposals} one-step proposals become {example_output.shape[0]} distinct masks.",
            flush=True,
        )
        print(
            "For example, both 1001 and 0101 produce 1101, so the expansion removes duplicates.",
            flush=True,
        )
        for name, rows, grown in expansions[1:]:
            print(f"  {name}: {_masks(rows)} -> {_masks(grown)}", flush=True)
        try:
            increase_binary_cardinality(_rows(("100", "110"), 3))
        except ValueError as error:
            message = str(error)
        else:
            raise RuntimeError("the mixed case must be rejected")
        print(f"  mixed: 100, 110 -> error: {message}", flush=True)
        _check_rows(
            "all_binary_vectors(4, 2)",
            all_binary_vectors(4, 2),
            _rows(("1100", "1010", "1001", "0110", "0101", "0011"), 4),
        )
        _check_rows("all_binary_vectors(4, 0)", all_binary_vectors(4, 0), _rows(("0000",), 4))
        _check_rows("all_binary_vectors(3, 4)", all_binary_vectors(3, 4), _rows((), 3))
        print(
            "Binary vectors: all_binary_vectors(4, 2) = "
            f"{_masks(all_binary_vectors(4, 2))}; all_binary_vectors(4, 0) = "
            f"{_masks(all_binary_vectors(4, 0))}; all_binary_vectors(3, 4) = "
            f"{_masks(all_binary_vectors(3, 4))}.",
            flush=True,
        )

        # Part 2: the frontier of two interval families with the midpoint rule.
        mixed_bounds = np.array(_MIXED_INTERVALS)
        mixed = interval_commonality_frontier(mixed_bounds)
        _check_frontier("mixed", mixed, _MIXED_FRONTIER)
        print("Mixed intervals [0, 4], [1, 3], [3.5, 5]:", flush=True)
        _print_frontier(mixed, mixed_bounds)
        print(
            "A one selects a product that must share the same component design.\n"
            "For products 2 and 3, the lower bound 3.5 exceeds the upper bound 3.0.\n"
            "Their intersection is empty, so no verified design exists.\n"
            "The three-product mask contains this failed pair and cannot restore its "
            "intersection.\n"
            "The search therefore skips that superset instead of repeating a feasibility search.",
            flush=True,
        )
        disjoint_bounds = np.array(_DISJOINT_INTERVALS)
        disjoint = interval_commonality_frontier(disjoint_bounds)
        _check_frontier("disjoint", disjoint, _DISJOINT_FRONTIER)
        print("Disjoint intervals [0, 1], [2, 3], [4, 5]:", flush=True)
        _print_frontier(disjoint, disjoint_bounds)
        print(
            "Every pair fails, so the search stops after the pair level; no triple is searched.",
            flush=True,
        )
        print(
            "Limits: an empty subset intersection proves every containing group empty. This "
            "exact one-dimensional case does not prove the completeness of a nonlinear search, "
            "where a search miss stays inconclusive.",
            flush=True,
        )
    return CommonalityFrontierResult(
        expansions=tuple(expansions),
        mixed_cardinality_message=message,
        mixed=mixed,
        disjoint=disjoint,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Show the cardinality expansion and the commonality frontier of interval products, "
            "and record the run below RESULTS in the current folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    arguments = parser.parse_args()
    # The library adds no log handlers. Display its INFO records, if any, while the run works.
    logging.basicConfig(level=logging.INFO)
    run(results_folder=None if arguments.no_save else "RESULTS")
