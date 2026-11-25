# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that the pruned assignment search returns exactly the assignments of an exhaustive filter.

Problem: a product-family assignment gives each product a group label; the products of one group
share one component design. When only some product groups can share a design (the allowed
patterns), an assignment is usable only when each of its groups equals an allowed pattern
exactly. The library finds these assignments with a pruned depth-first search
(:func:`~designoptpy.sso.family.restricted_assignment_schemes`). This lesson checks it against
an exhaustive filter (:func:`exhaustive_allowed_assignments`) on random allowed sets.

Assumptions: the allowed patterns are drawn at random from all nonempty product subsets. The
exhaustive filter examines every set partition of the products: ``B(n)`` partitions for ``n``
products, the Bell number. This is feasible only for a few products.

Steps for ``n = 2 .. maximum_variants`` and ``trials`` random trials of each ``n``:

1. Take all ``2**n - 1`` nonempty patterns of ``n`` products, in the library order.
2. Keep each pattern with probability 0.3: draw one uniform number per pattern from the lesson
   generator and keep the pattern when the number is below 0.3. When nothing is kept, keep the
   first pattern (the all-product pattern).
3. Run the restricted search (``"by-groups"`` order, no budget).
4. Filter every partition of the products by the allowed patterns.
5. Compare the two sets of assignments. A difference is an error of the lesson.

Then one enumeration call handles two independent component types together.

A call of :func:`run`, and also direct execution, prints one line per trial, the two-component
result, and the limits of the check. It records the console output in a new
``RESULTS/product_family_restricted_assignments/<timestamp>`` folder below the current folder.
``results_folder=None``, or the script option ``--no-save``, writes no file. The lesson draws no
figure.

Printed product numbers are one-based ("product 2"). Arrays, pattern masks, and assignment
group labels are zero-based, as the library returns them; mask ``110`` selects products 1 and 2.
"""

from __future__ import annotations

import argparse
import logging
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from designoptpy.core.arrays import BoolArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive
from designoptpy.core.validation import validate_integer
from designoptpy.sso.family import (
    AssignmentScheme,
    all_assignment_schemes,
    all_commonality_patterns,
    bell_number,
    restricted_assignment_schemes,
)

# Probability with which a trial keeps each nonempty pattern.
_KEEP_PROBABILITY: Final = 0.3

_VARIANTS_MESSAGE: Final = "maximum_variants must be an integer from 2 through 6"
_TRIALS_MESSAGE: Final = "trials must be a positive integer"


@dataclass(frozen=True, slots=True, eq=False)
class RestrictedAssignmentRecord(ImmutableArrayRecord):
    """Result of one random trial.

    Attributes
    ----------
    variants : int
        Number of products ``n``.
    trial : int
        One-based trial number for this ``n``.
    allowed : BoolArray
        Allowed patterns of the trial, shape ``(n_allowed, n)``.
    assignments : tuple[AssignmentScheme, ...]
        Assignments of the restricted search, in ``"by-groups"`` order.
    visited_states : int
        Partial assignments that the restricted search entered.
    bell_number : int
        ``B(n)``: the partitions that the exhaustive filter examines.
    equivalent : bool
        Whether the restricted and the exhaustive assignment sets are equal. Always true in a
        completed run, because a difference raises.
    """

    variants: int
    trial: int
    allowed: BoolArray
    assignments: tuple[AssignmentScheme, ...]
    visited_states: int
    bell_number: int
    equivalent: bool


@dataclass(frozen=True, slots=True)
class RestrictedAssignmentCheck:
    """Results of the restricted-assignment lesson.

    Attributes
    ----------
    records : tuple[RestrictedAssignmentRecord, ...]
        One record per trial, ordered by ``n`` and then by trial.
    component_assignments : tuple[tuple[AssignmentScheme, ...], ...]
        Assignments of the two component types of the joint enumeration, in component order.
    """

    records: tuple[RestrictedAssignmentRecord, ...]
    component_assignments: tuple[tuple[AssignmentScheme, ...], ...]


def exhaustive_allowed_assignments(
    n_variants: int, allowed: BoolArray
) -> tuple[AssignmentScheme, ...]:
    """Return every partition of the products whose groups all equal allowed rows exactly.

    The function enumerates all ``B(n_variants)`` partitions with
    :func:`~designoptpy.sso.family.all_assignment_schemes` (``"by-groups"`` order) and keeps a
    partition when the membership mask of each of its groups is a row of ``allowed``.

    Parameters
    ----------
    n_variants : int
        Number of products, at least 1. The work grows with the Bell number ``B(n_variants)``.
    allowed : BoolArray
        Allowed patterns, shape ``(n_allowed, n_variants)``. Zero rows allow no partition.

    Returns
    -------
    tuple[AssignmentScheme, ...]
        The kept partitions, in ``"by-groups"`` order.

    Raises
    ------
    ValueError
        If ``allowed`` is not a two-dimensional matrix with ``n_variants`` columns.

    Notes
    -----
    This filter is the definition of an allowed assignment. It needs no pruning argument, so it
    is an independent reference for the pruned search.
    """
    rows = np.asarray(allowed, dtype=np.bool_)
    if rows.ndim != 2 or rows.shape[1] != n_variants:
        raise ValueError("allowed must have one column per product")
    masks = {tuple(bool(value) for value in row) for row in rows}
    kept = []
    for scheme in all_assignment_schemes(n_variants):
        groups = np.asarray(scheme.groups)
        if all(
            tuple(bool(value) for value in groups == label) in masks
            for label in range(scheme.number_of_groups)
        ):
            kept.append(scheme)
    return tuple(kept)


def _mask(pattern: BoolArray) -> str:
    """Return a pattern row as a text mask such as ``"110"``.

    Parameters
    ----------
    pattern : BoolArray
        One pattern row; entry ``i`` selects product ``i + 1``.

    Returns
    -------
    str
        One digit per product, ``"1"`` for a selected product.
    """
    return "".join("1" if selected else "0" for selected in pattern)


def _labels(schemes: tuple[AssignmentScheme, ...]) -> str:
    """Return the group labels of several assignments as text.

    Parameters
    ----------
    schemes : tuple[AssignmentScheme, ...]
        Assignments to list.

    Returns
    -------
    str
        The label tuples separated by commas, or ``"none"`` for no assignment.
    """
    return ", ".join(str(scheme.groups) for scheme in schemes) if schemes else "none"


def run(
    *,
    maximum_variants: int = 4,
    trials: int = 3,
    rng: np.random.Generator | int | None = 4,
    results_folder: str | Path | None = "RESULTS",
) -> RestrictedAssignmentCheck:
    """Compare the restricted assignment search with an exhaustive filter on random allowed sets.

    The call runs ``trials`` random trials for each product count from 2 through
    ``maximum_variants``, prints one line per trial, and then enumerates two independent
    component types with one call.

    Parameters
    ----------
    maximum_variants : int, default=4
        Largest number of products, an integer from 2 through 6. The exhaustive filter examines
        ``B(6) = 203`` partitions at most.
    trials : int, default=3
        Positive number of random trials per product count.
    rng : numpy.random.Generator, int, or None, default=4
        Source of the lesson generator, converted once with ``numpy.random.default_rng``: a
        Generator advances directly, an integer seed gives repeatable draws, and None takes
        fresh operating-system entropy.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/product_family_restricted_assignments/<timestamp>``
        run folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output. None writes no file.

    Returns
    -------
    RestrictedAssignmentCheck
        One record per trial and the assignments of the two component types.

    Raises
    ------
    TypeError
        If ``maximum_variants`` or ``trials`` is not an integer (also a Boolean), or ``rng``
        is not a valid generator source, before the run folder exists.
    ValueError
        If ``maximum_variants`` lies outside ``[2, 6]`` or ``trials`` is below 1, before the
        run folder exists.
    RuntimeError
        If the restricted and the exhaustive assignments differ in a trial. A correct library
        never raises it.

    Notes
    -----
    The pruned search extends a partial assignment only while each of its groups can still grow
    into an allowed pattern. It visits far fewer states than the ``B(n)`` partitions of the
    exhaustive filter when few patterns are allowed. Small random cases do not prove
    correctness for every family; they test the pruning rule on cases that a reader can check.

    The joint enumeration has two component types: allowed rows ``110`` and ``011`` for three
    products, and ``10``, ``01``, and ``11`` for two products. The first type has no
    assignment, because its two allowed groups overlap in product 2 and no partition uses only
    them. The second type has ``(0, 0)`` and ``(0, 1)``.
    """
    maximum = validate_integer(maximum_variants, "maximum_variants")
    if not 2 <= maximum <= 6:
        raise ValueError(_VARIANTS_MESSAGE)
    trial_count = validate_integer(trials, "trials")
    if trial_count < 1:
        raise ValueError(_TRIALS_MESSAGE)
    generator = np.random.default_rng(rng)
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(
            "product_family_restricted_assignments", results_folder=Path(results_folder)
        )
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        records = []
        for n_variants in range(2, maximum + 1):
            patterns = all_commonality_patterns(n_variants)
            partitions = bell_number(n_variants)
            for trial in range(1, trial_count + 1):
                # Step 2: keep each pattern with probability 0.3, at least the first one.
                keep = np.less(generator.random(patterns.shape[0]), _KEEP_PROBABILITY)
                if not np.any(keep):
                    keep[0] = True
                allowed = patterns[keep]
                # Steps 3 to 5: the pruned search, the exhaustive filter, and their comparison.
                restricted = restricted_assignment_schemes(allowed)
                exhaustive = exhaustive_allowed_assignments(n_variants, allowed)
                equivalent = {scheme.groups for scheme in restricted.schemes} == {
                    scheme.groups for scheme in exhaustive
                }
                if not equivalent:
                    raise RuntimeError(
                        "restricted and exhaustive assignments differ for "
                        f"n={n_variants}, trial {trial}"
                    )
                count = len(restricted.schemes)
                rows = allowed.shape[0]
                print(
                    f"n={n_variants} trial {trial}: "
                    f"{rows} allowed pattern{'' if rows == 1 else 's'}, "
                    f"{count} assignment{'' if count == 1 else 's'}, "
                    f"{restricted.visited_states} search states for B({n_variants})="
                    f"{partitions} partitions, equal: {equivalent}",
                    flush=True,
                )
                records.append(
                    RestrictedAssignmentRecord(
                        variants=n_variants,
                        trial=trial,
                        allowed=allowed,
                        assignments=restricted.schemes,
                        visited_states=restricted.visited_states,
                        bell_number=partitions,
                        equivalent=equivalent,
                    )
                )

        # Two independent component types in one enumeration call.
        first = np.array([[True, True, False], [False, True, True]])
        second = np.array([[True, False], [False, True], [True, True]])
        joint = restricted_assignment_schemes([first, second])
        component_assignments = joint.schemes.schemes_by_component
        print(
            f"Component type 1 (three products, allowed {_mask(first[0])} and "
            f"{_mask(first[1])}): {_labels(component_assignments[0])}. Its two allowed groups "
            "overlap in product 2, so no partition uses only them.",
            flush=True,
        )
        print(
            f"Component type 2 (two products, allowed {', '.join(_mask(row) for row in second)}): "
            f"{_labels(component_assignments[1])}.",
            flush=True,
        )
        print(
            "Limits: small random cases do not prove correctness for every family. The "
            "exhaustive filter grows with the Bell number, so it is a reference only for few "
            "products.",
            flush=True,
        )
    return RestrictedAssignmentCheck(
        records=tuple(records), component_assignments=component_assignments
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Check the restricted assignment search against an exhaustive filter and record "
            "the run below RESULTS in the current folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    arguments = parser.parse_args()
    # The library adds no log handlers. Display its INFO records, if any, while the run works.
    logging.basicConfig(level=logging.INFO)
    run(results_folder=None if arguments.no_save else "RESULTS")
