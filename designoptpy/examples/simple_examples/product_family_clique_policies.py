# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare the four clique search policies on product families with a known minimum.

Problem: clique grouping covers the products of a family with groups that share one verified
component design. Its four policies (``"auto"``, ``"repeat-search"``, ``"depth-level"``, and
``"pure-backtracking"``) test different subsets. This lesson shows how many searches each policy
needs and whether it reaches the smallest possible number of groups.

Assumptions: each product has a one-dimensional region on ``[0, 1]`` that accepts only a few known
points, the sites. The regions retain these sites as inside samples. The common-design search
checks only the retained samples and runs no numerical solver, so every witness is a site. This
finite witness pool makes every count deterministic and gives an exact reference: the smallest
number of sites that cover every product (:func:`exact_minimum_groups`).

Steps for each of five constructed families (:data:`CLIQUE_POLICY_CASES`) and each policy:

1. Build the site regions (:func:`site_regions`) and the exact minimum group count.
2. Run :func:`~designoptpy.sso.family.clique_compatible_groups` with the policy and the evaluation
   budget, and measure its wall-clock time.
3. Check that each assigned product contains the witness of its group, and that the result reports
   the requested policy unchanged.
4. Keep one :class:`CliquePolicyRecord` with the group count, the counters, and the time.

A call of :func:`run`, and also direct execution, prints one table row per record, one summary
line per family, and the limits of the comparison. It records the console output in a new
``RESULTS/product_family_clique_policies/<timestamp>`` folder below the current folder, with the
records in ``clique-policy-evidence.csv``. ``results_folder=None``, or the script option
``--no-save``, writes no file. The lesson draws no figure. A default run takes a few seconds; most
of it is the 31-product family.

Arrays, site columns, and assignment group labels are zero-based, as the library returns them.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Final

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.core.validation import validate_integer
from designoptpy.sso import AnalyticalRegion, RegionDefinition
from designoptpy.sso.family import (
    CliqueSearchOptions,
    CliqueSelectionMethod,
    CommonDesignOptions,
    clique_compatible_groups,
)

#: Policy names in the comparison order. ``"auto"`` selects one of the other three by size.
CLIQUE_POLICY_METHODS: Final[tuple[str, ...]] = (
    "auto",
    "repeat-search",
    "depth-level",
    "pure-backtracking",
)

# Header of clique-policy-evidence.csv: the record fields in record order.
_CSV_HEADER: Final = (
    "case,variants,requested_method,selected_method,groups,exact_minimum_groups,feasible,"
    "subset_results,common_design_searches,cache_hits,search_misses,complete,"
    "assigned_products,elapsed_seconds"
)

_SITE_MESSAGE: Final = "every product must accept at least one site"
_BUDGET_MESSAGE: Final = "evaluation_budget must be a nonnegative integer or None"


def _read_only(rows: list[list[bool]]) -> BoolArray:
    """Return ``rows`` as a read-only Boolean matrix.

    Parameters
    ----------
    rows : list[list[bool]]
        One row per product and one column per site.

    Returns
    -------
    BoolArray
        Matrix of shape ``(n_products, n_sites)`` that rejects writes, so a module constant
        cannot change.
    """
    matrix = np.array(rows, dtype=bool)
    matrix.setflags(write=False)
    return matrix


def _mask_rows(masks: Sequence[int], number_sites: int) -> list[list[bool]]:
    """Return the Boolean rows of bit masks: bit ``j`` (value ``2**j``) selects site ``j``.

    Parameters
    ----------
    masks : Sequence[int]
        Nonnegative integer masks, one per product.
    number_sites : int
        Number of sites (columns).

    Returns
    -------
    list[list[bool]]
        One row per mask.
    """
    return [[bool(mask >> site & 1) for site in range(number_sites)] for mask in masks]


#: The five families of the comparison, as ``(name, allowed)`` pairs. ``allowed[v, j]`` is true
#: when product ``v`` accepts site ``j``.
#:
#: - ``"shared-small"``: 4 products share one site.
#: - ``"separated-medium"``: 9 products, product ``v`` accepts site ``v mod 3`` only.
#: - ``"overlap-medium"``: 9 products, each accepts two or three of 4 sites (bit masks
#:   ``3, 5, 6, 9, 10, 12, 7, 11, 13``).
#: - ``"pairwise-without-joint"``: 6 products; every pair of the first three shares a site, but no
#:   site is shared by all three. The last three repeat the first three.
#: - ``"shared-large"``: 31 products share one site.
CLIQUE_POLICY_CASES: Final[tuple[tuple[str, BoolArray], ...]] = (
    ("shared-small", _read_only([[True]] * 4)),
    (
        "separated-medium",
        _read_only([[variant % 3 == site for site in range(3)] for variant in range(9)]),
    ),
    ("overlap-medium", _read_only(_mask_rows((3, 5, 6, 9, 10, 12, 7, 11, 13), 4))),
    (
        "pairwise-without-joint",
        _read_only([[True, True, False], [True, False, True], [False, True, True]] * 2),
    ),
    ("shared-large", _read_only([[True]] * 31)),
)


@dataclass(frozen=True, slots=True)
class CliquePolicyRecord:
    """Result of one clique policy on one constructed family.

    Attributes
    ----------
    case : str
        Family name, one of the names of :data:`CLIQUE_POLICY_CASES` for the default run.
    variants : int
        Number of products.
    requested_method, selected_method : str
        Requested policy name and the policy that ran. ``"auto"`` selects ``"repeat-search"``
        through 8 products, ``"depth-level"`` through 30, and ``"pure-backtracking"`` above.
    groups : int
        Number of verified groups (``number_component_variants``).
    exact_minimum_groups : int
        Smallest possible group count of the family (:func:`exact_minimum_groups`).
    feasible : bool
        Whether every assigned product contains the witness of its group. True when no product is
        assigned.
    subset_results : int
        Conclusive subset answers stored in the call (``cache_entries``).
    common_design_searches : int
        Actual common-design searches of the call.
    cache_hits : int
        Answers reused within the call.
    search_misses : int
        Actual searches that ended with neither a witness nor a proof of infeasibility.
    complete : bool
        Whether every product has a verified group.
    assigned_products : int
        Number of products with a verified group.
    elapsed_seconds : float
        Wall-clock seconds of the grouping call, nonnegative.
    """

    case: str
    variants: int
    requested_method: str
    selected_method: str
    groups: int
    exact_minimum_groups: int
    feasible: bool
    subset_results: int
    common_design_searches: int
    cache_hits: int
    search_misses: int
    complete: bool
    assigned_products: int
    elapsed_seconds: float


def _checked_allowed(allowed: BoolArray) -> BoolArray:
    """Return ``allowed`` as a Boolean matrix after the input rule of the site families.

    Parameters
    ----------
    allowed : BoolArray
        Boolean matrix with one row per product and one column per site.

    Returns
    -------
    BoolArray
        The same values as a NumPy Boolean array of shape ``(n_products, n_sites)``.

    Raises
    ------
    TypeError
        If ``allowed`` is not a Boolean array.
    ValueError
        If ``allowed`` is not two-dimensional, or has no row, no column, or a row without a site.
        Each case has the one message of the input rule, ``"every product must accept at least
        one site"``, so both helpers and DesignOptRs report the same text.
    """
    matrix = np.asarray(allowed)
    if matrix.dtype != np.bool_:
        raise TypeError("allowed must be a Boolean matrix")
    if matrix.ndim != 2:
        raise ValueError(_SITE_MESSAGE)
    if matrix.size == 0 or not bool(np.all(np.any(matrix, axis=1))):
        raise ValueError(_SITE_MESSAGE)
    return matrix


def _site_score(samples: FloatArray, centers: FloatArray) -> FloatArray:
    """Return the distance of each sample to its nearest accepted site, less ``1e-8``.

    Parameters
    ----------
    samples : FloatArray
        Finite design matrix of shape ``(n_samples, 1)``.
    centers : FloatArray
        Accepted site coordinates of one product, shape ``(n_accepted,)``, at least one site.

    Returns
    -------
    FloatArray
        One score per row. A score at or below zero is inside, so a design is inside exactly
        within ``1e-8`` of an accepted site.
    """
    return np.min(np.abs(samples - centers[None, :]), axis=1) - 1e-8


def site_regions(allowed: BoolArray) -> tuple[AnalyticalRegion, ...]:
    """Return one site region per product of a family.

    With ``m`` sites, site ``j`` lies at ``0.1 + 0.8 * j / (m - 1)`` (``numpy.linspace(0.1, 0.9,
    m)``; one site lies at ``0.1``). Product ``v`` gets declared and sampling bounds ``[0, 1]``,
    the score of :func:`_site_score` with its accepted sites as centers, and all ``m`` sites as
    retained samples with the inside labels ``allowed[v, :]``.

    Parameters
    ----------
    allowed : BoolArray
        Boolean matrix of shape ``(n_products, n_sites)``; ``allowed[v, j]`` is true when product
        ``v`` accepts site ``j``. At least one row and one column, and at least one true entry
        per row.

    Returns
    -------
    tuple[AnalyticalRegion, ...]
        One region per row, in row order.

    Raises
    ------
    TypeError
        If ``allowed`` is not a Boolean array.
    ValueError
        If ``allowed`` is not two-dimensional, or a product accepts no site (also for an empty
        matrix). Each case has the message ``"every product must accept at least one site"``.

    Notes
    -----
    The centers travel in ``score_parameters``, so each region keeps its own centers. A closure
    defined in a loop would bind the loop variable late and give every region the last centers.
    Two different sites are at least ``0.8 / (m - 1)`` apart, so the retained labels equal the
    score classification of the sites.
    """
    matrix = _checked_allowed(allowed)
    sites = np.linspace(0.1, 0.9, matrix.shape[1])
    return tuple(
        AnalyticalRegion(
            Box(np.array([0.0]), np.array([1.0])),
            score_function=_site_score,
            score_parameters=(sites[row],),
            sampling_bounds=Box(np.array([0.0]), np.array([1.0])),
            definition=RegionDefinition(sites[:, None], row),
        )
        for row in matrix
    )


def exact_minimum_groups(allowed: BoolArray) -> int:
    """Return the smallest number of sites whose selected rows cover every product.

    The function tests the site subsets by increasing size, ``2**m - 1`` subsets at most for ``m``
    sites, and returns the size of the first subset ``S`` with ``any(allowed[v, S])`` for every
    product ``v``.

    Parameters
    ----------
    allowed : BoolArray
        Boolean matrix of shape ``(n_products, n_sites)`` with the rule of :func:`site_regions`.
        The enumeration is exponential in ``n_sites``; the lesson families have at most 4 sites.

    Returns
    -------
    int
        Exact minimum group count, in ``[1, n_sites]``.

    Raises
    ------
    TypeError
        If ``allowed`` is not a Boolean array.
    ValueError
        If ``allowed`` is not two-dimensional, or a product accepts no site (also for an empty
        matrix). Each case has the message ``"every product must accept at least one site"``.

    Notes
    -----
    This is the minimum set cover of the products by sites. Every group of a site family shares
    one site, because the witnesses are sites. One chosen site per group therefore covers every
    product, and the products of one site form a valid group. So the set-cover minimum is the
    exact minimum group count of these families.
    """
    matrix = _checked_allowed(allowed)
    number_sites = int(matrix.shape[1])
    for size in range(1, number_sites + 1):
        for chosen in combinations(range(number_sites), size):
            if bool(np.all(np.any(matrix[:, list(chosen)], axis=1))):
                return size
    # Not reached: every row selects a site, so the subset of all sites covers every product.
    return number_sites


def compare_clique_policies(
    cases: Sequence[tuple[str, BoolArray]] = CLIQUE_POLICY_CASES,
    *,
    methods: Sequence[str] = CLIQUE_POLICY_METHODS,
    evaluation_budget: int | None = 10_000,
) -> tuple[CliquePolicyRecord, ...]:
    """Run each clique policy on each site family and return one checked record per run.

    For each case and each method, in the given orders, the function builds the site regions,
    runs :func:`~designoptpy.sso.family.clique_compatible_groups` with retained samples only
    (``check_score_optimization=False``, ``stop_when_existing_feasible=True``), times the call
    with :func:`time.perf_counter`, and checks the result.

    Parameters
    ----------
    cases : Sequence[tuple[str, BoolArray]], default=CLIQUE_POLICY_CASES
        Family names and allowed matrices (rule of :func:`site_regions`).
    methods : Sequence[str], default=CLIQUE_POLICY_METHODS, keyword-only
        Policy names: ``"auto"``, ``"repeat-search"``, ``"depth-level"``, or
        ``"pure-backtracking"``.
    evaluation_budget : int | None, default=10000, keyword-only
        Maximum number of new common-design searches of each grouping call, or ``None`` for no
        limit. A budget stop happens only before a new search.

    Returns
    -------
    tuple[CliquePolicyRecord, ...]
        ``len(cases) * len(methods)`` records, case-major.

    Raises
    ------
    TypeError, ValueError
        If an allowed matrix breaks the rule of :func:`site_regions`, or a method name or the
        budget is invalid (raised by ``CliqueSelectionMethod`` or ``CliqueSearchOptions``).
    RuntimeError
        If an assigned product does not contain its group witness, or the result reports another
        requested method. A correct library never raises it.

    Notes
    -----
    A pair of products without a common site is a search miss, not a certified infeasibility:
    their common bounds are ``[0, 1]``, and the linear-program test does not apply to analytical
    regions. A partial result after a budget stop makes no claim about its unassigned products.
    """
    common_design = CommonDesignOptions(
        check_score_optimization=False, stop_when_existing_feasible=True
    )
    records = []
    for name, allowed in cases:
        regions = site_regions(allowed)
        minimum = exact_minimum_groups(allowed)
        for method in methods:
            options = CliqueSearchOptions(
                method=CliqueSelectionMethod(method), evaluation_budget=evaluation_budget
            )
            started = time.perf_counter()
            result = clique_compatible_groups(regions, common_design=common_design, options=options)
            elapsed = time.perf_counter() - started
            diagnostics = result.diagnostics
            assert result.variant_indices is not None
            feasible = all(
                bool(
                    regions[variant]
                    .classify(result.designs[result.assignment.groups[entry]][None, :])
                    .is_inside[0]
                )
                for entry, variant in enumerate(result.variant_indices)
            )
            if not feasible:
                raise RuntimeError("every assigned group must keep a verified common design")
            if diagnostics.requested_method != method:
                raise RuntimeError("the requested clique method must be reported unchanged")
            selected = diagnostics.selected_method
            groups = diagnostics.number_component_variants
            if selected is None or groups is None:
                raise RuntimeError("a grouping of a nonempty family must report its method")
            records.append(
                CliquePolicyRecord(
                    case=name,
                    variants=len(regions),
                    requested_method=method,
                    selected_method=selected,
                    groups=groups,
                    exact_minimum_groups=minimum,
                    feasible=feasible,
                    subset_results=diagnostics.cache_entries,
                    common_design_searches=result.common_design_searches,
                    cache_hits=diagnostics.cache_hits,
                    search_misses=diagnostics.search_misses,
                    complete=result.complete,
                    assigned_products=len(result.variant_indices),
                    elapsed_seconds=elapsed,
                )
            )
    return tuple(records)


def write_clique_policy_csv(records: Sequence[CliquePolicyRecord], path: Path) -> None:
    """Write the records as the shared clique-policy evidence file.

    The file has a header line with the field names of :class:`CliquePolicyRecord`, in field
    order, and one row per record, in record order. Integers are decimal, Booleans are ``true``
    or ``false``, ``elapsed_seconds`` has six decimals (``%.6f``), and names are unquoted. Lines
    end with ``\\n``. The text is UTF-8 without a byte-order mark.

    Parameters
    ----------
    records : Sequence[CliquePolicyRecord]
        Records to write; an empty sequence writes the header only.
    path : Path
        File to create or replace. Its folder must exist.

    Returns
    -------
    None
        No return value; the function writes ``path``.

    Notes
    -----
    DesignOptRs writes the same text, so a file of either implementation reads the same way.
    ``str(True)`` would give ``True``, so the Booleans are spelled explicitly.
    """
    lines = [_CSV_HEADER]
    for record in records:
        lines.append(
            ",".join(
                (
                    record.case,
                    str(record.variants),
                    record.requested_method,
                    record.selected_method,
                    str(record.groups),
                    str(record.exact_minimum_groups),
                    "true" if record.feasible else "false",
                    str(record.subset_results),
                    str(record.common_design_searches),
                    str(record.cache_hits),
                    str(record.search_misses),
                    "true" if record.complete else "false",
                    str(record.assigned_products),
                    f"{record.elapsed_seconds:.6f}",
                )
            )
        )
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines) + "\n")


def _summary_line(case: str, records: Sequence[CliquePolicyRecord]) -> str:
    """Return the summary line of one family: searches per policy and the group-count check.

    Parameters
    ----------
    case : str
        Family name.
    records : Sequence[CliquePolicyRecord]
        Records of this family, in policy order; at least one.

    Returns
    -------
    str
        For example ``"overlap-medium: searches auto 46, ...; above the minimum of 3:
        pure-backtracking (4 groups)"``. A complete record is compared with the exact minimum.
        An incomplete record (budget stop) is listed after ``"incomplete:"`` instead.
    """
    minimum = records[0].exact_minimum_groups
    searches = ", ".join(
        f"{record.requested_method} {record.common_design_searches}" for record in records
    )
    parts = [f"{case}: searches {searches}"]
    complete = [record for record in records if record.complete]
    incomplete = [record.requested_method for record in records if not record.complete]
    above = [
        f"{record.requested_method} ({record.groups} groups)"
        for record in complete
        if record.groups > minimum
    ]
    if above:
        parts.append(f"above the minimum of {minimum}: " + ", ".join(above))
    elif complete:
        qualifier = "complete policy" if incomplete else "policy"
        parts.append(f"every {qualifier} reaches the minimum of {minimum}")
    if incomplete:
        parts.append("incomplete: " + ", ".join(incomplete))
    return "; ".join(parts)


def run(
    *,
    evaluation_budget: int | None = 10_000,
    results_folder: str | Path | None = "RESULTS",
) -> tuple[CliquePolicyRecord, ...]:
    """Compare the four clique policies on the five site families, print, and save the records.

    The call runs :func:`compare_clique_policies` with the default cases and methods. It prints
    one table row per record, one summary line per family, and the limits of the comparison.
    A saved run also writes ``clique-policy-evidence.csv`` (:func:`write_clique_policy_csv`) and
    prints its path.

    Parameters
    ----------
    evaluation_budget : int | None, default=10000
        Maximum number of new common-design searches of each grouping call, or ``None`` for no
        limit. The default never stops a call of the five families. ``0`` stops every call
        before its first search, so no product is assigned.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/product_family_clique_policies/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output, and the CSV file. None writes no
        file.

    Returns
    -------
    tuple[CliquePolicyRecord, ...]
        Twenty records: five families times four policies, family-major.

    Raises
    ------
    TypeError
        If ``evaluation_budget`` is neither an integer nor None (also a Boolean), before the run
        folder exists.
    ValueError
        If ``evaluation_budget`` is negative, before the run folder exists.
    RuntimeError
        If a reference check of :func:`compare_clique_policies` fails.

    Notes
    -----
    Expected default result: every policy reaches the exact minimum, except pure backtracking on
    ``"overlap-medium"`` (4 groups instead of 3) and on ``"pairwise-without-joint"`` (3 instead
    of 2). On ``"separated-medium"`` the policies need 463 (repeat search), 66 (depth-level), and
    48 (pure backtracking) searches. A thorough policy tests more subsets; a restricted one saves
    searches but can commit a group that blocks a smaller cover.
    """
    if evaluation_budget is not None:
        try:
            budget = validate_integer(evaluation_budget, "evaluation_budget")
        except TypeError as error:
            raise TypeError(_BUDGET_MESSAGE) from error
        if budget < 0:
            raise ValueError(_BUDGET_MESSAGE)
        evaluation_budget = budget
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("product_family_clique_policies", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        records = compare_clique_policies(evaluation_budget=evaluation_budget)
        print(
            f"{'case':<23} {'n':>3} {'requested':<18} {'selected':<18} {'groups':>6} "
            f"{'minimum':>7} {'feasible':>8} {'subsets':>7} {'searches':>8} {'hits':>4} "
            f"{'misses':>6} {'complete':>8} {'assigned':>8} {'seconds':>8}",
            flush=True,
        )
        for record in records:
            print(
                f"{record.case:<23} {record.variants:>3} {record.requested_method:<18} "
                f"{record.selected_method:<18} {record.groups:>6} "
                f"{record.exact_minimum_groups:>7} {record.feasible!s:>8} "
                f"{record.subset_results:>7} {record.common_design_searches:>8} "
                f"{record.cache_hits:>4} {record.search_misses:>6} {record.complete!s:>8} "
                f"{record.assigned_products:>8} {record.elapsed_seconds:>8.3f}",
                flush=True,
            )
        print(flush=True)
        for name, _allowed in CLIQUE_POLICY_CASES:
            case_records = [record for record in records if record.case == name]
            print(_summary_line(name, case_records), flush=True)
        print(flush=True)
        print(
            "Limits: the finite site pools make every count deterministic.\n"
            "The counts explain policy differences. They do not calibrate the 8 and 30 product "
            "thresholds of the automatic policy or engineering workloads.\n"
            "Every policy commits each group before it groups the rest, so no policy proves a "
            "minimum group count.\n"
            "Elapsed times include setup effects and are not compared against limits.",
            flush=True,
        )
        if archive is not None:
            assert archive.path is not None
            path = archive.path / "clique-policy-evidence.csv"
            write_clique_policy_csv(records, path)
            print(f"Saved the records in {path}", flush=True)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare the four clique search policies on five site families and record the run "
            "below RESULTS in the current folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    arguments = parser.parse_args()
    # The library adds no log handlers. Display its INFO records, if any, while the run works.
    logging.basicConfig(level=logging.INFO)
    run(results_folder=None if arguments.no_save else "RESULTS")
