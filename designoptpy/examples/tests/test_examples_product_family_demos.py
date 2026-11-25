# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the product-family lessons against their exact references and invariants.

The lessons construct their data, so most expected values follow from hand calculations: exact
set-cover minima, box intersections, interval bounds, and lower-corner costs. Results that depend
on a numerical solver are checked by invariants instead: every reported design is verified inside
its regions, and every cost is recomputed.

Every call opts out of the default outputs explicitly: ``results_folder=None`` or a temporary
folder, and ``show_figures=False``. The autouse fixture of ``conftest.py`` closes kept figures.
"""

from __future__ import annotations

from pathlib import Path

from examples.simple_examples.product_family_clique_policies import (
    CLIQUE_POLICY_CASES,
    CliquePolicyRecord,
    compare_clique_policies,
    exact_minimum_groups,
    write_clique_policy_csv,
)

_CLIQUE_CASES = dict(CLIQUE_POLICY_CASES)


def test_clique_policy_comparison_reproduces_reference_counts() -> None:
    """Every policy gives the reference group counts and counters on two site families.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The site regions accept only their sites, and the search checks only retained samples, so
    every count is deterministic. ``separated-medium`` (9 products, one of 3 sites each) needs 3
    groups; ``pairwise-without-joint`` (6 products, every pair of the first three shares a site,
    no site is shared by all three) needs 2. Pure backtracking commits its first clique around
    a fixed seed and needs one group more on the second family. The tuples are (selected
    method, groups, subset results, searches, cache hits, search misses).

    Regression: a policy, a counter, or the exact reference changes.
    """
    expected = {
        ("separated-medium", "auto"): ("depth-level", 3, 12, 66, 0, 54),
        ("separated-medium", "repeat-search"): ("repeat-search", 3, 12, 463, 0, 451),
        ("separated-medium", "depth-level"): ("depth-level", 3, 12, 66, 0, 54),
        ("separated-medium", "pure-backtracking"): ("pure-backtracking", 3, 12, 48, 0, 36),
        ("pairwise-without-joint", "auto"): ("repeat-search", 2, 16, 26, 1, 10),
        ("pairwise-without-joint", "repeat-search"): ("repeat-search", 2, 16, 26, 1, 10),
        ("pairwise-without-joint", "depth-level"): ("depth-level", 2, 17, 24, 0, 7),
        ("pairwise-without-joint", "pure-backtracking"): ("pure-backtracking", 3, 15, 21, 3, 6),
    }
    cases = [(name, _CLIQUE_CASES[name]) for name in ("separated-medium", "pairwise-without-joint")]
    records = compare_clique_policies(cases)
    assert [(record.case, record.requested_method) for record in records] == list(expected)
    for record in records:
        assert (
            record.selected_method,
            record.groups,
            record.subset_results,
            record.common_design_searches,
            record.cache_hits,
            record.search_misses,
        ) == expected[record.case, record.requested_method]
        assert record.exact_minimum_groups == (3 if record.case == "separated-medium" else 2)
        assert record.feasible and record.complete
        assert record.assigned_products == record.variants
    assert [exact_minimum_groups(allowed) for _, allowed in CLIQUE_POLICY_CASES] == [1, 3, 3, 2, 1]


def test_clique_policy_budget_stop_keeps_only_verified_groups() -> None:
    """A budget stop of pure backtracking keeps its one verified group and claims nothing more.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    On ``separated-medium``, the 36 pair searches come first. The first clique, products 0, 3,
    and 6 (site 0), is verified within 45 searches; the budget then stops the search before a
    new search, so six products stay unassigned.

    Regression: a budget stop claims coverage or loses the verified group.
    """
    (record,) = compare_clique_policies(
        [("separated-medium", _CLIQUE_CASES["separated-medium"])],
        methods=("pure-backtracking",),
        evaluation_budget=45,
    )
    assert not record.complete
    assert record.assigned_products == 3
    assert record.groups == 1
    assert record.feasible
    assert record.common_design_searches == 45


def test_clique_policy_csv_has_the_shared_header_and_one_row_per_record(tmp_path: Path) -> None:
    """The evidence file has the shared header, lowercase Booleans, and six-decimal seconds.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary folder that receives the file.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    DesignOptRs writes the same file, so its format is a shared contract. The full lesson run
    takes several seconds, so the test writes two hand-made records directly.

    Regression: the shared file format drifts.
    """
    first = CliquePolicyRecord(
        case="shared-small",
        variants=4,
        requested_method="auto",
        selected_method="repeat-search",
        groups=1,
        exact_minimum_groups=1,
        feasible=True,
        subset_results=7,
        common_design_searches=7,
        cache_hits=0,
        search_misses=0,
        complete=True,
        assigned_products=4,
        elapsed_seconds=0.0123456789,
    )
    second = CliquePolicyRecord(
        case="separated-medium",
        variants=9,
        requested_method="pure-backtracking",
        selected_method="pure-backtracking",
        groups=1,
        exact_minimum_groups=3,
        feasible=True,
        subset_results=4,
        common_design_searches=45,
        cache_hits=0,
        search_misses=36,
        complete=False,
        assigned_products=3,
        elapsed_seconds=2.5,
    )
    path = tmp_path / "clique-policy-evidence.csv"
    write_clique_policy_csv((first, second), path)
    assert path.read_bytes().decode("utf-8").split("\n") == [
        "case,variants,requested_method,selected_method,groups,exact_minimum_groups,feasible,"
        "subset_results,common_design_searches,cache_hits,search_misses,complete,"
        "assigned_products,elapsed_seconds",
        "shared-small,4,auto,repeat-search,1,1,true,7,7,0,0,true,4,0.012346",
        "separated-medium,9,pure-backtracking,pure-backtracking,1,3,true,4,45,0,36,false,3,2.500000",
        "",
    ]
