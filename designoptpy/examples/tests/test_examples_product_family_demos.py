# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the product-family lessons against exact references and solver-result invariants."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from designoptpy.core.arrays import BoolArray
from designoptpy.sso import AnalyticalRegion
from examples.product_families import (
    product_family_box_optimization,
    product_family_clique_policies,
    product_family_component_sharing,
    product_family_restricted_assignments,
    product_family_shared_intervals,
)
from examples.product_families.product_family_box_optimization import analytic_minimum_cost
from examples.product_families.product_family_clique_policies import (
    CLIQUE_POLICY_CASES,
    CliquePolicyRecord,
    compare_clique_policies,
    exact_minimum_groups,
    site_regions,
    write_clique_policy_csv,
)
from examples.product_families.product_family_commonality_frontier import (
    run as run_commonality_frontier,
)
from examples.product_families.product_family_component_sharing import sharing_cost
from examples.surrogate_models import surrogate_mapping_equivalence

_CLIQUE_CASES = dict(CLIQUE_POLICY_CASES)


def _masks(rows: BoolArray) -> list[str]:
    """Return the rows of a Boolean matrix as text masks such as ``"101"``."""
    return ["".join("1" if value else "0" for value in row) for row in rows]


def _new_figure(before: set[int]) -> Figure:
    """Return the one pyplot figure that a lesson call kept open; ``before`` lists older numbers."""
    (number,) = set(plt.get_fignums()) - before
    return plt.figure(number)


def _gids(figure: Figure) -> list[str]:
    """Return the artist identifiers (``gid``) of the axes children, in drawing order."""
    return [
        gid
        for axes in figure.axes
        for artist in axes.get_children()
        if (gid := artist.get_gid()) is not None
    ]


def test_clique_policy_comparison_reproduces_reference_counts() -> None:
    """Every clique policy gives the reference group counts and counters on two site families."""
    # The site regions accept only their sites, and the search checks only retained samples, so
    # every count is deterministic. separated-medium (9 products, one of 3 sites each) needs 3
    # groups. pairwise-without-joint (6 products, every pair of the first three shares a site, no
    # site is shared by all three) needs 2. Pure backtracking commits its first clique around a
    # fixed seed and needs one group more on the second family. The same cases are in the
    # cross-implementation reference vector G066-clique-policy-cases.json.
    # (selected method, groups, subset results, searches, cache hits, search misses)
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
    """A pure-backtracking budget stop keeps its one verified group and claims no more coverage."""
    # The 36 pair searches come first. The first clique, products 0, 3, and 6 (site 0), is
    # verified within 45 searches. The budget then stops before a new search, so six products
    # stay unassigned.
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
    """The evidence file keeps the format shared with DesignOptRs."""
    # The full lesson run takes several seconds, so the test writes two hand-made records.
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


@pytest.mark.parametrize("helper", [site_regions, exact_minimum_groups])
@pytest.mark.parametrize(
    "allowed",
    [np.array([True]), np.zeros((2, 0), dtype=bool), np.array([[True], [False]])],
    ids=["one-dimensional", "no-site", "product-without-site"],
)
def test_site_helpers_reject_a_bad_allowed_matrix_with_the_input_rule_message(
    helper: Callable[[BoolArray], int | tuple[AnalyticalRegion, ...]],
    allowed: BoolArray,
) -> None:
    """Both site helpers reject a malformed ``allowed`` matrix with the shared message."""
    # DesignOptRs shares this message of the site-family input rule.
    with pytest.raises(ValueError, match=r"^every product must accept at least one site$"):
        helper(allowed)


def test_circle_sharing_reports_certified_bounds_and_verified_designs() -> None:
    """Three circles: the bound proofs hold, and every costed design is verified and recomputed."""
    # Circles 1 and 2 have disjoint boxes ([0.2, 0.4]^2 and [0.5, 0.9]^2), so the common bounds
    # are empty and the pair 110 is certified infeasible. The all-inclusive bounds are the
    # envelope of the three boxes. The validation completes, because the triple is pruned.
    result = product_family_component_sharing.run(
        number_variants=3, results_folder=None, show_figures=False
    )
    assert result.common_bounds is None
    np.testing.assert_allclose(result.inclusive_bounds[0], [0.1, 0.2], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(result.inclusive_bounds[1], [0.9, 0.9], rtol=0.0, atol=1e-12)
    assert result.commonality.failed_patterns.tolist() == [[True, True, False]]
    assert result.commonality.stop_reason == "completed"
    assert result.optimization is not None
    # The solver results depend on SLSQP, so the test checks invariants: each group design lies
    # in the circles of its members, and the reported cost equals the recomputed cost.
    costed = [
        candidate
        for candidate in result.optimization.candidates
        if candidate.optimization.design is not None and np.isfinite(candidate.optimization.cost)
    ]
    assert costed
    for candidate in costed:
        design = candidate.optimization.design
        assert design is not None
        blocks = design.reshape(-1, 2)
        for variant, group in enumerate(candidate.assignment.groups):
            assert result.regions[variant].classify(blocks[group][None, :]).is_inside[0]
        np.testing.assert_allclose(
            candidate.optimization.cost, sharing_cost(design, candidate.assignment), rtol=1e-12
        )


def test_circle_sharing_reports_a_budget_stop() -> None:
    """Five circles: eight checks stop the validation, and the disjoint pair stays unresolved."""
    # Circles 1 and 4 are disjoint, but their boxes touch along x_2 = 0.4, so the common bounds
    # prove nothing and the search ends as a miss. The budget of 8 checks ends before the pair
    # 10001.
    result = product_family_component_sharing.run(
        number_variants=5, evaluation_budget=8, results_folder=None, show_figures=False
    )
    commonality = result.commonality
    assert commonality.stop_reason == "evaluation-budget"
    assert commonality.number_evaluations == 8
    assert "10010" in _masks(commonality.unresolved_patterns)
    assert "10010" not in _masks(commonality.failed_patterns)


def test_circle_sharing_figure_draws_one_marker_set_per_costed_assignment() -> None:
    """The figure has one circle per product and one marker set per costed assignment."""
    before = set(plt.get_fignums())
    result = product_family_component_sharing.run(
        number_variants=3, results_folder=None, show_figures=False, keep_figures=True
    )
    gids = _gids(_new_figure(before))
    assert result.optimization is not None
    costed = sum(
        np.isfinite(candidate.optimization.cost) for candidate in result.optimization.candidates
    )
    assert sorted(gid for gid in gids if gid.startswith("product-region-")) == [
        "product-region-0",
        "product-region-1",
        "product-region-2",
    ]
    assert [gid for gid in gids if gid.startswith("assignment-designs-")] == [
        f"assignment-designs-{number}" for number in range(costed)
    ]
    # The common bounds of three products are empty, so no common-bounds rectangle exists.
    assert "common-bounds" not in gids
    assert "inclusive-bounds" in gids


def test_shared_intervals_group_minimally_and_overlay_the_first_feasible_patterns() -> None:
    """The overlay limit selects the first feasible patterns and changes no result."""
    before = set(plt.get_fignums())
    result = product_family_shared_intervals.run(
        maximum_plot_patterns=2, results_folder=None, show_figures=False, keep_figures=True
    )
    # The greedy stabbing rule takes the largest lower endpoint 8 (products 3, 4, and 6), then 4
    # (products 1 and 5), then 2 (product 2). The 63 patterns hold 23 nonempty intersections.
    # The grouping and the patterns are also the reference vector G068-shared-intervals.json.
    assert result.grouping.assignment.groups == (0, 1, 2, 2, 0, 2)
    np.testing.assert_array_equal(result.grouping.bounds, [[4.0, 2.0, 8.0], [6.0, 3.0, 8.0]])
    assert int(np.sum(result.feasible)) == 23
    assert result.overlay_indices.tolist() == np.flatnonzero(result.feasible)[:2].tolist()
    assert np.all(np.isnan(result.pattern_bounds[~result.feasible]))
    gids = _gids(_new_figure(before))
    assert gids.count("product-interval") == 6
    assert {gid for gid in gids if gid.startswith("pattern-overlay-")} == {
        "pattern-overlay-0",
        "pattern-overlay-1",
    }


def test_box_family_reaches_the_lower_corner_costs() -> None:
    """Three box products give the reference patterns, assignments, and analytic minimum costs."""
    result = product_family_box_optimization.run(
        number_variants=3, results_folder=None, show_figures=False
    )
    # The x_2 intervals are disjoint, so component 1 has only the singletons and one assignment.
    first, second = result.commonality
    assert sorted(_masks(first.patterns)) == ["001", "010", "100"]
    assert _masks(second.patterns) == ["101", "110", "001", "010", "100"]
    np.testing.assert_array_equal(second.lower_bounds[:, 0], [0.2, 0.4, 0.1, 0.4, 0.2])
    np.testing.assert_array_equal(second.upper_bounds[:, 0], [0.2, 0.5, 0.2, 0.5, 0.7])
    assert [[scheme.groups for scheme in schemes] for schemes in result.assignments] == [
        [(0, 1, 2)],
        [(0, 0, 1), (0, 1, 0), (0, 1, 2)],
    ]
    # Every box lies in the nonnegative orthant, so the cost of an assignment is smallest at the
    # lower corners of its group boxes. The default budget of 4 processes all four assignments.
    for component, schemes, bounds in zip(
        result.optimization.components, result.assignments, result.assignment_bounds, strict=True
    ):
        assert component.stop_reason == "completed"
        lower_by_scheme = {
            scheme.groups: lower for scheme, (lower, _) in zip(schemes, bounds, strict=True)
        }
        assert len(component.candidates) == len(schemes)
        for candidate in component.candidates:
            minimum = analytic_minimum_cost(
                lower_by_scheme[candidate.assignment.groups], candidate.assignment
            )
            assert candidate.optimization.cost >= minimum - 1e-9
            assert candidate.optimization.cost == pytest.approx(minimum, abs=1e-6)


def test_restricted_assignments_equal_exhaustive_filtering() -> None:
    """The pruned assignment search equals the exhaustive filter on every random trial."""
    check = product_family_restricted_assignments.run(
        maximum_variants=5, trials=2, rng=7, results_folder=None
    )
    assert [(record.variants, record.trial) for record in check.records] == [
        (n_variants, trial) for n_variants in range(2, 6) for trial in (1, 2)
    ]
    bell = {2: 2, 3: 5, 4: 15, 5: 52}
    for record in check.records:
        assert record.equivalent
        assert record.bell_number == bell[record.variants]
    # The three-product type has no joint assignment, because its allowed groups 110 and 011
    # overlap.
    assert tuple(
        tuple(scheme.groups for scheme in schemes) for schemes in check.component_assignments
    ) == ((), ((0, 0), (0, 1)))


def test_commonality_frontier_matches_interval_references() -> None:
    """The expansion cases and both interval frontiers equal their hand-calculated references."""
    # The midpoint rule proposes the midpoint of the common bounds, which is inside every member
    # interval of a nonempty intersection. The mixed family is [0, 4], [1, 3], [3.5, 5]: the pair
    # 011 has the empty intersection [3.5, 3] and prunes the triple. The disjoint family is
    # [0, 1], [2, 3], [4, 5]: every pair fails, and no triple is generated. The same cases are in
    # G069-cardinality-expansion.json and G069-commonality-frontier.json.
    result = run_commonality_frontier(results_folder=None)
    outputs = {name: _masks(grown) for name, _, grown in result.expansions}
    assert outputs["example"] == ["1101", "1011", "0111"]
    assert outputs["single"] == ["1110", "1011"]
    assert outputs["duplicates"] == ["1101", "1011", "0111"]
    assert outputs["full cardinality"] == []
    assert outputs["empty"] == []
    assert len(outputs["full level"]) == 10
    assert "cardinality" in result.mixed_cardinality_message
    for frontier, witnessed, failed, pruned in (
        (
            result.mixed,
            {
                "100": (2.0, 0.0, 4.0),
                "010": (2.0, 1.0, 3.0),
                "001": (4.25, 3.5, 5.0),
                "110": (2.0, 1.0, 3.0),
                "101": (3.75, 3.5, 4.0),
            },
            ["011"],
            1,
        ),
        (
            result.disjoint,
            {"100": (0.5, 0.0, 1.0), "010": (2.5, 2.0, 3.0), "001": (4.5, 4.0, 5.0)},
            ["011", "101", "110"],
            0,
        ),
    ):
        found = {
            mask: (float(design[0]), float(lower[0]), float(upper[0]))
            for mask, design, lower, upper in zip(
                _masks(frontier.patterns),
                frontier.designs,
                frontier.lower_bounds,
                frontier.upper_bounds,
                strict=True,
            )
        }
        assert found.keys() == witnessed.keys()
        for mask, values in witnessed.items():
            np.testing.assert_allclose(found[mask], values, rtol=0.0, atol=1e-12)
        assert sorted(_masks(frontier.failed_patterns)) == failed
        assert frontier.unresolved_patterns.shape[0] == 0
        assert frontier.number_evaluations == 6
        assert frontier.number_pruned == pruned
        assert frontier.stop_reason == "completed"


_FIGURE_LESSONS: frozenset[str] = frozenset(
    {
        "product_family_component_sharing",
        "product_family_box_optimization",
        "product_family_shared_intervals",
        "surrogate_mapping_equivalence",
    }
)


@pytest.mark.parametrize(
    ("lesson", "inputs", "error"),
    [
        (product_family_component_sharing.run, {"number_variants": 6}, ValueError),
        (product_family_component_sharing.run, {"solver_iterations": 0}, ValueError),
        (product_family_component_sharing.run, {"number_variants": True}, TypeError),
        (product_family_box_optimization.run, {"number_variants": 7}, ValueError),
        (product_family_shared_intervals.run, {"maximum_plot_patterns": -1}, ValueError),
        (product_family_restricted_assignments.run, {"maximum_variants": 7}, ValueError),
        (product_family_restricted_assignments.run, {"trials": 0}, ValueError),
        (product_family_clique_policies.run, {"evaluation_budget": -1}, ValueError),
        (surrogate_mapping_equivalence.run, {"sample_count": 3}, ValueError),
        (surrogate_mapping_equivalence.run, {"noise_scale": (-1.0, 0.0)}, ValueError),
    ],
)
def test_lesson_inputs_are_checked_before_a_run_folder_exists(
    lesson: Callable[..., object],
    inputs: dict[str, object],
    error: type[Exception],
    tmp_path: Path,
) -> None:
    """An invalid lesson input raises its error type and creates no run folder."""
    options: dict[str, object] = dict(inputs)
    if lesson.__module__.rsplit(".", 1)[-1] in _FIGURE_LESSONS:
        options["show_figures"] = False
    with pytest.raises(error):
        lesson(results_folder=tmp_path, **options)
    assert list(tmp_path.iterdir()) == []
