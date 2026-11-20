# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test box trimming, removal orders, box growth, and box measures.

Box trimming removes requested sample rows by moving box faces. It keeps viable rows when a cut
can do so. A removal order lists rows in the sequence that trimming tries to remove them.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from designoptpy.core.geometry import Box, bounding_boxes, grow_box
from designoptpy.sso import (
    BoxTrimmingControls,
    TrimmingOrderMode,
    TrimmingPasses,
    box_measure_minimum_length,
    box_measure_volume,
    growth_rate_adaptation_linear,
    growth_rate_adaptation_volume,
    growth_rate_adaptation_volume_conservative,
    make_box_lean,
    trim_box,
    trimming_order,
)


def test_box_validation_geometry_and_measure() -> None:
    """Classify a rectangle and measure its area and weighted shortest side.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Side lengths two and four give area eight. Weighting the first side by two gives length one.
    Relative to the reference side lengths four and eight, the half-useful box measures 0.5 * (2
    / 4) * (4 / 8) = 0.125.

    Regression: Preserve inclusive membership, weighted box measures, and bound validation.
    """

    box = Box(np.array([-1.0, 0.0]), np.array([1.0, 4.0]))
    assert box.dimension == 2
    np.testing.assert_array_equal(box.classify([[0, 2], [2, 2]])[0], [True, False])
    assert box_measure_volume(box) == pytest.approx(8.0, abs=1e-12)
    reference = Box(np.array([-2.0, 0.0]), np.array([2.0, 8.0]))
    assert box_measure_volume(box, 0.5, reference_box=reference) == pytest.approx(0.125, rel=1e-15)
    assert box_measure_minimum_length(box, weight=[2, 1]) == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError, match="bounds"):
        Box(np.array([1.0]), np.array([0.0]))


@pytest.mark.parametrize("measure", [box_measure_volume, box_measure_minimum_length])
@pytest.mark.parametrize("weight", [0, -1, np.nan, np.inf])
def test_box_measures_reject_invalid_exponents_and_divisors(
    measure: Callable[..., float],
    weight: float,
) -> None:
    """Both public weight input and result rules reject nonpositive or NaN or infinite values.

    Parameters
    ----------
    measure : callable
        Public box-measure function selected for invalid-weight validation.
    weight : float
        Invalid weight: zero, negative, NaN, or positive infinity.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Volume exponents and minimum-length divisors must be finite and positive.

    Regression: Reject nonfinite or nonpositive weights in both public box measures.
    """
    with pytest.raises(ValueError, match="weight"):
        measure(Box([0, 0], [2, 3]), weight=weight)


def test_grow_box_clips_to_domain() -> None:
    """Grow each bound by 0.3 and clip it to the unit-square domain.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Coordinate limits prevent the first lower bound from extending below zero.

    Regression: Prevent box growth from extending outside its declared design domain.
    """

    domain = Box(np.zeros(2), np.ones(2))
    grown = grow_box(Box(np.array([0.25, 0.4]), np.array([0.5, 0.6])), domain, 0.3)
    np.testing.assert_allclose(grown.as_array(), [[0, 0.1], [0.8, 0.9]])


def test_growth_adapters_return_linear_and_volume_factors() -> None:
    """Return the linear fraction and two-dimensional volume growth factors.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Linear adaptation uses the purity-to-target ratio and ignores dimension and added volume.
    Volume adaptation takes its square root in two dimensions; the conservative rule omits the
    purity-to-target factor.

    Regression: Preserve the distinct linear, volume, and conservative adaptation formulas.
    """

    assert growth_rate_adaptation_linear(0.4, 0.8, 2, 0.0) == pytest.approx(0.5, abs=1e-7)
    assert growth_rate_adaptation_volume(0.6, 0.8, 2, 0.0) == pytest.approx(
        np.sqrt((0.2 * 0.6) / (0.4 * 0.8)), abs=1e-7
    )
    assert growth_rate_adaptation_volume_conservative(0.6, 0.8, 2, 0.0) == pytest.approx(
        np.sqrt(0.2 / 0.4), abs=1e-7
    )


def test_trim_box_removes_bad_end() -> None:
    """Move the upper box face to 0.75 to exclude the rejected endpoint at one.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Half slack places the upper face halfway between the viable row 0.5 and rejected row 1.

    Regression: Trimming retaining a rejected endpoint or reporting the wrong interval length.
    """
    samples = np.array([[0.0], [0.5], [1.0]])
    result, measure = trim_box(
        samples,
        np.array([True, True, False]),
        np.array([2]),
        Box(np.array([0.0]), np.array([1.0])),
        slack=0.5,
    )
    assert result.upper[0] == pytest.approx(0.75, abs=1e-7)
    assert measure == pytest.approx(0.75, abs=1e-7)


@pytest.mark.parametrize(
    ("samples", "viable", "order", "candidate", "box", "measure", "residual_rows"),
    [
        (
            [[0.0], [1.0], [1.0], [2.0]],
            [True, True, False, True],
            [2],
            Box(np.array([0.0]), np.array([2.0])),
            ([1.0], [2.0]),
            2 / 3,
            [2],
        ),
        (
            [[0.0, 0.0], [1.0, 1.0], [0.2, 0.9], [0.9, 0.2], [0.5, 0.5]],
            [True, True, False, False, True],
            [2, 3],
            None,
            ([0.0, 0.0], [0.7, 0.7]),
            0.49,
            [],
        ),
        (
            [[0.0, 0.0], [1.0, 1.0], [0.2, 0.9], [0.9, 0.2], [0.5, 0.5]],
            [True, True, False, False, True],
            [],
            None,
            ([0.0, 0.0], [1.0, 1.0]),
            0.6,
            [],
        ),
    ],
    ids=["shared-coordinate-keeps-the-row", "every-exclusion-leaves", "empty-order"],
)
def test_trim_box_reports_the_rows_of_remaining_exclusions(
    samples: list[list[float]],
    viable: list[bool],
    order: list[int],
    candidate: Box | None,
    box: tuple[list[float], list[float]],
    measure: float,
    residual_rows: list[int],
) -> None:
    """Trimming reports which requested exclusions stay inside the selected box.

    Parameters
    ----------
    samples : list of list of float
        Design rows, one per row.
    viable : list of bool
        Rows that the trim should keep.
    order : list of int
        Zero-based removal order of one pass.
    candidate : Box or None
        Start box, or ``None`` for the strict bounding box of the rows.
    box : tuple of list of float
        Expected lower and upper bounds of the selected box.
    measure : float
        Expected measure: the box volume times the viable fraction of the rows inside it.
    residual_rows : list of int
        Expected zero-based rows of the requested exclusions inside the selected box.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    In the first case, rejected row 2 has the coordinate of viable row 1. Box membership
    includes the boundary, so no face can exclude row 2 without excluding row 1. The best cut
    moves the lower face to 1: the box ``[1, 2]`` keeps rows 1, 2, and 3, with measure
    ``1 * 2 / 3``, and row 2 stays inside. In the second case, the box ``[0, 0.7]**2`` keeps
    viable rows 0 and 4 only, so both requested rows leave. An empty order requests nothing,
    so no row remains and the flag is true.

    Regression: callers cannot find which rejected rows remain inside.
    """
    result = trim_box(
        np.asarray(samples, dtype=float),
        np.asarray(viable),
        np.asarray(order, dtype=int),
        candidate,
        passes=TrimmingPasses.SINGLE,
    )
    np.testing.assert_allclose(result.candidate_box.lower, box[0], rtol=1e-12)
    np.testing.assert_allclose(result.candidate_box.upper, box[1], rtol=1e-12)
    assert result.measure == pytest.approx(measure, rel=1e-12)
    assert result.residual_exclusion_indices is not None
    assert result.residual_exclusion_indices.dtype == np.int64
    np.testing.assert_array_equal(result.residual_exclusion_indices, residual_rows)
    assert result.residual_exclusions == len(residual_rows)
    assert result.all_requested_exclusions_removed is (not residual_rows)


def test_anchored_passes_inside_the_unanchored_box_count_as_completed() -> None:
    """Every viable anchor stays inside the unanchored result, so all four passes count.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An already retained viable anchor requires no different cut but still completes its pass.

    Regression: Count covered anchor passes without changing the selected box or completeness.
    """
    result = trim_box(
        [[0.1], [0.3], [0.5], [0.9]], [True, True, True, False], [3], Box([0.0], [1.0])
    )
    # The upper cut halfway between 0.5 and 0.9 keeps all three viable rows.
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0.0], [0.7]], atol=1e-12)
    assert result.measure == pytest.approx(0.7, abs=1e-12)
    assert result.passes_completed == 4
    assert result.search_complete
    assert result.residual_exclusions == 0


@pytest.mark.parametrize(
    ("passes", "maximum_passes", "completed", "complete"),
    [
        (TrimmingPasses.FULL, None, 4, True),
        (TrimmingPasses.REDUCED, None, 2, True),
        (TrimmingPasses.FULL, 3, 3, False),
    ],
)
def test_mixed_duplicate_and_new_anchored_passes_keep_counts_and_box(
    passes: TrimmingPasses, maximum_passes: int | None, completed: int, complete: bool
) -> None:
    """Anchors 0.6 and 0.9 repeat the unanchored pass; anchor 0.1 needs a new pass.

    Parameters
    ----------
    passes : TrimmingPasses
        Trimming pass policy supplied by the parameterized case.
    maximum_passes : int | None
        Hard positive pass cap, or None for an unrestricted search.
    completed : int
        Expected number of completed trimming passes.
    complete : bool
        Expected search-completeness flag.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    FULL visits every anchor: four passes. REDUCED marks 0.6 and 0.9 covered by the best
    unanchored pass, so it runs only the anchor-0.1 pass: two passes.

    Regression: Preserve pass counts and completeness when anchors mix covered and new work.
    """
    result = trim_box(
        [[0.1], [0.4], [0.6], [0.9]],
        [True, False, True, True],
        [1],
        Box([0.0], [1.0]),
        passes=passes,
        controls=BoxTrimmingControls(maximum_passes=maximum_passes),
    )
    # The lower cut at 0.5 (measure 0.5) beats the anchor-0.1 upper cut at 0.25.
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0.5], [1.0]], atol=1e-12)
    assert result.measure == pytest.approx(0.5, abs=1e-12)
    assert result.passes_completed == completed
    assert result.search_complete is complete
    assert result.residual_exclusions == 0


@pytest.mark.parametrize(("passes", "completed"), [(TrimmingPasses.REDUCED, 6), ("full", 8)])
def test_reduced_coverage_comes_from_the_best_pass_of_each_anchor_group(
    passes: TrimmingPasses | str, completed: int
) -> None:
    """REDUCED covers only the anchors that the best pass of a group retains.

    Parameters
    ----------
    passes : TrimmingPasses | str
        Trimming pass policy supplied by the parameterized case.
    completed : int
        Expected number of completed trimming passes.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Viable rows 0.1, 0.45, and 0.95 surround the rejected rows 0.2 and 0.6. The order (0.2, 0.6)
    ends at [0.775, 1] with measure 0.225 and retains 0.95. The order (0.6, 0.2) ends at [0.325,
    0.525] with measure 0.2 and retains 0.45. The first pass is the group's best pass, so only
    0.95 is covered. REDUCED still runs the groups of anchors 0.1 and 0.45, two passes each.
    It skips the group of 0.95. A union over both orders would also skip 0.45. FULL runs all
    four groups. Both select the best pass [0.775, 1].

    Regression: Prevent reduced search from covering anchors retained only by losing passes.
    """
    result = trim_box(
        [[0.1], [0.2], [0.45], [0.6], [0.95]],
        [True, False, True, False, True],
        [[1, 3], [3, 1]],
        Box([0.0], [1.0]),
        passes=passes,  # type: ignore[arg-type]
    )
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0.775], [1.0]], atol=1e-12)
    assert result.passes_completed == completed
    assert result.search_complete
    assert result.residual_exclusions == 0


def test_lean_box_keeps_an_interval_that_kept_and_removal_rows_share() -> None:
    """A leanness move that cannot exclude the removal row is skipped.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The removal row (0.5, 0.5) shares x2 = 0.5 with both kept rows. A lower or upper x2 bound at
    0.5 keeps the removal row inside, because bounds are inclusive, and would only give x2 zero
    width. The x1 moves would exclude a kept row. The unit square therefore stays.

    Regression: Prevent useless zero-width cuts that keep the rejected row.
    """
    lean = make_box_lean(
        [[0.2, 0.5], [0.8, 0.5], [0.5, 0.5]],
        [True, True, False],
        [2],
        Box(np.zeros(2), np.ones(2)),
    )
    np.testing.assert_allclose(lean.as_array(), [[0.0, 0.0], [1.0, 1.0]], atol=1e-12)


@pytest.mark.parametrize("passes", list(TrimmingPasses))
def test_fixed_coordinate_removes_rejection_without_losing_viable_rows(
    passes: TrimmingPasses,
) -> None:
    """Retain both viable rows and remove an exterior rejection in a zero-volume box.

    Parameters
    ----------
    passes : TrimmingPasses
        Trimming pass policy supplied by the parameterized case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Residual exclusions and retained viable counts resolve comparisons when geometric measures
    tie at zero.

    Regression: Remove an exterior rejection even when every candidate has zero volume.
    """
    samples = np.array([[0.0, 0.2], [0.0, 0.4], [0.0, 0.9]])
    result = trim_box(
        samples,
        [True, True, False],
        [2],
        Box(np.array([0.0, 0.0]), np.array([0.0, 1.0])),
        passes=passes,
    )
    np.testing.assert_array_equal(result.candidate_box.classify(samples)[0], [True, True, False])
    assert result.residual_exclusions == 0
    assert result.measure == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("passes", list(TrimmingPasses))
def test_zero_volume_keeps_larger_viable_group_after_excluding_interior_rejection(
    passes: TrimmingPasses,
) -> None:
    """Remove an interior rejection and keep the two-row viable group among tied cuts.

    Parameters
    ----------
    passes : TrimmingPasses
        Trimming pass policy supplied by the parameterized case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    After exclusions tie, retained viable evidence breaks equal-measure ties.

    Regression: Prevent zero-volume ties from discarding the larger viable group.
    """
    samples = np.array([[0.0, 0.05], [0.0, 0.1], [0.0, 0.5], [0.0, 0.6]])
    result = trim_box(
        samples,
        [True, False, True, True],
        [1],
        Box(np.array([0.0, 0.0]), np.array([0.0, 1.0])),
        passes=passes,
    )
    np.testing.assert_array_equal(
        result.candidate_box.classify(samples)[0], [False, False, True, True]
    )
    assert result.residual_exclusions == 0


def test_box_exact_tie_keeps_the_first_cut() -> None:
    """Both cuts remove the target and keep one viable row, and the measure is constant.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The search tests the lower bound first, so the first-tie rule keeps the lower cut at
    0.5 * 0.5 + 0.5 * 0.8 = 0.65. The upper cut has the smaller endpoints but loses the tie.

    Regression: Prevent exact cut ties from replacing the first valid proposal.
    """
    result = trim_box(
        [[0.5], [0.2], [0.8]],
        [False, True, True],
        [0],
        Box([0], [1]),
        measure=lambda box, fraction: 1.0,
        passes="single",
    )
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0.65], [1.0]], atol=1e-12)


def test_box_measure_tie_prefers_more_viable_rows() -> None:
    """Under a constant measure, the upper cut keeps two viable rows and the lower cut one.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Retained viable count breaks a measure tie before stable proposal order applies.

    Regression: Prevent a measure tie from selecting a cut with fewer viable rows.
    """
    result = trim_box(
        [[0.5], [0.2], [0.1], [0.9]],
        [False, True, True, True],
        [0],
        Box([0], [1]),
        measure=lambda box, fraction: 1.0,
        passes="single",
    )
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0], [0.35]], atol=1e-12)


@pytest.mark.parametrize(("order", "upper"), [([[0, 1], [1, 0]], 0.35), ([[1, 0], [0, 1]], 0.4)])
def test_box_exact_pass_tie_keeps_the_first_order(order: list[list[int]], upper: float) -> None:
    """Both orders keep the same two viable rows and remove both rejected rows.

    Parameters
    ----------
    order : list[list[int]]
        Two removal-order columns arranged to control which exact-tie pass is visited first.
    upper : float
        Expected upper interval endpoint: 0.35 or 0.4.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Removing 0.5 first cuts at 0.5 * 0.5 + 0.5 * 0.2 = 0.35; removing 0.6 first cuts at 0.4. The
    constant measure and the counts tie, so the pass of the first order column wins.

    Regression: Prevent exact pass ties from changing the first removal order's result.
    """
    result = trim_box(
        [[0.5], [0.6], [0.2], [0.1], [0.9]],
        [False, False, True, True, True],
        order,
        Box([0], [1]),
        measure=lambda box, fraction: 1.0,
        passes="single",
    )
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0], [upper]], atol=1e-12)


def test_default_candidate_box_matches_explicit_bounding_box() -> None:
    """Omitting the candidate box uses the relaxed kept-sample bounding box.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Leanness removes unsupported faces while enclosing every required sample row.

    Regression: Preserve the relaxed kept-sample bounding box when no candidate is supplied.
    """
    samples = np.array([[0.0, 0.0], [1.0, 1.0], [0.2, 0.2], [0.8, 0.8], [0.5, 0.05]])
    is_keep = np.array([False, False, True, True, False])
    order = trimming_order(~is_keep, np.zeros(samples.shape[0]))
    expected_box = bounding_boxes(samples, is_keep)[1]
    expected = make_box_lean(samples, is_keep, order, expected_box)
    actual = make_box_lean(samples, is_keep, order)
    np.testing.assert_allclose(actual.lower, expected.lower)
    np.testing.assert_allclose(actual.upper, expected.upper)
    # The relaxed box is [0, 1] x [0.05, 1], so (0, 0) starts outside and x keeps its lower
    # bound 0. With the default slack 0.5, the row (1, 1) moves the x upper bound to
    # 0.5 * 1 + 0.5 * 0.8 = 0.9 and leaves the box. Its y move is then skipped, because the
    # nearest inside row below y = 1 is the kept row (0.8, 0.8): a later move of an excluded
    # row stops at a kept row. The row (0.5, 0.05) moves the y lower bound to
    # 0.5 * 0.05 + 0.5 * 0.2 = 0.125.
    np.testing.assert_allclose(actual.as_array(), [[0.0, 0.125], [0.9, 1.0]], atol=1e-12)
    assert np.all(actual.lower <= samples[is_keep].min(axis=0))
    assert np.all(actual.upper >= samples[is_keep].max(axis=0))


def test_orders_map_back_to_full_indices() -> None:
    """Return full sample indices after ordering only the excluded rows by score.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Sorting uses excluded scores, then maps the sorted positions back to the original rows.

    Regression: Prevent excluded-subset indices from being mistaken for full sample indices.
    """
    order = trimming_order(
        [False, True, True],
        [0.0, 3.0, 1.0],
        mode=TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING,
    )
    np.testing.assert_array_equal(order, [[2, 1], [1, 2]])


def test_score_order_returns_ascending_and_descending_orders() -> None:
    """Scores determine ascending and descending orders for only the excluded rows.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Only excluded rows enter the permutations; ascending and descending scores define separate
    passes.

    Regression: Preserve both score orders and their explicit single-direction selections.
    """

    # Excluded rows 1, 2 and 4 carry scores 0.3, 0.1 and 0.7, so the
    # ascending order is (2, 1, 4). Independently sorted descending order
    # supplies a second candidate removal pass.
    is_exclude = np.array([False, True, True, False, True])
    score = np.array([0.9, 0.3, 0.1, 0.5, 0.7])
    order = trimming_order(
        is_exclude, score, mode=TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING
    )
    np.testing.assert_array_equal(order, np.array([[2, 4], [1, 1], [4, 2]]))
    np.testing.assert_array_equal(order[:, 1], order[::-1, 0])
    np.testing.assert_array_equal(
        trimming_order(is_exclude, score, mode=TrimmingOrderMode.SCORE_ASCENDING),
        order[:, :1],
    )
    np.testing.assert_array_equal(
        trimming_order(is_exclude, score, mode=TrimmingOrderMode.SCORE_DESCENDING),
        order[:, 1:],
    )
    np.testing.assert_array_equal(trimming_order(is_exclude, score), order)


def test_low_level_custom_order_preference_maps_excluded_rows() -> None:
    """A Python configured function can provide multiple validated removal permutations.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A custom preference orders the excluded subset and must mention each excluded row exactly
    once.

    Regression: Map custom order columns correctly and reject incomplete permutations.
    """

    is_exclude = np.array([False, True, True, False, True])
    score = np.array([0.9, 0.3, 0.1, 0.5, 0.7])
    order = trimming_order(
        is_exclude,
        score,
        order_preference=lambda excluded_score: np.column_stack(
            (
                np.argsort(excluded_score),
                np.argsort(excluded_score)[::-1],
            )
        ),
    )

    np.testing.assert_array_equal(order, np.array([[2, 4], [1, 1], [4, 2]]))
    with pytest.raises(ValueError, match="complete permutation"):
        trimming_order(
            is_exclude,
            score,
            order_preference=lambda excluded_score: np.zeros(
                excluded_score.size,
                dtype=int,
            ),
        )


def test_score_ties_are_stable_in_both_explicit_orders() -> None:
    """Equal scores retain declared row order in ascending and descending columns.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Independent stable sorts preserve declared row order within tied score groups.

    Regression: Prevent descending sorting from reversing rows with equal scores.
    """
    np.testing.assert_array_equal(trimming_order([True] * 3, [1, 1, 2]), [[0, 2], [1, 0], [2, 1]])


def test_explicit_rejection_sorts_with_stable_ties_in_both_orders() -> None:
    """Infinite rejections sort last ascending and first descending, retaining row order.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Positive infinity sorts after finite scores ascending and before them descending.

    Regression: Preserve positive-infinity rejection ordering and stable rejection ties.
    """
    ordered = trimming_order([True, True, True], [np.inf, 2.0, np.inf])
    np.testing.assert_array_equal(ordered, [[1, 0], [0, 2], [2, 1]])


def test_custom_order_receives_and_handles_explicit_rejection_scores() -> None:
    """A supplied ranking function receives the same positive-infinity rejection signal.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Positive infinity is an intentional rejection score that the supplied ranking function
    receives unchanged.

    Regression: Prevent rejection signals from being removed before custom ordering.
    """
    ordered = trimming_order(
        [True, False, True],
        [np.inf, -1.0, 2.0],
        order_preference=lambda scores: np.argsort(scores, kind="stable"),
    )
    np.testing.assert_array_equal(ordered, [[2], [0]])


def test_score_order_rejects_nan_and_sorts_negative_infinity_first() -> None:
    """NaN cannot enter a trimming order; negative infinity sorts before finite scores.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Infinite scores have a defined sort position. NaN has none.

    Regression: Rejects an undefined score, and keeps a score of negative infinity from raising.
    """
    with pytest.raises(ValueError, match="score"):
        trimming_order([True], [np.nan], mode=TrimmingOrderMode.SCORE_ASCENDING)
    ordered = trimming_order(
        [True, True, True], [1.0, -np.inf, np.inf], mode=TrimmingOrderMode.SCORE_ASCENDING
    )
    np.testing.assert_array_equal(ordered, [[1], [0], [2]])


def test_make_box_lean_returns_the_box_when_every_inside_row_is_kept() -> None:
    """No inside row can justify a face move when every inside row is kept.

    No inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Slack one would otherwise move the faces to the rows of the removal order.

    Regression: Prevents a direct call whose order holds kept rows from shrinking the box.
    """
    box = Box([0.0], [1.0])
    lean = make_box_lean([[0.2], [0.4]], [True, True], [0, 1], box, slack=1.0)
    np.testing.assert_array_equal(lean.as_array(), box.as_array())


def test_default_measure_of_an_unavailable_fraction_is_unweighted() -> None:
    """A fraction of None differs from zero: the default measure is the plain volume.

    No inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a lean box without rows from reporting the measure of an empty box.
    """
    box = Box([0.0, 0.0], [2.0, 3.0])
    assert box_measure_volume(box, None) == pytest.approx(6.0)
    assert box_measure_volume(box, 0.0) == 0.0
