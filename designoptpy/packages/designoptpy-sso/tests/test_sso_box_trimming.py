# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test box trimming, removal orders, box growth, and box measures."""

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
    """A box classifies rows inclusively, gives weighted measures, and rejects bad bounds."""

    box = Box(np.array([-1.0, 0.0]), np.array([1.0, 4.0]))
    assert box.dimension == 2
    np.testing.assert_array_equal(box.classify([[0, 2], [2, 2]])[0], [True, False])
    assert box_measure_volume(box) == pytest.approx(8.0, abs=1e-12)
    # Relative to the reference sides 4 and 8, the half-viable box measures
    # 0.5 * (2 / 4) * (4 / 8) = 0.125. Weight 2 on the first side gives length 2 / 2 = 1.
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
    """Both box measures reject a zero, negative, NaN, or infinite weight."""
    with pytest.raises(ValueError, match="weight"):
        measure(Box([0, 0], [2, 3]), weight=weight)


def test_grow_box_clips_to_domain() -> None:
    """Box growth stops at the bounds of the design domain."""

    domain = Box(np.zeros(2), np.ones(2))
    grown = grow_box(Box(np.array([0.25, 0.4]), np.array([0.5, 0.6])), domain, 0.3)
    np.testing.assert_allclose(grown.as_array(), [[0, 0.1], [0.8, 0.9]])


def test_growth_adapters_return_linear_and_volume_factors() -> None:
    """The linear, volume, and conservative growth adaptations keep their distinct formulas."""

    assert growth_rate_adaptation_linear(0.4, 0.8, 2, 0.0) == pytest.approx(0.5, abs=1e-7)
    assert growth_rate_adaptation_volume(0.6, 0.8, 2, 0.0) == pytest.approx(
        np.sqrt((0.2 * 0.6) / (0.4 * 0.8)), abs=1e-7
    )
    assert growth_rate_adaptation_volume_conservative(0.6, 0.8, 2, 0.0) == pytest.approx(
        np.sqrt(0.2 / 0.4), abs=1e-7
    )


def test_trim_box_removes_bad_end() -> None:
    """Trimming moves the upper face to 0.75 to exclude the rejected end row at 1."""
    samples = np.array([[0.0], [0.5], [1.0]])
    result, measure = trim_box(
        samples,
        np.array([True, True, False]),
        np.array([2]),
        Box(np.array([0.0]), np.array([1.0])),
        slack=0.5,
    )
    # Slack 0.5 puts the face halfway between the viable row 0.5 and the rejected row 1.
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
    """Trimming reports the requested exclusions that stay inside the selected box."""
    result = trim_box(
        np.asarray(samples, dtype=float),
        np.asarray(viable),
        np.asarray(order, dtype=int),
        candidate,
        passes=TrimmingPasses.SINGLE,
    )
    np.testing.assert_allclose(result.candidate_box.lower, box[0], rtol=1e-12)
    np.testing.assert_allclose(result.candidate_box.upper, box[1], rtol=1e-12)
    # Case 1: rejected row 2 shares the coordinate of viable row 1, and membership is
    # inclusive, so the best box [1, 2] keeps row 2, with measure 1 * 2 / 3.
    # Case 2: the box [0, 0.7]**2 keeps viable rows 0 and 4 only.
    assert result.measure == pytest.approx(measure, rel=1e-12)
    assert result.residual_exclusion_indices is not None
    assert result.residual_exclusion_indices.dtype == np.int64
    np.testing.assert_array_equal(result.residual_exclusion_indices, residual_rows)
    assert result.residual_exclusions == len(residual_rows)
    assert result.all_requested_exclusions_removed is (not residual_rows)


def test_anchored_passes_inside_the_unanchored_box_count_as_completed() -> None:
    """Anchor passes that the unanchored box already covers count as completed passes."""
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
    """Covered and new anchor passes give the right pass counts, completeness, and box."""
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
    # FULL runs all four passes. REDUCED skips the anchors 0.6 and 0.9, which the unanchored
    # pass covers, and runs only the anchor-0.1 pass.
    assert result.passes_completed == completed
    assert result.search_complete is complete
    assert result.residual_exclusions == 0


@pytest.mark.parametrize(("passes", "completed"), [(TrimmingPasses.REDUCED, 6), ("full", 8)])
def test_reduced_coverage_comes_from_the_best_pass_of_each_anchor_group(
    passes: TrimmingPasses | str, completed: int
) -> None:
    """REDUCED covers only the anchors that the best pass of a group retains."""
    result = trim_box(
        [[0.1], [0.2], [0.45], [0.6], [0.95]],
        [True, False, True, False, True],
        [[1, 3], [3, 1]],
        Box([0.0], [1.0]),
        passes=passes,  # type: ignore[arg-type]
    )
    # The order (0.2, 0.6) gives [0.775, 1] (measure 0.225) and retains 0.95; the order
    # (0.6, 0.2) gives [0.325, 0.525] (measure 0.2) and retains 0.45. Only the best pass
    # covers its anchor, so REDUCED skips the group of 0.95 but not the group of 0.45.
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0.775], [1.0]], atol=1e-12)
    assert result.passes_completed == completed
    assert result.search_complete
    assert result.residual_exclusions == 0


def test_lean_box_keeps_an_interval_that_kept_and_removal_rows_share() -> None:
    """Leanness skips a zero-width cut that cannot exclude the removal row."""
    lean = make_box_lean(
        [[0.2, 0.5], [0.8, 0.5], [0.5, 0.5]],
        [True, True, False],
        [2],
        Box(np.zeros(2), np.ones(2)),
    )
    # The removal row shares x2 = 0.5 with both kept rows, and bounds are inclusive.
    # An x1 move would exclude a kept row, so the unit square stays.
    np.testing.assert_allclose(lean.as_array(), [[0.0, 0.0], [1.0, 1.0]], atol=1e-12)


@pytest.mark.parametrize("passes", list(TrimmingPasses))
def test_fixed_coordinate_removes_rejection_without_losing_viable_rows(
    passes: TrimmingPasses,
) -> None:
    """A zero-volume box loses an exterior rejection and keeps both viable rows."""
    samples = np.array([[0.0, 0.2], [0.0, 0.4], [0.0, 0.9]])
    result = trim_box(
        samples,
        [True, True, False],
        [2],
        Box(np.array([0.0, 0.0]), np.array([0.0, 1.0])),
        passes=passes,
    )
    # Every candidate has zero volume, so residual exclusions and viable counts decide.
    np.testing.assert_array_equal(result.candidate_box.classify(samples)[0], [True, True, False])
    assert result.residual_exclusions == 0
    assert result.measure == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("passes", list(TrimmingPasses))
def test_zero_volume_keeps_larger_viable_group_after_excluding_interior_rejection(
    passes: TrimmingPasses,
) -> None:
    """Zero-volume ties keep the larger viable group after an interior rejection leaves."""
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
    """An exact tie between two cuts keeps the first cut."""
    result = trim_box(
        [[0.5], [0.2], [0.8]],
        [False, True, True],
        [0],
        Box([0], [1]),
        measure=lambda box, fraction: 1.0,
        passes="single",
    )
    # The search tries the lower face first: 0.5 * 0.5 + 0.5 * 0.8 = 0.65.
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0.65], [1.0]], atol=1e-12)


def test_box_measure_tie_prefers_more_viable_rows() -> None:
    """A measure tie selects the cut that keeps more viable rows."""
    result = trim_box(
        [[0.5], [0.2], [0.1], [0.9]],
        [False, True, True, True],
        [0],
        Box([0], [1]),
        measure=lambda box, fraction: 1.0,
        passes="single",
    )
    # The upper cut keeps the viable rows 0.2 and 0.1; the lower cut keeps only 0.9.
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0], [0.35]], atol=1e-12)


@pytest.mark.parametrize(("order", "upper"), [([[0, 1], [1, 0]], 0.35), ([[1, 0], [0, 1]], 0.4)])
def test_box_exact_pass_tie_keeps_the_first_order(order: list[list[int]], upper: float) -> None:
    """An exact tie between two passes keeps the result of the first removal order."""
    result = trim_box(
        [[0.5], [0.6], [0.2], [0.1], [0.9]],
        [False, False, True, True, True],
        order,
        Box([0], [1]),
        measure=lambda box, fraction: 1.0,
        passes="single",
    )
    # Removing 0.5 first cuts at 0.5 * 0.5 + 0.5 * 0.2 = 0.35; removing 0.6 first cuts at 0.4.
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0], [upper]], atol=1e-12)


def test_default_candidate_box_matches_explicit_bounding_box() -> None:
    """Without a candidate box, leanness starts from the relaxed kept-row bounding box."""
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
    """A removal order holds full sample indices, not indices of the excluded subset."""
    order = trimming_order(
        [False, True, True],
        [0.0, 3.0, 1.0],
        mode=TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING,
    )
    np.testing.assert_array_equal(order, [[2, 1], [1, 2]])


def test_score_order_returns_ascending_and_descending_orders() -> None:
    """Score modes give ascending, descending, or both orders of the excluded rows."""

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
    """A custom order preference maps to full indices and must give complete permutations."""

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
    """Equal scores keep the row order in both the ascending and descending order."""
    np.testing.assert_array_equal(trimming_order([True] * 3, [1, 1, 2]), [[0, 2], [1, 0], [2, 1]])


def test_explicit_rejection_sorts_with_stable_ties_in_both_orders() -> None:
    """Infinite rejections sort last ascending and first descending, in stable row order."""
    ordered = trimming_order([True, True, True], [np.inf, 2.0, np.inf])
    np.testing.assert_array_equal(ordered, [[1, 0], [0, 2], [2, 1]])


def test_custom_order_receives_and_handles_explicit_rejection_scores() -> None:
    """A custom order preference receives positive-infinity rejection scores unchanged."""
    ordered = trimming_order(
        [True, False, True],
        [np.inf, -1.0, 2.0],
        order_preference=lambda scores: np.argsort(scores, kind="stable"),
    )
    np.testing.assert_array_equal(ordered, [[2], [0]])


def test_score_order_rejects_nan_and_sorts_negative_infinity_first() -> None:
    """A NaN score is rejected, and negative infinity sorts before finite scores."""
    with pytest.raises(ValueError, match="score"):
        trimming_order([True], [np.nan], mode=TrimmingOrderMode.SCORE_ASCENDING)
    ordered = trimming_order(
        [True, True, True], [1.0, -np.inf, np.inf], mode=TrimmingOrderMode.SCORE_ASCENDING
    )
    np.testing.assert_array_equal(ordered, [[1], [0], [2]])


def test_make_box_lean_returns_the_box_when_every_inside_row_is_kept() -> None:
    """Leanness keeps the box when the removal order holds only kept rows."""
    box = Box([0.0], [1.0])
    # Slack 1 would otherwise move the faces onto the rows of the removal order.
    lean = make_box_lean([[0.2], [0.4]], [True, True], [0, 1], box, slack=1.0)
    np.testing.assert_array_equal(lean.as_array(), box.as_array())


def test_default_measure_of_an_unavailable_fraction_is_unweighted() -> None:
    """A viable fraction of None gives the plain volume, and a fraction of 0 gives zero."""
    box = Box([0.0, 0.0], [2.0, 3.0])
    assert box_measure_volume(box, None) == pytest.approx(6.0)
    assert box_measure_volume(box, 0.0) == 0.0
