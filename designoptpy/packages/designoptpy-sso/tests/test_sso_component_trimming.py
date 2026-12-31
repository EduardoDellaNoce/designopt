# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test component trimming, leanness trimming, and the rules that rank cuts and passes."""

from __future__ import annotations

import pickle
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import pytest
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.core.geometry import Box
from designoptpy.sso import (
    BoundingBoxRegion,
    BoxTrimmingControls,
    BoxTrimResult,
    CandidateRegion,
    ComponentLayout,
    ComponentSsoOptions,
    ComponentTrimmingControls,
    ComponentTrimResult,
    ConvexHullRegion,
    CornerRemovalRegion,
    CornerTrimmingOptions,
    CutDiagnostics,
    GeometryWorkPolicy,
    PlanarCut,
    PlanarRegion,
    PlanarTrimmingOptions,
    RegionClassification,
    RegionQuery,
    TrimmingPasses,
    balanced_component_choice,
    choose_component_trim_result,
    component_trimming_leanness,
    preserve_viable_cut_cost,
    sso_stochastic_options,
    trim_box,
    trim_components,
)
from designoptpy.sso.regions import GeometryUnavailableError
from designoptpy.sso.regions.base import TrimmingGeometryUnavailableError

_UNIT_REGION = PlanarRegion(Box(np.zeros(1), np.ones(1)))
_UNIT_LAYOUT = ComponentLayout((np.array([0]),), 1)


def test_local_exclusion_count_ignores_rows_already_outside_the_component() -> None:
    """A component gets no ranking credit for an excluded row that it already excludes."""
    layout = ComponentLayout((np.array([0]), np.array([1])), 2)
    bounds = Box([0], [1])
    regions = (
        PlanarRegion(bounds).initialize_from_box(bounds),
        PlanarRegion(bounds).initialize_from_box(Box([0.2], [1])),
    )
    # Both components can remove row 0, and only row 1 is viable. Row 2 already lies outside the
    # second interval [0.2, 1], so both proposals remove the same rows and the tie keeps the first
    # component.
    result = trim_components(
        np.array([[0.4, 0.4], [0.8, 0.8], [0.9, 0.1]]),
        np.array([False, True, False]),
        np.array([0, 2]),
        regions,
        layout,
        passes=TrimmingPasses.SINGLE,
    )
    assert [len(region.cuts) for region in result.regions] == [1, 0]


@pytest.mark.parametrize("pass_cap", [None, 3, 8])
def test_anchored_replay_preserves_complete_pass_choices(pass_cap: int | None) -> None:
    """Anchored passes that reuse an unanchored prefix keep the regions and cut history."""
    samples = np.random.default_rng(21).uniform(0, 1, (15, 2))
    viable = np.arange(15) < 5
    excluded = np.flatnonzero(~viable)
    order = np.column_stack((excluded, excluded[::-1]))
    regions = (PlanarRegion(Box([0], [1])), PlanarRegion(Box([0], [1])))
    layout = ComponentLayout(([0], [1]), 2)
    controls = ComponentTrimmingControls(maximum_passes=pass_cap)
    optimized = trim_components(
        samples,
        viable,
        order,
        regions,
        layout,
        passes=TrimmingPasses.FULL,
        controls=controls,
    )
    # Wrappers retain the mathematical rankings and request independent pass execution.
    reference = trim_components(
        samples,
        viable,
        order,
        regions,
        layout,
        passes=TrimmingPasses.FULL,
        controls=controls,
        cut_cost=lambda diagnostic: preserve_viable_cut_cost(diagnostic),
        component_choice=lambda diagnostic: balanced_component_choice(diagnostic),
    )
    np.testing.assert_array_equal(
        _inside(optimized.regions, layout, samples), _inside(reference.regions, layout, samples)
    )
    np.testing.assert_array_equal(optimized.component_measure, reference.component_measure)
    assert optimized.passes_completed == reference.passes_completed
    assert optimized.search_complete == reference.search_complete
    assert len(optimized.diagnostics) == len(reference.diagnostics)
    for actual, expected in zip(optimized.diagnostics, reference.diagnostics, strict=True):
        assert actual.component_index == expected.component_index
        assert actual.viable_inside == expected.viable_inside
        assert actual.excluded_inside == expected.excluded_inside


@pytest.mark.parametrize("passes", [TrimmingPasses.SINGLE, TrimmingPasses.FULL])
def test_builtin_cut_ranking_selects_the_cuts_of_the_ranking_loop(passes: TrimmingPasses) -> None:
    """The count-matrix cut ranking selects the same cuts, ties, and anchors as a ranking loop."""
    # Each pair of columns is one component. Row 3 combines the first component of row 8
    # and the second of row 2. Removing it sacrifices a viable row, with tied cut costs.
    rows = np.array(
        [
            [0.725, 0.725, 0.95, 0.05],
            [0.05, 0.275, 0.5, 0.5],
            [0.275, 0.725, 0.725, 0.275],
            [0.95, 0.725, 0.725, 0.275],
            [0.5, 0.5, 0.725, 0.95],
            [0.275, 0.275, 0.725, 0.725],
            [0.5, 0.725, 0.275, 0.275],
            [0.5, 0.725, 0.725, 0.95],
            [0.95, 0.725, 0.5, 0.5],
            [0.5, 0.5, 0.275, 0.725],
            [0.05, 0.5, 0.275, 0.725],
        ]
    )
    excluded = np.array([0, 3, 7, 10])
    viable = np.ones(len(rows), dtype=bool)
    viable[excluded] = False
    order = np.column_stack((excluded, excluded[::-1]))
    bounds = Box(np.zeros(2), np.ones(2))
    regions = (PlanarRegion(bounds), PlanarRegion(bounds))
    layout = ComponentLayout((np.array([0, 1]), np.array([2, 3])), 4)

    def cut_bits(cut: object) -> bytes | None:
        """Return the exact bits of a planar cut, or None for no cut."""
        if cut is None:
            return None
        assert isinstance(cut, PlanarCut)
        return cut.anchor.tobytes() + cut.inward_normal.tobytes()

    def recorded_trim(
        cut_cost: Callable[[CutDiagnostics], tuple[float, ...]],
    ) -> tuple[ComponentTrimResult, list[tuple[object, ...]]]:
        """Trim the grid rows and record the cuts and final counts of every pass."""
        passes_seen: list[tuple[object, ...]] = []

        def recording_choice(
            incumbent: ComponentTrimResult | None, candidate: ComponentTrimResult
        ) -> bool:
            """Record the candidate pass, then apply the built-in pass chooser."""
            passes_seen.append(
                (
                    tuple(cut_bits(cut) for cut in candidate.cuts),
                    candidate.final_viable_inside,
                    candidate.residual_exclusions,
                    candidate.final_nonexcluded_inside,
                )
            )
            return choose_component_trim_result(incumbent, candidate)

        result = trim_components(
            rows,
            viable,
            order,
            regions,
            layout,
            cut_cost=cut_cost,
            optimal_choice=recording_choice,
            passes=passes,
        )
        return result, passes_seen

    selected, selected_passes = recorded_trim(preserve_viable_cut_cost)
    # A wrapper of the same function makes the search rank every proposal in a loop.
    looped, looped_passes = recorded_trim(lambda diagnostic: preserve_viable_cut_cost(diagnostic))
    assert len(selected_passes) > 2
    assert selected_passes == looped_passes
    assert [cut_bits(cut) for cut in selected.cuts] == [cut_bits(cut) for cut in looped.cuts]
    assert [
        (item.component_index, cut_bits(item.cut), item.viable_inside, item.excluded_removed)
        for item in selected.diagnostics
    ] == [
        (item.component_index, cut_bits(item.cut), item.viable_inside, item.excluded_removed)
        for item in looped.diagnostics
    ]
    assert selected.residual_exclusions == looped.residual_exclusions
    # FULL passes of the built-in ranking resume anchored passes from the unanchored ones, so they
    # count less work.
    if passes is TrimmingPasses.SINGLE:
        assert selected.candidates_proposed == looped.candidates_proposed
        assert selected.candidates_completed == looped.candidates_completed
    else:
        # Compare passes with different tradeoffs between viable rows and residual exclusions.
        assert len({entry[1:3] for entry in selected_passes}) > 1


def _inside(
    regions: tuple[CandidateRegion, ...], layout: ComponentLayout, points: FloatArray
) -> BoolArray:
    """Return the mask of samples inside every component region of the product."""
    inside = np.ones(points.shape[0], dtype=bool)
    for region, indices in zip(regions, layout.indices, strict=True):
        inside &= region.classify(points[:, indices]).is_inside  # type: ignore[attr-defined]
    return inside


def _trim_box_order(order: ArrayLike) -> BoxTrimResult:
    """Trim a kept row 0.2 and a removable row 0.8 by box with the given order."""
    return trim_box([[0.2], [0.8]], [True, False], order, Box([0], [1]))


def _trim_components_order(order: ArrayLike) -> ComponentTrimResult:
    """Trim a kept row 0.2 and a removable row 0.8 by component with the given order."""
    return trim_components([[0.2], [0.8]], [True, False], order, (_UNIT_REGION,), _UNIT_LAYOUT)


def _leanness_order(order: ArrayLike) -> tuple[CandidateRegion, ...]:
    """Apply leanness to a kept row 0.2 and a removable row 0.8 with the given order."""
    return component_trimming_leanness(
        [[0.2], [0.8]], [True, False], order, _UNIT_LAYOUT, (_UNIT_REGION,)
    )


@pytest.mark.parametrize("operation", [_trim_box_order, _trim_components_order, _leanness_order])
@pytest.mark.parametrize("order", [[0.5], [1.0], [True], [2], [-1]])
def test_trimming_rejects_removal_indices_that_cannot_address_a_sample(
    operation: Callable[
        [ArrayLike], BoxTrimResult | ComponentTrimResult | tuple[CandidateRegion, ...]
    ],
    order: ArrayLike,
) -> None:
    """Fractional, floating, Boolean, negative, and out-of-range removal indices are rejected."""
    with pytest.raises(ValueError, match="order"):
        operation(order)


def test_invalid_empty_order_inputs_do_not_bypass_validation() -> None:
    """An empty removal order still rejects nonfinite samples and nonbinary masks."""
    layout = ComponentLayout(([0],), 1)
    region = PlanarRegion(Box([0], [1]))
    with pytest.raises(ValueError, match="finite"):
        trim_components([[np.nan]], [True], np.empty((0, 0), int), (region,), layout)
    with pytest.raises(ValueError, match="binary"):
        component_trimming_leanness([[0.2]], [2], [], layout, (region,))


def test_noop_component_trimming_measures_the_refreshed_uninitialized_region() -> None:
    """A no-op trim reports the measure of the refreshed region, not zero or a stale value."""
    region = PlanarRegion(Box([0], [1]))
    assert region.measure is None
    # The refresh generates the uninitialized region from its inside rows, so its envelope is
    # [0.25, 0.75] (candidate-regions:CR03), with exact length 0.5.
    result = trim_components(
        [[0.25], [0.75]],
        [True, True],
        np.empty((0, 1), dtype=int),
        [region],
        ComponentLayout((np.array([0]),), 1),
    )
    np.testing.assert_allclose(result.regions[0].sampling_box.as_array(), [[0.25], [0.75]])
    np.testing.assert_allclose(result.component_measure, [0.5], atol=1e-12)


def test_omitted_cut_history_keeps_the_generated_diagnostic_count() -> None:
    """Disabled cut-history retention keeps the diagnostic count and the trimmed geometry."""
    result = trim_components(
        [[0.2], [0.6], [0.8]],
        [True, False, False],
        [[1, 2], [2, 1]],
        (PlanarRegion(Box([0], [1])),),
        ComponentLayout(([0],), 1),
        passes="single",
        controls=ComponentTrimmingControls(retain_diagnostics=False),
    )
    assert result.diagnostics == ()
    assert result.diagnostics_generated >= 1
    assert result.regions[0].classify([[0.2]]).is_inside[0]
    assert result.final_viable_inside == 1


def test_trimming_reports_step_times_that_fit_in_the_call() -> None:
    """The propose, rank, and apply times are nonnegative and sum to at most the call time."""
    start = perf_counter()
    result = trim_components(
        [[0.2], [0.6], [0.8]],
        [True, False, False],
        [[1, 2], [2, 1]],
        (PlanarRegion(Box([0], [1])),),
        ComponentLayout(([0],), 1),
        passes="single",
    )
    elapsed = perf_counter() - start
    assert result.timings is not None
    steps = (result.timings.propose, result.timings.rank, result.timings.apply)
    assert all(step >= 0.0 for step in steps)
    assert result.timings.propose > 0.0
    assert sum(steps) <= elapsed


def test_cut_ranking_names_separate_product_and_component_nonexcluded_counts() -> None:
    """Cut ranking reads NumberInsideNotExclude per product and NumberNotExclude per component."""
    diagnostic = CutDiagnostics(0, None, 2, 0, 1, 5, (1.0, 1.0), component_nonexcluded_inside=3)
    criteria = ("NumberInsideNotExclude", "NumberNotExclude")
    assert preserve_viable_cut_cost(diagnostic, selection_criteria=criteria) == (5.0, 3.0)
    assert balanced_component_choice(diagnostic, selection_criteria=criteria) == (5.0, 3.0)


def test_component_chooser_uses_final_counts_independently_of_cut_history() -> None:
    """The pass chooser ranks final counts, so a longer cut history cannot outweigh them."""
    region = (PlanarRegion(Box([0], [1])),)
    diagnostic = CutDiagnostics(0, None, 2, 0, 1, 2, (1.0, 1.0))
    incumbent = ComponentTrimResult(
        region,
        np.array([1.0]),
        (None,),
        residual_exclusions=0,
        final_viable_inside=3,
        final_nonexcluded_inside=3,
    )
    candidate = ComponentTrimResult(
        region,
        np.array([1.0]),
        (None,),
        (diagnostic, diagnostic),
        residual_exclusions=0,
        final_viable_inside=2,
        final_nonexcluded_inside=2,
    )
    assert not choose_component_trim_result(incumbent, candidate)
    equivalent = ComponentTrimResult(
        region,
        np.array([1.0]),
        (None,),
        (diagnostic,),
        residual_exclusions=0,
        final_viable_inside=3,
        final_nonexcluded_inside=3,
    )
    assert not choose_component_trim_result(incumbent, equivalent)
    no_cut = trim_components([[0.2], [0.5]], [True, False], [], region, ComponentLayout(([0],), 1))
    assert no_cut.final_viable_inside == 1
    assert no_cut.final_nonexcluded_inside == 2


def test_pass_chooser_default_ranks_residual_exclusions_before_nonexcluded_rows() -> None:
    """Default and batch pass choice rank residual exclusions before extra nonexcluded rows."""
    region = (PlanarRegion(Box([0], [1])),)
    incumbent = ComponentTrimResult(
        region,
        np.array([1.0]),
        (None,),
        residual_exclusions=1,
        final_viable_inside=2,
        final_nonexcluded_inside=3,
    )
    candidate = ComponentTrimResult(
        region,
        np.array([1.0]),
        (None,),
        residual_exclusions=0,
        final_viable_inside=2,
        final_nonexcluded_inside=2,
    )
    # Both passes keep two viable rows. The candidate leaves no excluded row inside but keeps one
    # nonexcluded row fewer, so NumberInsideExclude prefers it. Without that criterion, the rule
    # keeps the incumbent.
    assert choose_component_trim_result(incumbent, candidate)
    assert choose_component_trim_result(
        incumbent,
        candidate,
        selection_criteria=("NumberInsideViable", "NumberInsideExclude", "NumberInsideNotExclude"),
    )
    assert not choose_component_trim_result(
        incumbent, candidate, selection_criteria=("NumberInsideViable", "NumberInsideNotExclude")
    )
    arguments = (
        [[0.1], [0.3], [0.6], [0.8], [0.9]],
        [True, True, False, False, False],
        [[2, 4], [3, 3], [4, 2]],
        (PlanarRegion(Box([0], [1])),),
        ComponentLayout(([0],), 1),
    )
    # Batch options pass the same chooser, so a batch run selects the same pass.
    batch_options = sso_stochastic_options("component", {}, optimal_choice_options={})
    assert isinstance(batch_options, ComponentSsoOptions)
    default = trim_components(*arguments)
    batch = trim_components(*arguments, optimal_choice=batch_options.optimal_choice)
    probes = [[0.1], [0.3], [0.45], [0.6], [0.8], [0.9]]
    np.testing.assert_array_equal(
        default.regions[0].classify(probes).is_inside,
        batch.regions[0].classify(probes).is_inside,
    )
    assert default.residual_exclusions == batch.residual_exclusions == 0


def test_volume_inside_viable_ranks_retained_viable_evidence() -> None:
    """``VolumeInsideViable`` prefers spread viable rows to a large region with one viable row."""
    region = (PlanarRegion(Box([0], [1])),)
    no_cut = trim_components([[0.2], [0.4], [0.6]], [True, False, True], [], region, _UNIT_LAYOUT)
    # Box length 0.4 of the viable rows 0.2 and 0.6, times the viable fraction 2/3 of the rows in
    # that box.
    assert no_cut.viable_volume == pytest.approx(0.4 * 2 / 3, abs=1e-12)
    # One viable row spans a box of zero width, so its viable volume is zero.
    large_single = ComponentTrimResult(
        region,
        np.array([1.0]),
        (None,),
        residual_exclusions=0,
        final_viable_inside=1,
        final_nonexcluded_inside=1,
        viable_volume=0.0,
    )
    small_spread = replace(
        large_single,
        component_measure=np.array([0.3]),
        final_viable_inside=2,
        final_nonexcluded_inside=2,
        viable_volume=0.2,
    )
    criteria = ("VolumeInsideViable",)
    assert choose_component_trim_result(large_single, small_spread, selection_criteria=criteria)
    assert not choose_component_trim_result(small_spread, large_single, selection_criteria=criteria)
    diagnostic = CutDiagnostics(0, None, 2, 0, 1, 2, (1.0, 1.0), viable_volume_source=0.25)
    assert preserve_viable_cut_cost(diagnostic, selection_criteria=criteria) == (0.25,)
    with pytest.raises(ValueError, match="VolumeInsideViable"):
        choose_component_trim_result(
            large_single, replace(small_spread, viable_volume=None), selection_criteria=criteria
        )


def test_anchored_pass_removes_the_rejected_row_when_every_cut_violates_the_anchor() -> None:
    """The anchor is relaxed when no cut can remove the rejected row and keep the anchor."""
    samples = np.array([[0.1], [0.3], [0.7], [0.9]])
    # The center-reference proposal is the only cut for the rejected row 0.3. It points toward the
    # viable centroid, so it also removes the viable anchor 0.1. A strict anchor rule would keep 0.3
    # and win the pass choice with three viable rows.
    region = PlanarRegion(
        Box([0.0], [1.0]), trimming_options=PlanarTrimmingOptions(reference_designs="center")
    )
    result = trim_components(
        samples,
        [True, False, True, True],
        [1],
        (region,),
        _UNIT_LAYOUT,
        passes=TrimmingPasses.FULL,
    )
    assert result.residual_exclusions == 0
    np.testing.assert_array_equal(
        _inside(result.regions, _UNIT_LAYOUT, samples), [False, False, True, True]
    )


def test_component_residual_indices_match_the_count() -> None:
    """The residual exclusion indices are the requested rows still inside the product."""
    layout = ComponentLayout((np.array([0]), np.array([1])), 2)
    bounds = Box(np.zeros(1), np.ones(1))
    regions = (
        PlanarRegion(bounds).initialize_from_box(bounds),
        PlanarRegion(bounds).initialize_from_box(bounds),
    )
    # Rejected row 2 coincides with viable row 3 and lies between viable rows 0 and 1. Membership
    # includes the boundary, so no cut can remove row 2. Row 4 can leave.
    samples = np.array([[0.2, 0.5], [0.8, 0.5], [0.5, 0.5], [0.5, 0.5], [0.9, 0.9]])
    order = np.array([2, 4])
    result = trim_components(
        samples,
        np.array([True, True, False, True, False]),
        order,
        regions,
        layout,
        passes=TrimmingPasses.SINGLE,
    )
    requested = np.zeros(len(samples), dtype=bool)
    requested[order] = True
    expected = np.flatnonzero(_inside(result.regions, layout, samples) & requested)
    assert result.residual_exclusion_indices is not None
    np.testing.assert_array_equal(result.residual_exclusion_indices, expected)
    np.testing.assert_array_equal(expected, [2])
    assert result.residual_exclusions == len(expected)
    assert result.all_requested_exclusions_removed is False


def test_every_pass_counts_the_rows_of_all_removal_orders_as_excluded() -> None:
    """Pass ranking counts the rows of all removal orders as excluded, not only its own."""
    samples = [[0.1], [0.3], [0.4], [0.8], [0.9]]
    # The orders [2] and [4] both keep viable rows 0 and 1. Only order [2] also removes row 2, so
    # NumberInsideExclude over the union {2, 4} prefers it. Counting only its own rows, each pass
    # would see no exclusion inside and keep row 2 as an extra nonexcluded row.
    result = trim_components(
        samples,
        [True, True, False, False, False],
        [[2, 4]],
        (PlanarRegion(Box([0], [1])),),
        ComponentLayout(([0],), 1),
        passes=TrimmingPasses.SINGLE,
    )
    np.testing.assert_array_equal(
        result.regions[0].classify(samples).is_inside, [True, True, False, False, False]
    )
    assert result.residual_exclusions == 0


def test_cut_diagnostics_call_a_measuring_function_once_on_first_read() -> None:
    """Cut diagnostics call a measuring function once, on the first measure read."""
    calls: list[None] = []

    def measures() -> tuple[float, float]:
        """Count the call and return the component measure 0.25 and the product measure 0.5."""
        calls.append(None)
        return (0.25, 0.5)

    diagnostic = CutDiagnostics(0, None, 1, 0, 1, 1, measures)
    assert calls == []
    assert diagnostic.total_measure == 0.5
    assert diagnostic.component_measure == 0.25
    assert diagnostic.total_measure == 0.5
    assert len(calls) == 1


def test_component_trim_result_survives_pickle_round_trip() -> None:
    """A pickled trim result keeps its class, geometry, cuts, and incomplete-search counts."""
    region = BoundingBoxRegion(Box([0], [1]), Box([0.2], [0.8]))
    result = ComponentTrimResult(
        (region,),
        np.array([0.6]),
        (None,),
        passes_completed=1,
        search_complete=False,
        residual_exclusions=2,
    )
    restored = pickle.loads(pickle.dumps(result))
    assert type(restored) is ComponentTrimResult
    np.testing.assert_allclose(restored.component_measure, [0.6], atol=1e-12)
    np.testing.assert_array_equal(
        restored.regions[0].classify([[0.1], [0.5], [0.9]]).is_inside, [False, True, False]
    )
    assert restored.cuts == (None,)
    assert restored.passes_completed == 1
    assert restored.search_complete is False
    assert restored.residual_exclusions == 2


def test_returned_cut_history_of_a_multipass_search_holds_measured_values() -> None:
    """Returned cut records hold finite measured values that survive a pickle round trip."""
    rng = np.random.default_rng(4)
    samples = rng.uniform(0.0, 1.0, (40, 2))
    viable = np.linalg.norm(samples - 0.5, axis=1) <= 0.35
    excluded = np.flatnonzero(~viable)
    order = np.column_stack((excluded, excluded[::-1]))
    regions = (PlanarRegion(Box([0], [1])), PlanarRegion(Box([0], [1])))
    layout = ComponentLayout(([0], [1]), 2)
    result = trim_components(samples, viable, order, regions, layout, passes=TrimmingPasses.FULL)
    assert result.passes_completed is not None and result.passes_completed > 2
    assert result.diagnostics
    # A cut record measures on first read, so the search must read the selected history before it
    # returns.
    for diagnostic in result.diagnostics:
        assert not callable(diagnostic.measures)
        assert not callable(diagnostic.viable_volume_source)
        assert np.all(np.isfinite(diagnostic.measures))
    restored = pickle.loads(pickle.dumps(result))
    assert [item.measures for item in restored.diagnostics] == [
        item.measures for item in result.diagnostics
    ]
    assert [item.viable_volume for item in restored.diagnostics] == [
        item.viable_volume for item in result.diagnostics
    ]


def test_trim_without_region_measures_returns_the_same_trim_with_nan_measures() -> None:
    """A trim with ``measure_regions=False`` gives the same trim and NaN component measures."""
    rng = np.random.default_rng(4)
    samples = rng.uniform(0.0, 1.0, (40, 2))
    viable = np.linalg.norm(samples - 0.5, axis=1) <= 0.35
    excluded = np.flatnonzero(~viable)
    order = np.column_stack((excluded, excluded[::-1]))
    regions = (PlanarRegion(Box([0], [1])), PlanarRegion(Box([0], [1])))
    layout = ComponentLayout(([0], [1]), 2)
    measured = trim_components(samples, viable, order, regions, layout)
    unmeasured = trim_components(
        samples,
        viable,
        order,
        regions,
        layout,
        controls=ComponentTrimmingControls(measure_regions=False),
    )
    assert np.all(np.isnan(unmeasured.component_measure))
    assert np.all(np.isfinite(measured.component_measure))
    np.testing.assert_array_equal(
        _inside(unmeasured.regions, layout, samples), _inside(measured.regions, layout, samples)
    )
    assert unmeasured.residual_exclusions == measured.residual_exclusions
    assert unmeasured.final_viable_inside == measured.final_viable_inside
    for first, second in zip(unmeasured.regions, measured.regions, strict=True):
        assert isinstance(first, PlanarRegion) and isinstance(second, PlanarRegion)
        assert [cut.anchor.tobytes() for cut in first.cuts] == [
            cut.anchor.tobytes() for cut in second.cuts
        ]


def test_component_cut_strategies_are_injectable_and_diagnosed() -> None:
    """Injected cut and component rankings decide which component is cut."""
    samples = np.array([[0.0, 0.0], [0.2, 0.2], [1.0, 0.8]])
    viable = np.array([True, True, False])
    regions = (
        PlanarRegion(Box(np.zeros(1), np.ones(1))),
        PlanarRegion(Box(np.zeros(1), np.ones(1))),
    )
    layout = ComponentLayout((np.array([0]), np.array([1])), 2)
    cost_calls: list[CutDiagnostics] = []
    choice_calls: list[CutDiagnostics] = []

    def cut_cost(diagnostic: CutDiagnostics) -> tuple[float, ...]:
        """Record the diagnostic; rank by exclusions removed, then by component measure."""
        cost_calls.append(diagnostic)
        return (float(diagnostic.excluded_removed), diagnostic.component_measure)

    def prefer_later_component(diagnostic: CutDiagnostics) -> tuple[float, ...]:
        """Record the diagnostic and rank a later component index higher."""
        choice_calls.append(diagnostic)
        return (float(diagnostic.component_index),)

    # Preferring the later component selects component 1, so only its geometry removes row 2.
    result = trim_components(
        samples,
        viable,
        np.array([2]),
        regions,
        layout,
        cut_cost=cut_cost,
        component_choice=prefer_later_component,
    )
    assert cost_calls
    assert choice_calls
    assert result.diagnostics[0].component_index == 1
    assert result.cuts[0] is None
    assert result.cuts[1] is not None
    np.testing.assert_array_equal(
        result.regions[0].classify(samples[:, [0]]).is_inside, [True, True, True]
    )
    np.testing.assert_array_equal(
        result.regions[1].classify(samples[:, [1]]).is_inside, [True, True, False]
    )
    assert result.residual_exclusions == 0


def test_region_owned_proposals_and_optimal_pass_selection_are_used() -> None:
    """Region-owned proposals and a custom pass selector decide the returned geometry."""

    class FixedCutRegion(PlanarRegion):
        """Return one of two known boundaries according to the rejected row."""

        def propose_trimming(
            self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
        ) -> tuple[BoolArray, tuple[PlanarCut, ...]]:
            """Propose boundary 0.6 for row 2, else 0.7, and remove the larger rows."""
            del is_keep
            boundary = 0.6 if remove_index == 2 else 0.7
            points = np.asarray(samples)
            cut = PlanarCut([boundary], [-1.0], [1.0])
            return (points[:, 0] > boundary)[:, None], (cut,)

    # The two cut geometries differ at 0.65, so the selector choice is observable there.
    for retain_large in (False, True):

        def optimal(
            incumbent: ComponentTrimResult | None,
            candidate: ComponentTrimResult,
            *,
            prefer_large: bool = retain_large,
        ) -> bool:
            """Accept a pass whose membership at 0.65 matches ``prefer_large``."""
            contains = bool(candidate.regions[0].classify([[0.65]]).is_inside[0])
            return incumbent is None or contains == prefer_large

        result = trim_components(
            [[0.1], [0.3], [0.8], [0.9]],
            [True, True, False, False],
            [[2, 3], [3, 2]],
            (FixedCutRegion(Box([0], [1])),),
            ComponentLayout(([0],), 1),
            optimal_choice=optimal,
            passes="single",
        )
        np.testing.assert_array_equal(
            result.regions[0]
            .classify([[0.1], [0.3], [0.65], [0.8]], include_bounding_box=False)
            .is_inside,
            [True, True, retain_large, False],
        )


def test_nonkeep_slack_evidence_can_prevent_target_removal() -> None:
    """Nonkeep slack evidence can put the boundary at the target, which then stays inside."""
    points = np.array([[0.2], [0.4], [0.8]])
    # With nonkeep rows in the slack, the target's own inclusive coordinate limits the boundary.
    region = PlanarRegion(
        Box([0.0], [1.0]),
        trimming_options=PlanarTrimmingOptions(consider_only_keep_in_slack=False, tolerance=0.0),
    )
    result = trim_components(
        points,
        [True, True, False],
        [2],
        (region,),
        ComponentLayout((np.array([0]),), 1),
        passes=TrimmingPasses.SINGLE,
    )
    np.testing.assert_array_equal(result.regions[0].classify(points).is_inside, [True] * 3)
    assert result.residual_exclusions == 1


@pytest.mark.parametrize("region_type", [PlanarRegion, CornerRemovalRegion])
def test_slack_one_does_not_commit_a_cut_that_keeps_its_target(
    region_type: type[PlanarRegion] | type[CornerRemovalRegion],
) -> None:
    """A full-slack planar or corner cut through the target is not committed as a removal."""
    options = (
        PlanarTrimmingOptions(trimming_slack=1.0)
        if region_type is PlanarRegion
        else CornerTrimmingOptions(trimming_slack=1.0)
    )
    region = region_type(Box([0.0], [1.0]), trimming_options=options)  # type: ignore[arg-type]
    points = np.array([[0.2], [0.4], [0.8]])
    # Slack 1 puts the inclusive boundary through the rejected row, which stays inside.
    result = trim_components(
        points,
        [True, True, False],
        [2],
        (region,),
        ComponentLayout((np.array([0]),), 1),
        passes=TrimmingPasses.SINGLE,
    )
    np.testing.assert_array_equal(result.regions[0].classify(points).is_inside, [True] * 3)
    assert result.residual_exclusions == 1
    assert result.cuts[0] is None


@dataclass(frozen=True)
class _UpperLimit:
    """One custom geometry description carrying a retained upper endpoint."""

    upper: float


@dataclass(frozen=True)
class _IntervalRegion:
    """Read-only custom interval candidate with object-owned proposal semantics."""

    bounds: Box
    upper: float = 1.0
    limits: tuple[float, ...] = (0.45, 0.7)

    @property
    def sampling_box(self) -> Box:
        """Return the active interval used by samplers."""
        return Box(self.bounds.lower, [self.upper])

    @property
    def measure(self) -> float:
        """Return the interval length."""
        return float(self.upper - self.bounds.lower[0])

    @property
    def definition(self) -> None:
        """Return None: this analytic interval has no sample-backed definition."""
        return None

    def classify(self, samples: ArrayLike) -> RegionClassification:
        """Classify rows against the inclusive interval, with score ``x - upper``."""
        points = np.asarray(samples, dtype=float)
        inside = (points[:, 0] >= self.bounds.lower[0]) & (points[:, 0] <= self.upper)
        return RegionClassification(inside, points[:, 0] - self.upper)

    def expanded(self, growth_rate: float) -> _IntervalRegion:
        """Return the interval with its upper endpoint grown and clipped to the domain."""
        return replace(self, upper=min(self.bounds.upper[0], self.upper + growth_rate))

    def initialize_from_box(self, initial_box: Box) -> _IntervalRegion:
        """Return the interval with the upper endpoint of the seed box."""
        return replace(self, upper=float(initial_box.upper[0]))

    def propose_trimming(
        self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
    ) -> tuple[BoolArray, tuple[_UpperLimit, ...]]:
        """Propose one cut per configured limit, removing the rows above it."""
        del remove_index, is_keep
        points = np.asarray(samples, dtype=float)
        information = tuple(_UpperLimit(limit) for limit in self.limits)
        return np.column_stack([points[:, 0] > cut.upper for cut in information]), information

    def apply_trimming(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike,
        information: Sequence[_UpperLimit],
        *,
        trial: bool = False,
    ) -> _IntervalRegion:
        """Return a copy with the upper endpoint lowered to the smallest limit."""
        del samples, is_inside, trial
        limits = [cut.upper for cut in information if isinstance(cut, _UpperLimit)]
        return replace(self, upper=min([self.upper, *limits]))

    def _normalized_upper(self) -> float:
        """Return the upper endpoint in domain-width units."""
        return float((self.upper - self.bounds.lower[0]) / self.bounds.lengths[0])

    def geometry_change(self, current: RegionQuery, *, policy: GeometryWorkPolicy) -> float:
        """Return the normalized endpoint displacement; raise ValueError for another domain."""
        if not isinstance(current, _IntervalRegion) or not np.array_equal(
            self.bounds.as_array(), current.bounds.as_array()
        ):
            raise ValueError("interval geometry domains must match")
        del policy
        return abs(self._normalized_upper() - current._normalized_upper())

    def is_geometry_subset_of(self, container: RegionQuery, *, policy: GeometryWorkPolicy) -> bool:
        """Return whether the endpoint is at most that of an interval on the same domain."""
        if not isinstance(container, _IntervalRegion) or not np.array_equal(
            self.bounds.as_array(), container.bounds.as_array()
        ):
            return False
        del policy
        return self._normalized_upper() <= container._normalized_upper()


@dataclass(frozen=True)
class _BelowTargetInterval(_IntervalRegion):
    """Interval that proposes one upper limit 0.05 below the target row."""

    def propose_trimming(
        self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
    ) -> tuple[BoolArray, tuple[_UpperLimit, ...]]:
        """Propose one limit 0.05 below the target, which removes the target and larger rows."""
        del is_keep
        points = np.asarray(samples, dtype=float)
        limit = _UpperLimit(float(points[remove_index, 0]) - 0.05)
        return (points[:, 0] > limit.upper)[:, None], (limit,)


@dataclass(frozen=True)
class _ReportedTrialInterval(_IntervalRegion):
    """Interval whose ``trial_membership`` returns a controlled false or malformed claim."""

    report_kind: str = "lying"

    def trial_membership(self, samples: ArrayLike, is_inside: ArrayLike) -> np.ndarray:
        """Return a lying, scalar, integer, or column claim for the three input rows."""
        del samples, is_inside
        if self.report_kind == "scalar":
            return np.array(False)
        if self.report_kind == "integer":
            return np.array([1, 1, 0])
        if self.report_kind == "column":
            return np.array([[True], [True], [False]])
        # For rows 0.2, 0.6, 0.8 and limit 0.45, the applied region keeps only 0.2. This false claim
        # also keeps 0.6.
        return np.array([True, True, False])


@pytest.mark.parametrize("retain_diagnostics", [False, True])
def test_selected_exact_trial_membership_must_match_the_full_apply(
    retain_diagnostics: bool,
) -> None:
    """A trial membership claim that the full apply contradicts raises, with or without history."""
    ranked_viable: list[int] = []

    def record_ranking(diagnostic: CutDiagnostics) -> tuple[float, ...]:
        """Record and rank the supplied cut's claimed viable count."""
        ranked_viable.append(diagnostic.viable_inside)
        return (float(diagnostic.viable_inside),)

    region = _ReportedTrialInterval(Box([0.0], [1.0]), limits=(0.45,))
    with pytest.raises(ValueError, match=r"trial_membership.*applied|applied.*trial_membership"):
        trim_components(
            [[0.2], [0.6], [0.8]],
            [True, True, False],
            [2],
            (region,),
            ComponentLayout(([0],), 1),
            passes="single",
            cut_cost=record_ranking,
            component_choice=record_ranking,
            controls=ComponentTrimmingControls(retain_diagnostics=retain_diagnostics),
        )
    assert ranked_viable == [2, 2]


@pytest.mark.parametrize("report_kind", ["scalar", "integer", "column"])
def test_trial_membership_requires_one_boolean_per_sample(report_kind: str) -> None:
    """Reject scalar, integer, and column claims before ranking the three sample rows."""
    region = _ReportedTrialInterval(Box([0.0], [1.0]), limits=(0.45,), report_kind=report_kind)
    with pytest.raises(ValueError, match="trial_membership"):
        trim_components(
            [[0.2], [0.6], [0.8]],
            [True, True, False],
            [2],
            (region,),
            ComponentLayout(([0],), 1),
            passes="single",
        )


@pytest.mark.parametrize("retain_diagnostics", [False, True])
def test_builtin_box_exact_trial_membership_keeps_the_full_apply_result(
    retain_diagnostics: bool,
) -> None:
    """Keep the applied box's actual labels and counts when its exact shortcut is correct."""
    points = np.array([[0.2], [0.6], [0.8]])
    bounds = Box([0.0], [1.0])
    result = trim_components(
        points,
        [True, True, False],
        [2],
        (BoundingBoxRegion(bounds).initialize_from_box(bounds),),
        ComponentLayout(([0],), 1),
        passes="single",
        controls=ComponentTrimmingControls(retain_diagnostics=retain_diagnostics),
    )
    np.testing.assert_array_equal(result.regions[0].classify(points).is_inside, [True, True, False])
    assert result.final_viable_inside == 2
    assert result.residual_exclusions == 0
    assert result.diagnostics_generated == 1
    if retain_diagnostics:
        assert result.diagnostics[-1].viable_inside == 2
        assert result.diagnostics[-1].excluded_removed == 1
    else:
        assert result.diagnostics == ()


def test_exact_proposal_mask_that_disagrees_with_the_applied_region_raises() -> None:
    """A proposal mask that removes a row the applied region keeps raises ValueError."""

    class BoundaryInterval(_IntervalRegion):
        """Use proposal masks with a boundary convention different from full apply."""

        @property
        def exact_proposal_masks(self) -> bool:
            """Rank proposal masks without calling the optional trial shortcut."""
            return True

        def propose_trimming(
            self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
        ) -> tuple[np.ndarray, tuple[_UpperLimit, ...]]:
            """Mark the boundary and larger coordinates outside in one removal column."""
            del remove_index, is_keep
            points = np.asarray(samples)
            return (points[:, 0] >= 0.6)[:, None], (_UpperLimit(0.6),)

        def trial_membership(self, samples: ArrayLike, is_inside: ArrayLike) -> np.ndarray:
            """Fail if this unused shortcut receives a provider query."""
            raise AssertionError("the exact proposal-mask path must not query trial_membership")

    # The mask labels the boundary row 0.6 outside, but the applied region includes it.
    points = np.array([[0.2], [0.6], [0.8]])
    with pytest.raises(ValueError, match="proposal masks"):
        trim_components(
            points,
            [True, True, False],
            [2],
            (BoundaryInterval(Box([0.0], [1.0])),),
            ComponentLayout(([0],), 1),
            passes="single",
        )


def test_one_trim_adds_one_to_the_redundancy_count() -> None:
    """A trim that accepts several cuts adds one to the redundancy count of the region."""
    # Rejected rows lie on different sides of the kept center row, so one pass accepts several cuts.
    points = np.array([[0.5, 0.5], [0.05, 0.5], [0.95, 0.5], [0.5, 0.05], [0.5, 0.45]])
    is_viable = [True, False, False, False, True]
    order = [[1, 3], [2, 2], [3, 1]]
    region = PlanarRegion(Box([0.0, 0.0], [1.0, 1.0]))
    start = region.generated(points[[0, 4]], envelope=Box([0.0, 0.0], [1.0, 1.0]))
    result = trim_components(
        points, is_viable, order, (start,), ComponentLayout(([0, 1],), 2), passes="full"
    )
    trimmed = result.regions[0]
    assert len(trimmed.cuts) >= 2
    assert trimmed.redundancy_check_count == 1
    assert result.residual_exclusions == 0


def test_exact_cut_tie_keeps_the_first_proposal() -> None:
    """An exact cut-ranking tie keeps the first proposal."""
    # Limits 0.7 and 0.45 both remove 0.8 and keep 0.2, so every count ties. 0.7 is first.
    result = trim_components(
        np.array([[0.2], [0.8]]),
        [True, False],
        [1],
        (_IntervalRegion(Box([0.0], [1.0]), limits=(0.7, 0.45)),),
        ComponentLayout((np.array([0]),), 1),
        passes=TrimmingPasses.SINGLE,
    )
    assert result.cuts == (_UpperLimit(0.7),)


def test_exact_component_tie_keeps_the_first_component() -> None:
    """An exact component-ranking tie keeps the first component, not the smaller endpoint."""
    bounds = Box([0.0], [1.0])
    # Each component removes only the target row. Component 0 owns variable 1 and wins, although
    # component 1 would keep the smaller endpoint of variable 0.
    result = trim_components(
        np.array([[0.2, 0.2], [0.8, 0.8]]),
        [True, False],
        [1],
        (_IntervalRegion(bounds, limits=(0.7,)), _IntervalRegion(bounds, limits=(0.45,))),
        ComponentLayout((np.array([1]), np.array([0])), 2),
        passes=TrimmingPasses.SINGLE,
    )
    assert result.cuts == (_UpperLimit(0.7), None)


def test_exact_pass_tie_keeps_the_first_pass() -> None:
    """An exact pass-ranking tie keeps the first removal order."""
    bounds = Box([0.0], [1.0])
    # Order (2, 1) cuts component 1 at 0.3 - 0.05 = 0.25. Order (1, 2) cuts component 0 at 0.25.
    # Both passes keep the viable row and remove both rejected rows.
    result = trim_components(
        np.array([[0.2, 0.2], [0.3, 0.9], [0.9, 0.3]]),
        [True, False, False],
        np.array([[2, 1], [1, 2]]),
        (_BelowTargetInterval(bounds), _BelowTargetInterval(bounds)),
        ComponentLayout((np.array([0]), np.array([1])), 2),
        passes=TrimmingPasses.SINGLE,
    )
    assert result.cuts[0] is None
    assert isinstance(result.cuts[1], _UpperLimit)
    assert result.cuts[1].upper == pytest.approx(0.25, abs=1e-12)
    assert result.residual_exclusions == 0


def test_custom_payload_trials_remain_independent_and_rank_by_observed_retention() -> None:
    """Custom trial cuts leave the source region unchanged and rank by retained rows."""
    points = np.array([[0.2], [0.6], [0.8]])
    region = _IntervalRegion(Box([0.0], [1.0]))
    # Limits 0.45 and 0.7 both remove 0.8. Only 0.7 also keeps 0.6.
    result = trim_components(
        points,
        [True, False, False],
        [2],
        (region,),
        ComponentLayout((np.array([0]),), 1),
        passes=TrimmingPasses.SINGLE,
    )
    np.testing.assert_array_equal(result.regions[0].classify(points).is_inside, [True, True, False])
    np.testing.assert_array_equal(region.classify(points).is_inside, [True, True, True])
    assert isinstance(result.cuts[0], _UpperLimit)


@pytest.mark.parametrize("selected_component", range(4))
def test_mixed_builtin_components_apply_the_selected_objects_geometry(
    selected_component: int,
) -> None:
    """Each built-in region type applies its own geometry when it wins component selection."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    regions = (
        PlanarRegion(bounds, trimming_options=PlanarTrimmingOptions(trimming_slack=0.1)),
        CornerRemovalRegion(
            bounds,
            trimming_options=CornerTrimmingOptions(corners_to_test="away", trimming_slack=0.8),
        ),
        BoundingBoxRegion(bounds, trimming_options=PlanarTrimmingOptions(trimming_slack=0.2)),
        ConvexHullRegion(bounds, trimming_options=PlanarTrimmingOptions(trimming_slack=0.9)),
    )
    regions = tuple(region.initialize_from_box(bounds) for region in regions)
    local = np.array([[0.2, 0.2], [0.2, 0.4], [0.4, 0.2], [0.9, 0.9]])
    points = np.tile(local, (1, 4))
    layout = ComponentLayout(tuple(np.array([2 * i, 2 * i + 1]) for i in range(4)), 8)
    result = trim_components(
        points,
        [True, True, True, False],
        [3],
        regions,
        layout,
        passes=TrimmingPasses.SINGLE,
        component_choice=lambda diagnostic: (
            float(diagnostic.component_index == selected_component),
        ),
    )
    for index, trial in enumerate(result.regions):
        np.testing.assert_array_equal(
            trial.classify(local).is_inside, [True, True, True, index != selected_component]
        )
    for original in regions:
        np.testing.assert_array_equal(original.classify(local).is_inside, [True] * 4)
    assert result.residual_exclusions == 0


def test_component_ranking_uses_the_refreshed_peer_region_measure() -> None:
    """Component ranking uses the measure of a refreshed peer region, not a stale one."""
    bounds = Box([0.0], [1.0])
    box = BoundingBoxRegion(bounds).initialize_from_box(bounds)
    hull = ConvexHullRegion(bounds)
    points = np.array([[0.2, 0.2], [0.4, 0.4], [0.8, 0.8]])
    result = trim_components(
        points,
        [True, True, False],
        [2],
        (box, hull),
        ComponentLayout((np.array([0]), np.array([1])), 2),
        passes=TrimmingPasses.SINGLE,
        component_choice=lambda diagnostic: (-diagnostic.total_measure,),
    )
    # The refreshed hull spans 0.6. Cutting the box gives product .2*.6=.12; cutting the hull
    # gives 1*.2=.2.
    np.testing.assert_array_equal(
        result.regions[0].classify(points[:, [0]]).is_inside, [True, True, False]
    )
    np.testing.assert_array_equal(
        result.regions[1].classify(points[:, [1]]).is_inside, [True, True, True]
    )
    np.testing.assert_allclose(result.component_measure, [0.2, 0.6], atol=1e-12)
    assert hull.measure is None
    np.testing.assert_array_equal(box.classify([[0.0], [1.0]]).is_inside, [True, True])


@pytest.mark.parametrize("custom_cost", [False, True])
def test_unavailable_component_preserves_complete_product_viability(custom_cost: bool) -> None:
    """Cut ranking keeps the viable product designs, not only viable component rows."""
    domain = Box([-3], [4])
    trimming_options = PlanarTrimmingOptions(reference_designs="center", normalize_variables=False)
    regions = (
        PlanarRegion(domain, sampling_bounds=Box([-1], [1]), trimming_options=trimming_options),
        PlanarRegion(domain, sampling_bounds=domain, trimming_options=trimming_options),
        PlanarRegion(domain, sampling_bounds=domain, trimming_options=trimming_options),
    )
    points = np.array(
        [[0, 0, 0], [0, -1, -1], [0, 3, -1], [0, 3, 3], [0, 3, 3], [2, -2, 3], [2, -2, 3]],
        dtype=float,
    )

    criteria = {}
    if custom_cost:
        criteria["component_choice"] = lambda diagnostic: (
            float(diagnostic.viable_inside),
            float(diagnostic.excluded_removed),
        )
    result = trim_components(
        points,
        [False, True, True, True, True, True, True],
        [0],
        regions,
        ComponentLayout(([0], [1], [2]), 3),
        passes="single",
        **criteria,
    )
    inside = np.logical_and.reduce(
        [
            region.classify(points[:, indices]).is_inside
            for region, indices in zip(result.regions, ([0], [1], [2]), strict=True)
        ]
    )
    np.testing.assert_array_equal(inside, [False, False, True, True, True, False, False])


def test_bounded_trim_search_reports_incompleteness() -> None:
    """A pass-limited trim reports an incomplete search and its residual exclusions."""

    class NoProposalRegion(PlanarRegion):
        """Model a region whose excluded point has no admissible geometric update."""

        def propose_trimming(
            self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
        ) -> tuple[BoolArray, tuple[PlanarCut, ...]]:
            """Return no proposals, with one removal-mask row per sample."""
            del remove_index, is_keep
            return np.empty((len(np.asarray(samples)), 0), dtype=bool), ()

    box = trim_box(
        [[0.2], [0.5], [0.8]],
        [True, False, True],
        [[1, 1]],
        Box([0], [1]),
        controls=BoxTrimmingControls(maximum_passes=1),
    )
    assert box.passes_completed == 1 and not box.search_complete
    component = trim_components(
        [[0.2], [0.8]],
        [True, False],
        [[1, 1]],
        (NoProposalRegion(Box([0], [1])),),
        ComponentLayout(([0],), 1),
        controls=ComponentTrimmingControls(maximum_passes=1),
    )
    assert not component.search_complete and component.residual_exclusions == 1


class _UnavailableTrialRegion(PlanarRegion):
    """Controlled region with available proposal masks and unavailable individual trials."""

    def apply_trimming(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike,
        information: Sequence[PlanarCut],
        *,
        trial: bool = False,
    ) -> PlanarRegion:
        """Refresh evidence normally, but raise TrimmingGeometryUnavailableError for a cut."""
        if information:
            raise TrimmingGeometryUnavailableError("controlled individual trial geometry")
        return super().apply_trimming(samples, is_inside, information, trial=trial)


def test_unavailable_individual_trials_do_not_certify_complete_trim_or_leanness() -> None:
    """Unavailable trial geometry makes the trim incomplete and makes leanness raise."""
    points = np.array([[0.2, 0.2], [0.8, 0.8]])
    regions = (_UnavailableTrialRegion(Box([0.0], [1.0])), BoundingBoxRegion(Box([0.0], [1.0])))
    layout = ComponentLayout(([0], [1]), 2)
    # The planar region ranks from its mask, so its unavailable update runs only for the selected
    # pass, and the row stays inside.
    trimmed = trim_components(
        points, [True, False], [1], regions, layout, passes=TrimmingPasses.SINGLE
    )
    assert trimmed.search_complete is False
    assert trimmed.residual_exclusions == 1
    assert any(
        not item.complete and item.change is None for item in trimmed.trimming_geometry_evidence
    )
    # The tuple-only leanness interface cannot return incomplete evidence, so it raises.
    with pytest.raises(TrimmingGeometryUnavailableError):
        component_trimming_leanness(points, [True, False], [1], layout, regions)


def test_rank_deficient_hull_trials_are_rejected_without_an_incomplete_trim_or_leanness() -> None:
    """Rank-deficient hull trials are rejected and counted, not reported as unavailable."""
    # Only row 0 is viable, and row 1 is the target. Each hull proposal that removes the target also
    # removes one more row, so its trial keeps two rows: a segment of zero measure. The box cut
    # removes the target, so the search is complete.
    hull_rows = np.array([[0.5, 0.5], [0.9, 0.9], [0.1, 0.9], [0.9, 0.1]])
    points = np.column_stack(([0.2, 1.0, 0.3, 0.4], hull_rows))
    viable = np.array([True, False, False, False])
    unit = Box(np.zeros(1), np.ones(1))
    box = BoundingBoxRegion(unit).initialize_from_box(unit)
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    hull = ConvexHullRegion.fit(Box(np.zeros(2), np.ones(2)), corners, np.ones(4, dtype=bool))
    layout = ComponentLayout((np.array([0]), np.array([1, 2])), 3)
    trimmed = trim_components(
        points, viable, [1], (box, hull), layout, passes=TrimmingPasses.SINGLE
    )
    assert trimmed.search_complete is True
    assert trimmed.residual_exclusions == 0
    assert trimmed.rank_deficient_trials == 2
    assert trimmed.trimming_geometry_evidence == ()
    lean = component_trimming_leanness(points, viable, [1], layout, (box, hull))
    assert np.all(lean[1].classify(hull_rows).is_inside)


class _FailingTrialHull(ConvexHullRegion):
    """Controlled hull whose proposal trials fail although their evidence spans the plane."""

    def apply_trimming(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike,
        information: Sequence[object],
        *,
        trial: bool = False,
    ) -> ConvexHullRegion:
        """Refresh evidence normally, but raise the parent unavailable error for a cut."""
        if information:
            # The parent class of the rank-deficient error stands for a fit failure on full-rank
            # evidence.
            raise TrimmingGeometryUnavailableError("controlled full-rank fit failure")
        return super().apply_trimming(samples, is_inside, information, trial=trial)


def test_hull_trial_failure_on_full_rank_evidence_stays_unavailable() -> None:
    """A hull trial that fails on full-rank evidence still makes the search incomplete."""
    # The rows of the rank-deficient hull test plus one viable row, so each hull trial keeps three
    # rows that span the plane.
    hull_rows = np.array([[0.5, 0.5], [0.9, 0.9], [0.1, 0.9], [0.9, 0.1], [0.6, 0.4]])
    points = np.column_stack(([0.2, 1.0, 0.3, 0.4, 0.1], hull_rows))
    viable = np.array([True, False, False, False, True])
    unit = Box(np.zeros(1), np.ones(1))
    box = BoundingBoxRegion(unit).initialize_from_box(unit)
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    hull = _FailingTrialHull.fit(Box(np.zeros(2), np.ones(2)), corners, np.ones(4, dtype=bool))
    layout = ComponentLayout((np.array([0]), np.array([1, 2])), 3)
    trimmed = trim_components(
        points, viable, [1], (box, hull), layout, passes=TrimmingPasses.SINGLE
    )
    assert trimmed.residual_exclusions == 0
    assert trimmed.search_complete is False
    assert trimmed.rank_deficient_trials == 0
    assert [item.status for item in trimmed.trimming_geometry_evidence] == [
        "arithmetic-unavailable"
    ]


def test_single_pass_in_one_order_runs_each_distinct_hull_trial_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single pass in one removal order runs each distinct hull trial fit once."""
    calls: list[tuple[int, bytes]] = []
    original = ConvexHullRegion.apply_trimming

    def recorded(
        self: ConvexHullRegion,
        samples: ArrayLike,
        is_inside: ArrayLike,
        information: Sequence[object],
        *,
        trial: bool = False,
    ) -> ConvexHullRegion:
        """Record the region and labels of each trial fit, then run the original update."""
        if trial:
            calls.append((id(self), np.asarray(is_inside, dtype=bool).tobytes()))
        return original(self, samples, is_inside, information, trial=trial)

    monkeypatch.setattr(ConvexHullRegion, "apply_trimming", recorded)
    # Several proposals of the pass retain the same labels of one region, so trials repeat.
    rng = np.random.default_rng(1)
    samples = rng.uniform(-1.0, 1.0, (30, 4))
    viable = np.sum(samples**2, axis=1) <= 1.5
    rejected = np.flatnonzero(~viable)
    order = rejected[np.argsort(np.sum(samples[rejected] ** 2, axis=1))][:, None]
    domain = Box(np.full(2, -1.0), np.full(2, 1.0))
    start = Box(np.full(2, -0.95), np.full(2, 0.95))
    regions = tuple(ConvexHullRegion(domain).initialize_from_box(start) for _ in range(2))
    layout = ComponentLayout((np.array([0, 1]), np.array([2, 3])), 4)
    trimmed = trim_components(samples, viable, order, regions, layout, passes=TrimmingPasses.SINGLE)
    assert trimmed.search_complete is True
    assert calls
    assert len(calls) == len(set(calls))


@pytest.mark.parametrize("fast_trial_membership", [False, True])
def test_numerically_flat_hull_trial_is_rejected_also_with_trial_shortcuts(
    fast_trial_membership: bool,
) -> None:
    """A hull trial that is rank-deficient by rounding is rejected, also with trial shortcuts."""
    # The kept hull rows a (100 times), b, and c form a triangle of height 2.2e-15. The rank
    # tolerance of numpy.linalg.matrix_rank scales with the row count, so the rank test of the full
    # trial on 102 rows (tolerance about 1e-14) fails. The single-fit shortcut fits the three unique
    # rows (tolerance about 3e-16) but also applies the full rank test, so it gives no membership.
    repeated = 100
    a, b, c, d = [0.2, 0.5], [0.8, 0.5], [0.5, 0.5 + 2.2e-15], [0.9, 0.9]
    hull_rows = np.array([a] * repeated + [b, c, d])
    points = np.column_stack((np.r_[np.linspace(0.0, 0.5, repeated), 0.5, 0.5, 1.0], hull_rows))
    viable = np.r_[np.ones(repeated + 2, dtype=bool), False]
    unit = Box(np.zeros(1), np.ones(1))
    box = BoundingBoxRegion(unit).initialize_from_box(unit)
    hull = ConvexHullRegion.fit(Box(np.zeros(2), np.ones(2)), [a, b, c, d], np.ones(4, dtype=bool))
    assert hull.fast_trial_membership is False
    hull = replace(hull, fast_trial_membership=fast_trial_membership)
    layout = ComponentLayout((np.array([0]), np.array([1, 2])), 3)
    # The box component removes d with the same counts, so it performs the cut.
    trimmed = trim_components(
        points, viable, [repeated + 2], (box, hull), layout, passes=TrimmingPasses.SINGLE
    )
    assert trimmed.residual_exclusions == 0
    assert np.all(trimmed.regions[1].classify(hull_rows).is_inside)
    assert trimmed.search_complete is True
    assert trimmed.rank_deficient_trials > 0
    assert trimmed.shortcut_trials == 0
    assert trimmed.trimming_geometry_evidence == ()


@pytest.mark.parametrize("fast_trial_membership", [False, True])
def test_hull_trial_without_a_measure_keeps_its_membership(fast_trial_membership: bool) -> None:
    """A hull trial whose physical volume underflows ranks by its membership, without a measure."""
    width = 1e-155
    corners = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]) * width
    bounds = Box(np.zeros(2), np.full(2, width))
    hull = ConvexHullRegion.fit(
        bounds,
        corners,
        np.ones(4, dtype=bool),
        normalize_variables=True,
        fast_trial_membership=fast_trial_membership,
    )
    spacing = 1e-8
    local = np.array([[0.2, 0.2], [0.2 + spacing, 0.2], [0.2, 0.2 + spacing], [1.0, 1.0]]) * width
    labels = np.array([True, True, True, False])
    # The physical facet coefficients stay finite (about 1e155), but the physical triangle area,
    # about 5e-327, underflows to zero.
    trial = hull.apply_trimming(local, labels, (), trial=True)
    assert trial.measure is None
    assert np.array_equal(trial.classify(local).is_inside, labels)
    points = np.column_stack(([0.0, 0.0, 0.0, 1.0], local))
    unit = Box(np.zeros(1), np.ones(1))
    box = BoundingBoxRegion(unit).initialize_from_box(unit)
    layout = ComponentLayout((np.array([0]), np.array([1, 2])), 3)
    trimmed = trim_components(
        points, labels, [3], (box, hull), layout, passes=TrimmingPasses.SINGLE
    )
    assert trimmed.search_complete is True
    assert trimmed.residual_exclusions == 0
    assert trimmed.trimming_geometry_evidence == ()
    # As the only component, the hull is cut, and the returned region has no measure.
    with pytest.raises(GeometryUnavailableError) as caught:
        trim_components(
            local,
            labels,
            [3],
            (hull,),
            ComponentLayout((np.array([0, 1]),), 2),
            passes=TrimmingPasses.SINGLE,
        )
    assert caught.value.status == "arithmetic-unavailable"


@dataclass(frozen=True, slots=True, eq=False)
class _UnavailableStatusRegion(PlanarRegion):
    """Controlled proposal or trial failure with an explicit unavailable reason."""

    unavailable_status: str = "work-limit"
    unavailable_stage: str = "proposal"

    def propose_trimming(
        self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
    ) -> tuple[BoolArray, tuple[PlanarCut, ...]]:
        """Raise the configured status at the proposal stage, or propose normal planar cuts."""
        if self.unavailable_stage == "proposal":
            raise GeometryUnavailableError("controlled proposal", status=self.unavailable_status)
        return PlanarRegion.propose_trimming(self, samples, remove_index, is_keep)

    def apply_trimming(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike,
        information: Sequence[PlanarCut],
        *,
        trial: bool = False,
    ) -> PlanarRegion:
        """Raise the configured status for a trial cut at the trial stage, or update normally."""
        if information and self.unavailable_stage == "trial":
            raise GeometryUnavailableError("controlled trial", status=self.unavailable_status)
        return PlanarRegion.apply_trimming(self, samples, is_inside, information, trial=trial)


@pytest.mark.parametrize("stage", ["proposal", "trial"])
@pytest.mark.parametrize("resource_first", [False, True])
def test_distinct_unavailable_causes_survive_trim_and_leanness_collection(
    stage: str, resource_first: bool
) -> None:
    """Each distinct unavailable cause is reported once, in either discovery order."""
    statuses = ("work-limit", "arithmetic-unavailable")
    if not resource_first:
        statuses = statuses[::-1]
    points = np.array([[0.2, 0.2, 0.2], [0.8, 0.8, 0.8]])
    regions = tuple(
        _UnavailableStatusRegion(
            Box([0.0], [1.0]), unavailable_status=status, unavailable_stage=stage
        )
        for status in (*statuses, statuses[0])
    )
    layout = ComponentLayout(([0], [1], [2]), 3)
    trimmed = trim_components(
        points, [True, False], [1], regions, layout, passes=TrimmingPasses.SINGLE
    )
    assert trimmed.search_complete is False
    assert trimmed.residual_exclusions == 1
    # Mask ranking applies only the selected cut, so the trial stage meets the first cause only.
    causes = statuses if stage == "proposal" else statuses[:1]
    for status in causes:
        assert sum(item.status == status for item in trimmed.trimming_geometry_evidence) == 1
    assert all(
        item.change is None and not item.complete for item in trimmed.trimming_geometry_evidence
    )
    # The tuple-only leanness interface reports any unavailable cause by raising.
    with pytest.raises(TrimmingGeometryUnavailableError):
        component_trimming_leanness(points, [True, False], [1], layout, regions)


@pytest.mark.parametrize("initialize", [False, True])
@pytest.mark.parametrize("lean", [False, True])
def test_no_exclusion_refresh_keeps_box_endpoints_and_retains_new_evidence(
    initialize: bool, lean: bool
) -> None:
    """A no-cut refresh keeps the box envelope and adds the evaluated rows as evidence."""
    bounds = Box([0.0], [1.0])
    source = (
        BoundingBoxRegion(bounds).initialize_from_box(bounds)
        if initialize
        else BoundingBoxRegion(bounds, bounds)
    )
    samples = np.array([[0.25], [0.75]])
    layout = ComponentLayout(([0],), 1)
    if lean:
        refreshed = component_trimming_leanness(samples, [True, True], [], layout, (source,))[0]
    else:
        result = trim_components(samples, [True, True], [], (source,), layout)
        refreshed = result.regions[0]
        assert result.passes_completed == 0
        assert result.residual_exclusions == 0
    np.testing.assert_allclose(refreshed.box.as_array(), [[0.0], [1.0]], atol=1e-12)
    np.testing.assert_allclose(source.box.as_array(), [[0.0], [1.0]], atol=1e-12)
    assert refreshed.definition is not None
    for point in ([0.25], [0.75]):
        matching = np.all(
            np.isclose(refreshed.definition.samples, point, rtol=0, atol=1e-12), axis=1
        )
        assert np.any(matching)
        assert np.all(refreshed.definition.is_inside[matching])
    if initialize:
        np.testing.assert_allclose(source.definition.samples, [[0.0], [1.0]], atol=1e-12)
    else:
        assert source.definition is None


def test_untouched_grown_box_keeps_growth_when_evidence_is_interior() -> None:
    """A no-cut refresh with interior rows keeps an earlier box growth."""
    bounds = Box([0.0], [1.0])
    source = BoundingBoxRegion(bounds).initialize_from_box(Box([0.2], [0.8]))
    grown = source.expanded(0.2)
    result = trim_components(
        [[0.25], [0.75]], [True, True], [], (grown,), ComponentLayout(([0],), 1)
    )
    np.testing.assert_allclose(result.regions[0].box.as_array(), [[0.0], [1.0]], atol=1e-12)
    np.testing.assert_allclose(source.box.as_array(), [[0.2], [0.8]], atol=1e-12)
    for endpoint in ([0.0], [1.0]):
        matching = np.all(
            np.isclose(grown.definition.samples, endpoint, rtol=0, atol=1e-12), axis=1
        )
        assert np.any(matching)
        assert np.all(grown.definition.is_inside[matching])


def test_untouched_refresh_keeps_an_underfit_hull_and_updates_its_box_peer() -> None:
    """A no-cut refresh keeps an underfit hull seed and still refreshes its box peer."""
    bounds = Box([0.0], [1.0])
    box = BoundingBoxRegion(bounds).initialize_from_box(bounds)
    hull = ConvexHullRegion(Box([0.0, 0.0], [1.0, 1.0]))
    # Two collinear rows cannot fit a two-dimensional hull.
    samples = np.array([[0.25, 0.25, 0.25], [0.75, 0.75, 0.75]])
    result = trim_components(
        samples,
        [True, True],
        [],
        (box, hull),
        ComponentLayout(([0], [1, 2]), 3),
    )
    assert result.regions[0].definition is not None
    np.testing.assert_allclose(result.regions[0].sampling_box.as_array(), [[0.0], [1.0]])
    for point in ([0.25], [0.75]):
        matching = np.all(
            np.isclose(result.regions[0].definition.samples, point, rtol=0, atol=1e-12), axis=1
        )
        assert np.any(matching)
        assert np.all(result.regions[0].definition.is_inside[matching])
    assert result.regions[1].definition is None
    assert result.regions[1].measure is None
    np.testing.assert_array_equal(
        result.regions[1].classify(samples[:, [1, 2]]).is_inside, [True, True]
    )


class _NoProposalRegion(PlanarRegion):
    """Planar candidate that offers no removal while keeping normal evidence ingestion."""

    def propose_trimming(
        self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
    ) -> tuple[BoolArray, tuple[PlanarCut, ...]]:
        """Return no proposals, with one removal-mask row per sample."""
        del remove_index, is_keep
        return np.empty((len(np.asarray(samples)), 0), dtype=bool), ()


def test_no_proposal_result_still_retains_evaluated_component_evidence() -> None:
    """A component with no proposals keeps its geometry and records the evaluated rows."""
    source = _NoProposalRegion(Box([0.0], [1.0]))
    samples = np.array([[0.1], [0.4], [0.8]])
    result = trim_components(
        samples, [True, False, False], [2, 1], (source,), ComponentLayout(([0],), 1)
    )
    assert result.residual_exclusions == 2
    assert result.regions[0].definition is not None
    np.testing.assert_allclose(
        np.sort(result.regions[0].definition.samples[:, 0]), [0.1, 0.4, 0.8], atol=1e-12
    )
    np.testing.assert_array_equal(result.regions[0].classify(samples).is_inside, [True, True, True])
    assert source.definition is None


class _MembershipChangingRefreshRegion(PlanarRegion):
    """Candidate whose update with empty supporting data changes an observed membership."""

    def apply_trimming(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike,
        information: Sequence[PlanarCut],
        *,
        trial: bool = False,
    ) -> PlanarRegion:
        """Return the interval [0.6, 1], which drops a previously inside row."""
        del samples, is_inside, information, trial
        return self.initialize_from_box(Box([0.6], [1.0]))


def test_untouched_refresh_rejects_changes_to_observed_membership() -> None:
    """A no-cut refresh cannot change the membership of rows that no cut removed."""
    source = _MembershipChangingRefreshRegion(Box([0.0], [1.0]))
    result = trim_components([[0.2], [0.8]], [True, True], [], (source,), _UNIT_LAYOUT)
    refreshed = result.regions[0]
    np.testing.assert_array_equal(refreshed.classify([[0.2], [0.8]]).is_inside, [True, True])
    assert refreshed.definition is None


@pytest.mark.parametrize("region_type", [BoundingBoxRegion, ConvexHullRegion])
def test_combined_sample_backed_leanness_preserves_global_kept_designs(
    region_type: type[BoundingBoxRegion] | type[ConvexHullRegion],
) -> None:
    """Box and hull leanness keeps the kept triangle and removes the upper-corner rows."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    region = region_type(bounds).initialize_from_box(bounds)
    points = np.array([[0.2, 0.2], [0.2, 0.4], [0.4, 0.2], [0.9, 0.9], [0.55, 0.55]])
    trimmed = component_trimming_leanness(
        points,
        [True, True, True, False, False],
        [3, 4],
        ComponentLayout((np.array([0, 1]),), 2),
        (region,),
    )
    np.testing.assert_array_equal(trimmed[0].classify(points).is_inside, [True] * 3 + [False] * 2)
    np.testing.assert_array_equal(region.classify(points).is_inside, [True] * 5)


def test_no_safe_cut_applies_no_trimming() -> None:
    """Leanness keeps every row and records evidence when no cut is safe for kept rows."""

    # The rejected sample sits between the two kept samples, so every
    # half-space that removes it also removes one of them.
    points = np.array([[0.2], [0.8], [0.5]])
    is_keep = np.array([True, True, False])
    trimmed = component_trimming_leanness(
        points,
        is_keep,
        np.array([2]),
        _UNIT_LAYOUT,
        (_UNIT_REGION,),
    )
    np.testing.assert_array_equal(
        _inside(trimmed, _UNIT_LAYOUT, points),
        np.array([True, True, True]),
    )
    refreshed = trimmed[0]
    np.testing.assert_allclose(refreshed.bounds.as_array(), [[0.0], [1.0]], atol=1e-12)
    assert refreshed.definition is not None
    for point in ([0.2], [0.5], [0.8]):
        matching = np.all(
            np.isclose(refreshed.definition.samples, point, rtol=0, atol=1e-12), axis=1
        )
        assert np.any(matching)
        assert np.all(refreshed.definition.is_inside[matching])
    assert _UNIT_REGION.definition is None
    np.testing.assert_array_equal(
        _UNIT_REGION.classify([[0.0], [0.5], [1.0]]).is_inside,
        [True, True, True],
    )


def test_kept_samples_survive_while_removable_samples_are_trimmed() -> None:
    """Leanness removes only the rejected rows that a cut safe for kept rows can remove."""

    # Row 3 lies beyond every kept sample and can be cut away; row 2 is
    # again enclosed by kept samples and must therefore survive.
    points = np.array([[0.2], [0.8], [0.5], [0.95]])
    is_keep = np.array([True, True, False, False])
    trimmed = component_trimming_leanness(
        points,
        is_keep,
        np.array([2, 3]),
        _UNIT_LAYOUT,
        (_UNIT_REGION,),
    )
    inside = _inside(trimmed, _UNIT_LAYOUT, points)
    assert np.all(inside[is_keep])
    np.testing.assert_array_equal(inside, np.array([True, True, True, False]))


def test_kept_samples_survive_across_multiple_components() -> None:
    """Leanness over several components keeps every globally kept design."""

    layout = ComponentLayout((np.array([0]), np.array([1])), 2)
    regions = (_UNIT_REGION, PlanarRegion(Box(np.zeros(1), np.ones(1))))
    points = np.array([[0.2, 0.2], [0.8, 0.8], [0.5, 0.5], [0.95, 0.95]])
    is_keep = np.array([True, True, False, False])
    trimmed = component_trimming_leanness(
        points,
        is_keep,
        np.array([2, 3]),
        layout,
        regions,
    )
    inside = _inside(trimmed, layout, points)
    assert np.all(inside[is_keep])
    np.testing.assert_array_equal(inside, np.array([True, True, True, False]))


def test_default_planar_trimming_keeps_viable_rows_and_reports_the_applied_region() -> None:
    """Default planar trimming keeps viable rows, and its last diagnostic measures the result."""
    # A 7 x 7 grid on [-1, 1]^2. The viable rows lie in the disc of radius 0.6.
    bounds = Box([-1.0, -1.0], [1.0, 1.0])
    unit = np.stack(np.meshgrid(*[np.linspace(0.0, 1.0, 7)] * 2), axis=-1).reshape(-1, 2)
    points = bounds.interpolate(unit)
    viable = np.linalg.norm(points, axis=1) <= 0.6
    layout = ComponentLayout((np.array([0, 1]),), 2)
    result = trim_components(
        points,
        viable,
        np.flatnonzero(~viable),
        (PlanarRegion(bounds).initialize_from_box(bounds),),
        layout,
        passes=TrimmingPasses.SINGLE,
    )
    inside = _inside(result.regions, layout, points)
    assert np.all(inside[viable])
    assert result.residual_exclusions == np.count_nonzero(inside & ~viable)
    assert result.residual_exclusions < np.count_nonzero(~viable)
    # Cuts are ranked on trial copies and applied again, so the last diagnostic must measure the
    # returned region.
    assert result.diagnostics[-1].component_measure == pytest.approx(
        result.component_measure[0], rel=1e-12
    )


def test_empty_order_retains_observed_geometry_and_ingests_evidence() -> None:
    """Empty-order leanness keeps geometry, records evidence, and leaves the source unchanged."""

    points = np.array([[0.2], [0.8]])
    trimmed = component_trimming_leanness(
        points,
        np.array([True, True]),
        np.empty((0, 0), dtype=int),
        _UNIT_LAYOUT,
        (_UNIT_REGION,),
    )
    np.testing.assert_array_equal(
        _inside(trimmed, _UNIT_LAYOUT, points),
        [True, True],
    )
    refreshed = trimmed[0]
    np.testing.assert_allclose(refreshed.bounds.as_array(), [[0.0], [1.0]], atol=1e-12)
    assert refreshed.definition is not None
    for point in ([0.2], [0.8]):
        matching = np.all(
            np.isclose(refreshed.definition.samples, point, rtol=0, atol=1e-12), axis=1
        )
        assert np.any(matching)
        assert np.all(refreshed.definition.is_inside[matching])
    assert _UNIT_REGION.definition is None
    np.testing.assert_array_equal(
        _UNIT_REGION.classify([[0.0], [0.5], [1.0]]).is_inside,
        [True, True, True],
    )


def test_planar_leanness_gives_the_same_regions_from_masks_and_from_full_trials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mask-based planar leanness gives the same cuts and membership as full trials."""
    rng = np.random.default_rng(11)
    points = rng.uniform(0.0, 1.0, size=(20, 2))
    is_keep = np.linalg.norm(points - 0.5, axis=1) <= 0.3
    bounds = Box(np.zeros(2), np.ones(2))
    region = PlanarRegion(bounds, check_redundancy_cadence=1).generated(points, ())
    order = np.flatnonzero(~is_keep)
    layout = ComponentLayout((np.array([0, 1]),), 2)
    cheap = component_trimming_leanness(points, is_keep, order, layout, (region,))
    # Without masks, leanness builds a full update, with a redundancy proof, per proposal.
    monkeypatch.setattr(PlanarRegion, "exact_proposal_masks", property(lambda self: False))
    full = component_trimming_leanness(points, is_keep, order, layout, (region,))
    monkeypatch.undo()
    cheap_region, full_region = cheap[0], full[0]
    assert isinstance(cheap_region, PlanarRegion) and isinstance(full_region, PlanarRegion)
    assert len(cheap_region.cuts) > 0
    assert len(cheap_region.cuts) == len(full_region.cuts)
    for first, second in zip(cheap_region.cuts, full_region.cuts, strict=True):
        assert first.anchor.tobytes() == second.anchor.tobytes()
        assert first.inward_normal.tobytes() == second.inward_normal.tobytes()
    np.testing.assert_array_equal(
        cheap_region.classify(points).is_inside, full_region.classify(points).is_inside
    )
