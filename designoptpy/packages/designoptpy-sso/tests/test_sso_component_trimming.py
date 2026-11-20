# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test component trimming, leanness trimming, and trimming-choice criteria.

Component trimming removes requested sample rows by cutting one component region at a time.
Leanness trimming removes unsupported geometry and keeps every protected kept row. Selection
criteria rank the proposed cuts.
"""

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
    RegionDefinition,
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
    """A component gets no credit for an excluded row that it already excludes.

    No inputs. No return value.

    Notes
    -----
    Both components can remove the first row from the product, and only the second row is
    viable. The third row lies outside the second component's interval [0.2, 1] from the start.
    Both proposals therefore remove the same rows, so the tie keeps the first component.

    Regression: Prevents the default ranking from trimming the component with the stale credit.
    """
    layout = ComponentLayout((np.array([0]), np.array([1])), 2)
    bounds = Box([0], [1])
    regions = (
        PlanarRegion(bounds).initialize_from_box(bounds),
        PlanarRegion(bounds).initialize_from_box(Box([0.2], [1])),
    )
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
    """Keep the regions and cut history of independent anchored passes.

    Parameters
    ----------
    pass_cap : int or None
        Stop after this many passes, or search every anchor and order.

    Returns
    -------
    None
        Assertions protect the selected geometry, anchor coverage, and retained cut
        consequences when an anchored pass reuses an unanchored prefix.
    """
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
    """The built-in cut ranking of exact masks selects the cuts that a wrapped ranking selects.

    Parameters
    ----------
    passes : TrimmingPasses
        SINGLE runs unanchored passes only. FULL adds one anchored pass per viable row.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The 50 seeded rows take grid values in two 2-D planar components, so many proposals remove
    the same numbers of rows and their rankings tie. With the built-in ``preserve_viable_cut_cost``,
    the search selects each offer from the count matrix of all proposals. A wrapper of the same
    function makes the search rank every proposal in a loop. Both must keep the first tied
    proposal and treat the anchor the same way, so every pass ends with the same cuts and
    counts, and the selected cut history is equal. A pass chooser that delegates to the
    built-in rule records each pass. With SINGLE passes the work counters are equal too. FULL
    passes of the built-in ranking also resume anchored passes from the unanchored ones, so
    they count less work.

    Regression: A count-matrix selection that breaks a tie or an anchor relaxation in another
    way than the ranking loop.
    """
    rows = np.random.default_rng(0).choice(np.linspace(0.05, 0.95, 5), (50, 4))
    # The viable set is not a product of component sets, so some passes must give up viable
    # rows, and the anchored passes of FULL end in other states than the unanchored ones.
    viable = (np.sum((rows - 0.5) ** 2, axis=1) <= 0.3) & ~((rows[:, 0] > 0.6) & (rows[:, 2] > 0.6))
    excluded = np.flatnonzero(~viable)
    order = np.column_stack((excluded, excluded[::-1]))
    bounds = Box(np.zeros(2), np.ones(2))
    regions = (PlanarRegion(bounds), PlanarRegion(bounds))
    layout = ComponentLayout((np.array([0, 1]), np.array([2, 3])), 4)

    def cut_bits(cut: object) -> bytes | None:
        """Return the exact bits of a planar cut, or None for no cut.

        Parameters
        ----------
        cut : object
            Planar cut or None.

        Returns
        -------
        bytes or None
            Anchor bytes followed by inward-normal bytes.
        """
        if cut is None:
            return None
        assert isinstance(cut, PlanarCut)
        return cut.anchor.tobytes() + cut.inward_normal.tobytes()

    def recorded_trim(
        cut_cost: Callable[[CutDiagnostics], tuple[float, ...]],
    ) -> tuple[ComponentTrimResult, list[tuple[object, ...]]]:
        """Trim the grid rows and record the outcome of every pass.

        Parameters
        ----------
        cut_cost : callable
            Cut ranking of the search.

        Returns
        -------
        tuple[ComponentTrimResult, list[tuple[object, ...]]]
            Search result, and the cuts and final counts of each pass in chooser-call order.
        """
        passes_seen: list[tuple[object, ...]] = []

        def recording_choice(
            incumbent: ComponentTrimResult | None, candidate: ComponentTrimResult
        ) -> bool:
            """Record the candidate pass and apply the built-in pass chooser.

            Parameters
            ----------
            incumbent : ComponentTrimResult or None
                Best pass so far.
            candidate : ComponentTrimResult
                Pass just completed.

            Returns
            -------
            bool
                The decision of :func:`choose_component_trim_result`.
            """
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
    if passes is TrimmingPasses.SINGLE:
        assert selected.candidates_proposed == looped.candidates_proposed
        assert selected.candidates_completed == looped.candidates_completed


def _inside(
    regions: tuple[CandidateRegion, ...], layout: ComponentLayout, points: FloatArray
) -> BoolArray:
    """Return the mask of samples inside every trimmed component.

    Parameters
    ----------
    regions : tuple[CandidateRegion, ...]
        Candidate component regions in layout order.
    layout : ComponentLayout
        Component-to-global coordinate mapping and complete design dimension.
    points : ndarray of float
        Controlled design rows in global coordinate order.

    Returns
    -------
    ndarray of bool
        Boolean vector with one entry per point, true only where every component accepts its
        local coordinates.

    Notes
    -----
    A global design lies inside the product region only when each component accepts its
    projected local coordinates.
    """
    inside = np.ones(points.shape[0], dtype=bool)
    for region, indices in zip(regions, layout.indices, strict=True):
        inside &= region.classify(points[:, indices]).is_inside  # type: ignore[attr-defined]
    return inside


def _trim_box_order(order: ArrayLike) -> BoxTrimResult:
    """Trim a two-row box sample with the supplied removal order.

    Parameters
    ----------
    order : array-like
        Deliberately invalid removal-order entries supplied to the two-row box fixture.

    Returns
    -------
    BoxTrimResult
        Trim a two-row box sample with the supplied removal order.

    Notes
    -----
    The lower row 0.2 is kept and row 0.8 is removable. The deliberately invalid order must fail
    before trimming.
    """
    return trim_box([[0.2], [0.8]], [True, False], order, Box([0], [1]))


def _trim_components_order(order: ArrayLike) -> ComponentTrimResult:
    """Trim a two-row component sample with the supplied removal order.

    Parameters
    ----------
    order : array-like
        Deliberately invalid removal-order entries supplied to the two-row component fixture.

    Returns
    -------
    ComponentTrimResult
        Component regions, their measures, and selected cut descriptions, with only the work
        facts explicitly supplied by this callback.

    Notes
    -----
    The planar unit-interval fixture has a kept lower row and a rejected upper row. Invalid
    order entries must fail before indexing.
    """
    return trim_components([[0.2], [0.8]], [True, False], order, (_UNIT_REGION,), _UNIT_LAYOUT)


def _leanness_order(order: ArrayLike) -> tuple[CandidateRegion, ...]:
    """Apply component leanness to a two-row sample with the supplied removal order.

    Parameters
    ----------
    order : array-like
        Deliberately invalid removal-order entries supplied to the two-row leanness fixture.

    Returns
    -------
    tuple[CandidateRegion, ...]
        Apply component leanness to a two-row sample with the supplied removal order.

    Notes
    -----
    The two rows have valid indices zero and one. Leanness must reject invalid order types and
    values before indexing.
    """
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
    """Fractional, floating, Boolean, and outside indices cannot select a different row.

    Parameters
    ----------
    operation : callable
        Box trimming, component trimming, or component leanness wrapper used for index
        validation.
    order : array-like
        Invalid removal entries: fractional, floating, Boolean, negative, or outside the two-row
        range.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two samples have the valid zero-based indices zero and one only.

    Regression: Reject fractional, floating, boolean, negative, and out-of-range removal indices.
    """
    with pytest.raises(ValueError, match="order"):
        operation(order)


def test_invalid_empty_order_inputs_do_not_bypass_validation() -> None:
    """No-work requests still enforce finite samples and binary masks.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    No requested cuts does not make invalid sample evidence safe to ingest.

    Regression: Prevent empty removal orders from bypassing finite-sample or binary-mask checks.
    """
    layout = ComponentLayout(([0],), 1)
    region = PlanarRegion(Box([0], [1]))
    with pytest.raises(ValueError, match="finite"):
        trim_components([[np.nan]], [True], np.empty((0, 0), int), (region,), layout)
    with pytest.raises(ValueError, match="binary"):
        component_trimming_leanness([[0.2]], [2], [], layout, (region,))


def test_noop_component_trimming_measures_the_refreshed_uninitialized_region() -> None:
    """A no-op trim reports the measure of the refreshed region, not zero.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The region has no evidence and no envelope, so its measure is unavailable (``None``). Before
    the search, trimming refreshes the region with the supplied rows. An update of an
    uninitialized region generates it from these rows, with the box [0.25, 0.75] of its inside
    rows as the envelope (candidate-regions:CR03). The
    refresh keeps both rows inside, so trimming accepts it. Without cuts, the measure is the
    exact envelope length 0.5.

    Regression: No-op trimming reporting zero or stale measure after evidence initializes a region.
    """
    region = PlanarRegion(Box([0], [1]))
    assert region.measure is None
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
    """Trimming keeps its useful geometry and count summary when history is not retained.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Generating diagnostics and retaining their full history are independent options.

    Regression: Disabled cut-history retention erasing diagnostic counts or useful geometry.
    """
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
    """The propose, rank, and apply times are nonnegative and sum to at most the call time.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Propose, rank, and apply are separate measured portions of one elapsed call.

    Regression: Trim-stage timings being negative, absent, or longer than the enclosing operation.
    """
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


def test_component_chooser_uses_final_counts_independently_of_cut_history() -> None:
    """Repeated overlapping diagnostics cannot outweigh the best final population.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Pass selection uses final counts, so history length cannot add artificial retained evidence.

    Regression: Repeated overlapping diagnostics outweighing the final retained population.
    """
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
    """The default chooser uses three criteria, also through ``optimal_choice=None``.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both passes keep two viable rows. The candidate leaves no excluded row inside but keeps one
    nonexcluded row fewer, so the second criterion, NumberInsideExclude, prefers it. The
    two-criterion rule without that count would keep the incumbent. Batch options pass the same
    chooser, so a batch run selects the same pass as the default run.

    Regression: Rank residual exclusions before extra nonexcluded rows in default and batch choice.
    """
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
    """``VolumeInsideViable`` prefers spread viable evidence to a large region with one row.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The estimate multiplies the bounding-box volume of the retained viable rows by the fraction
    of rows inside that box that are viable. The viable rows 0.2 and 0.6 with the nonviable row
    0.4 between them give 0.4 * 2 / 3. One viable row gives a box of zero width, so a large
    region with one viable row ranks below a small region with two.

    Regression: Viable-volume ranking substituting region volume or accepting missing evidence.
    """
    region = (PlanarRegion(Box([0], [1])),)
    no_cut = trim_components([[0.2], [0.4], [0.6]], [True, False, True], [], region, _UNIT_LAYOUT)
    assert no_cut.viable_volume == pytest.approx(0.4 * 2 / 3, abs=1e-12)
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
    """The anchor is relaxed when no cut that excludes the rejected row can keep it.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The center-reference planar proposal is the only cut for the rejected row 0.3. It points
    toward the centroid of the viable rows, so it also removes the viable anchor 0.1. The
    anchored pass of 0.1 uses this cut instead of keeping 0.3. A strict anchor rule would keep
    0.3 inside and win the pass choice with three viable rows.

    Regression: Prevent an impossible anchor constraint from keeping a removable rejected row.
    """
    samples = np.array([[0.1], [0.3], [0.7], [0.9]])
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
    """The residual rows are the requested exclusions inside the product, one per count.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two one-variable planar components hold the rows ``(0.2, 0.5)``, ``(0.8, 0.5)``,
    ``(0.5, 0.5)``, ``(0.5, 0.5)``, and ``(0.9, 0.9)``. Rows 2 and 4 are requested exclusions.
    Rejected row 2 lies between the viable rows 0 and 1 in the first coordinate, shares the
    second coordinate with them, and coincides with viable row 3. Membership includes the
    boundary, so no cut can exclude row 2 and keep row 3, and row 2 stays inside. Row 4 can
    leave. The residual rows are therefore the rows inside the product that the order lists.

    Regression: callers cannot find which rejected rows remain inside a component product.
    """
    layout = ComponentLayout((np.array([0]), np.array([1])), 2)
    bounds = Box(np.zeros(1), np.ones(1))
    regions = (
        PlanarRegion(bounds).initialize_from_box(bounds),
        PlanarRegion(bounds).initialize_from_box(bounds),
    )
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
    """Passes whose orders list different rows are ranked on the union of those rows.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The order [2] keeps rows 0 and 1. The order [4] keeps rows 0, 1, and 2. Both keep the two
    viable rows, so NumberInsideExclude decides: the excluded rows are {2, 4}, and only the
    first pass removes row 2. A pass that counted only its own order's rows would see no
    exclusion inside either pass and keep row 2 for its extra nonexcluded row.

    Regression: Prevent pass ranking from counting only the exclusions in its own removal order.
    """
    samples = [[0.1], [0.3], [0.4], [0.8], [0.9]]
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
    """A ranking that reads no measure leaves the function uncalled.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The first measure-property read evaluates the shared source once; later reads reuse both
    returned measures.

    Regression: Eager or repeated geometric measurement when diagnostics need only cached values.
    """
    calls: list[None] = []

    def measures() -> tuple[float, float]:
        """Return a component measure and a product measure.

        No inputs.

        Returns
        -------
        tuple[float, float]
            Component measure 0.25 and full-product measure 0.5, in that order.

        Notes
        -----
        The first measure-property read evaluates the shared source once; later reads reuse both
        returned measures.
        """
        calls.append(None)
        return (0.25, 0.5)

    diagnostic = CutDiagnostics(0, None, 1, 0, 1, 1, measures)
    assert calls == []
    assert diagnostic.total_measure == 0.5
    assert diagnostic.component_measure == 0.25
    assert diagnostic.total_measure == 0.5
    assert len(calls) == 1


def test_component_trim_result_survives_pickle_round_trip() -> None:
    """A restored trim result is the public class and keeps its regions and counts.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Serialization must retain result evidence without turning incomplete search into complete
    search.

    Regression: Keep trim geometry, class, cut absence, and completion counts through pickle.
    """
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
    """The returned cut history holds finite measures and survives a pickle round trip.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two planar components trim 40 seeded rows in FULL mode, so the search runs several
    passes. A retained cut record measures its cut on first read during the search. The
    search must read the history of the selected pass before it returns, so every returned
    record holds values and a pickle round trip keeps them.

    Regression: A returned cut record that still holds a measuring function, which a pickle
    round trip cannot store.
    """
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
    """A trim that skips its region measures returns the same trim and states no measure.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two planar components trim 40 seeded rows. ``measure_regions=False`` only skips the
    measures of the returned regions, so the cuts, the counts, and the memberships are those of
    the measured trim, and every component measure is NaN.

    Regression: A trim without measures that changes its regions, or that reports a measure it
    did not compute.
    """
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
    """Apply injected cut and component ranking, then inspect the chosen component geometry.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A later-component preference selects component one; only its geometry should exclude the
    rejected row.

    Regression: Custom cut/component ranking being bypassed or applied to the wrong component.
    """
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
        """Record the cut diagnostic and rank exclusions removed before component measure.

        Parameters
        ----------
        diagnostic : CutDiagnostics
            Cut diagnostics containing observed population counts and lazily computed measures.

        Returns
        -------
        tuple[float, ...]
            Tuple (excluded_removed, component_measure), compared in that order with larger
            entries preferred.

        Notes
        -----
        A later-component preference selects component one; only its geometry should exclude the
        rejected row.
        """
        cost_calls.append(diagnostic)
        return (float(diagnostic.excluded_removed), diagnostic.component_measure)

    def prefer_later_component(diagnostic: CutDiagnostics) -> tuple[float, ...]:
        """Record the diagnostic and rank a later component index higher.

        Parameters
        ----------
        diagnostic : CutDiagnostics
            Cut diagnostics containing observed population counts and lazily computed measures.

        Returns
        -------
        tuple[float, ...]
            One-entry tuple containing the component index; a larger index ranks higher.

        Notes
        -----
        A later-component preference selects component one; only its geometry should exclude the
        rejected row.
        """
        choice_calls.append(diagnostic)
        return (float(diagnostic.component_index),)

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
    """A configured selector distinguishes two valid complete pass geometries.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two valid cut geometries differ at 0.65, giving the selector an observable choice.

    Regression: The coordinator replacing region-owned proposals or ignoring a custom pass selector.
    """

    class FixedCutRegion(PlanarRegion):
        """Return one of two known boundaries according to the rejected row."""

        def propose_trimming(
            self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
        ) -> tuple[BoolArray, tuple[PlanarCut, ...]]:
            """Keep literal anchors and exclude both requested outer rows.

            Parameters
            ----------
            samples : array-like
                Finite real design matrix with one row per sample and one column per coordinate.
            remove_index : int
                Zero-based index of the sample row that the proposal should remove.
            is_keep : array-like
                Boolean mask of sample rows that the proposed trim should protect. Ignored by
                this controlled callback.

            Returns
            -------
            tuple[ndarray of bool, tuple[PlanarCut, ...]]
                Boolean removal matrix with one column per proposal, and the matching ordered
                geometry payloads. Zero columns means no proposals.

            Notes
            -----
            Two valid cut geometries differ at 0.65, giving the selector an observable choice.
            """
            del is_keep
            boundary = 0.6 if remove_index == 2 else 0.7
            points = np.asarray(samples)
            cut = PlanarCut([boundary], [-1.0], [1.0])
            return (points[:, 0] > boundary)[:, None], (cut,)

    for retain_large in (False, True):

        def optimal(
            incumbent: ComponentTrimResult | None,
            candidate: ComponentTrimResult,
            *,
            prefer_large: bool = retain_large,
        ) -> bool:
            """Select the requested side of the literal 0.65 witness.

            Parameters
            ----------
            incumbent : ComponentTrimResult | None
                Best complete pass so far, or None before the first candidate.
            candidate : ComponentTrimResult
                Proposed complete pass result whose membership at 0.65 determines the selection.
            prefer_large : bool
                Whether the custom selector prefers geometry that retains the witness 0.65.
                Default: retain_large.

            Returns
            -------
            bool
                True for the first candidate, or when candidate membership at 0.65 equals
                prefer_large.

            Notes
            -----
            Two valid cut geometries differ at 0.65, giving the selector an observable choice.
            """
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
    """The target itself limits slack when every retained-side row is considered.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Including the target in retained-side slack can place the boundary at that target's
    inclusive coordinate.

    Regression: A cut claiming removal when nonkeep slack evidence leaves its target inside.
    """
    points = np.array([[0.2], [0.4], [0.8]])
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
    """Inclusive geometry at the rejected anchor leaves the exclusion unresolved.

    Parameters
    ----------
    region_type : type[PlanarRegion] | type[CornerRemovalRegion]
        Built-in region class selected to exercise its specific trimming semantics.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An inclusive boundary through the rejected anchor still contains it and cannot count as an
    exclusion.

    Regression: Full-slack planar or corner cuts being committed as successful removals.
    """
    options = (
        PlanarTrimmingOptions(trimming_slack=1.0)
        if region_type is PlanarRegion
        else CornerTrimmingOptions(trimming_slack=1.0)
    )
    region = region_type(Box([0.0], [1.0]), trimming_options=options)  # type: ignore[arg-type]
    points = np.array([[0.2], [0.4], [0.8]])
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
        """Return the active interval used by samplers.

        No explicit arguments.

        Returns
        -------
        Box
            The active interval used by samplers.

        Notes
        -----
        The active interval starts at the domain's lower endpoint and ends at the stored upper
        limit.
        """
        return Box(self.bounds.lower, [self.upper])

    @property
    def measure(self) -> float:
        """Return the interval length.

        No explicit arguments.

        Returns
        -------
        float
            The interval length.

        Notes
        -----
        One-dimensional measure is upper minus lower. Fixtures keep the endpoint inside a
        positive-width domain.
        """
        return float(self.upper - self.bounds.lower[0])

    @property
    def definition(self) -> None:
        """Declare that this analytic interval requires no sample evidence.

        No explicit arguments.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        This exact analytical interval has no sample-backed definition, so absence is reported
        as None.
        """
        return None

    def classify(self, samples: ArrayLike) -> RegionClassification:
        """Classify one-dimensional sample rows against the retained interval.

        Parameters
        ----------
        samples : array-like
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        RegionClassification
            One Boolean membership label and one signed guidance score per input row.

        Notes
        -----
        Membership is inclusive at both endpoints. The score x - upper guides upper-face cuts
        within the declared domain.
        """
        points = np.asarray(samples, dtype=float)
        inside = (points[:, 0] >= self.bounds.lower[0]) & (points[:, 0] <= self.upper)
        return RegionClassification(inside, points[:, 0] - self.upper)

    def expanded(self, growth_rate: float) -> _IntervalRegion:
        """Return a newly enlarged interval constrained by its domain.

        Parameters
        ----------
        growth_rate : float
            Finite nonnegative increase of the active interval's upper endpoint.

        Returns
        -------
        _IntervalRegion
            A newly enlarged interval constrained by its domain.

        Notes
        -----
        Only the upper face moves. Clipping to the domain preserves the candidate's declared
        bounds.
        """
        return replace(self, upper=min(self.bounds.upper[0], self.upper + growth_rate))

    def initialize_from_box(self, initial_box: Box) -> _IntervalRegion:
        """Return an interval initialized at the supplied upper seed endpoint.

        Parameters
        ----------
        initial_box : Box
            Validated seed box in the component's local coordinate order.

        Returns
        -------
        _IntervalRegion
            An interval initialized at the supplied upper seed endpoint.

        Notes
        -----
        The controlled fixture retains its domain lower endpoint and takes only the seed's upper
        endpoint.
        """
        return replace(self, upper=float(initial_box.upper[0]))

    def propose_trimming(
        self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
    ) -> tuple[BoolArray, tuple[_UpperLimit, ...]]:
        """Offer the configured upper limits, in order, for a currently inside target row.

        Parameters
        ----------
        samples : array-like
            Finite real design matrix with one row per sample and one column per coordinate.
        remove_index : int
            Zero-based index of the sample row that the proposal should remove. Ignored by this
            controlled callback.
        is_keep : array-like
            Boolean mask of sample rows that the proposed trim should protect. Ignored by this
            controlled callback.

        Returns
        -------
        tuple[ndarray of bool, tuple[_UpperLimit, ...]]
            Boolean removal matrix with one column per proposal, and the matching ordered
            geometry payloads. Zero columns means no proposals.

        Notes
        -----
        Each proposal removes rows above one configured limit. Parallel mask columns and
        payloads preserve declared proposal order.
        """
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
        """Apply custom proposal descriptions without changing either the best result so far or
        trials.

        Parameters
        ----------
        samples : array-like
            Finite real design matrix with one row per sample and one column per coordinate.
            Ignored by this controlled callback.
        is_inside : array-like
            Boolean labels of sample membership in the current region. Ignored by this
            controlled callback.
        information : Sequence[_UpperLimit]
            Region-owned proposal descriptions; an empty sequence requests evidence refresh
            without a cut.
        trial : bool
            Whether the workflow requests an independent trial rather than a committed update.
            Default: False. Ignored by this controlled callback.

        Returns
        -------
        _IntervalRegion
            Apply custom proposal descriptions without changing either the best result so far or
            trials.

        Notes
        -----
        Only _UpperLimit descriptions constrain the endpoint. Dataclass replacement keeps the
        source and earlier trials independent.
        """
        del samples, is_inside, trial
        limits = [cut.upper for cut in information if isinstance(cut, _UpperLimit)]
        return replace(self, upper=min([self.upper, *limits]))

    def _normalized_upper(self) -> float:
        """Return the upper endpoint in domain-width units.

        No explicit arguments.

        Returns
        -------
        float
            The upper endpoint in domain-width units.

        Notes
        -----
        Subtracting the domain lower endpoint and dividing by its positive width gives a
        dimensionless endpoint.
        """
        return float((self.upper - self.bounds.lower[0]) / self.bounds.lengths[0])

    def geometry_change(self, current: RegionQuery, *, policy: GeometryWorkPolicy) -> float:
        """Return the analytic normalized displacement of the upper endpoint.

        Parameters
        ----------
        current : RegionQuery
            Comparison region with the same declared domain as this interval.
        policy : GeometryWorkPolicy
            Geometric work policy accepted by the interface; exact endpoint comparison requires
            no bounded geometry search. Ignored by this controlled callback.

        Returns
        -------
        float
            The analytic normalized displacement of the upper endpoint.

        Notes
        -----
        Equal domains permit exact absolute endpoint displacement in domain-width units. Other
        region types or domains raise ValueError.
        """
        if not isinstance(current, _IntervalRegion) or not np.array_equal(
            self.bounds.as_array(), current.bounds.as_array()
        ):
            raise ValueError("interval geometry domains must match")
        del policy
        return abs(self._normalized_upper() - current._normalized_upper())

    def is_geometry_subset_of(self, container: RegionQuery, *, policy: GeometryWorkPolicy) -> bool:
        """Prove interval containment from its analytic endpoint ordering.

        Parameters
        ----------
        container : RegionQuery
            Candidate region against which interval containment will be checked.
        policy : GeometryWorkPolicy
            Geometric work policy accepted by the interface; exact endpoint ordering requires no
            bounded geometry search. Ignored by this controlled callback.

        Returns
        -------
        bool
            Prove interval containment from its analytic endpoint ordering.

        Notes
        -----
        For matching lower endpoints and domains, upper-endpoint ordering proves containment.
        Unknown types or domains return False.
        """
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
        """Offer one limit that removes the target and every larger row.

        Parameters
        ----------
        samples : array-like
            Finite real design matrix with one row per sample and one column per coordinate.
        remove_index : int
            Zero-based index of the sample row that the proposal should remove.
        is_keep : array-like
            Boolean mask of sample rows that the proposed trim should protect. Ignored by this
            controlled callback.

        Returns
        -------
        tuple[ndarray of bool, tuple[_UpperLimit, ...]]
            Boolean removal matrix with one column per proposal, and the matching ordered
            geometry payloads. Zero columns means no proposals.

        Notes
        -----
        An upper face 0.05 below the target excludes that target and all larger coordinates
        under inclusive membership.
        """
        del is_keep
        points = np.asarray(samples, dtype=float)
        limit = _UpperLimit(float(points[remove_index, 0]) - 0.05)
        return (points[:, 0] > limit.upper)[:, None], (limit,)


@dataclass(frozen=True)
class _ReportedTrialInterval(_IntervalRegion):
    """Return a controlled shortcut claim for the rows 0.2, 0.6, and 0.8.

    A limit of 0.45 keeps only 0.2. The lying shortcut also claims to keep 0.6.
    """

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
        return np.array([True, True, False])


@pytest.mark.parametrize("retain_diagnostics", [False, True])
def test_selected_exact_trial_membership_must_match_the_full_apply(
    retain_diagnostics: bool,
) -> None:
    """Rank two claimed viable rows, then reject an applied region keeping only one.

    The exact shortcut promise applies with and without retained diagnostic history.
    """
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
    """A mask that removes a row which the applied region keeps raises an error.

    No inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The proposal labels the row at 0.6 outside. The applied region includes this boundary row.

    Regression: Prevents a false exact-mask claim from producing a trim whose ranking counts
    do not describe the returned region.
    """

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
    """A trim with several accepted cuts updates each region once, also over several passes.

    No inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Three rejected rows lie on different sides of the kept center row, so one pass accepts more
    than one cut. Both score orders run, and every anchor can add a pass.

    Regression: Prevents one update per selected cut, which moved the redundancy cadence and ran
    detailed proofs for passes that the search discards.
    """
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
    """Limits 0.7 and 0.45 both remove 0.8 and keep 0.2, so every count ties.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The first proposal, 0.7, wins although 0.45 has the smaller endpoint.

    Regression: Prevent equal component-cut rankings from replacing the first proposal.
    """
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
    """Each component removes only the target row, so both component rankings tie.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Component 0 owns variable 1. It wins although component 1 would keep the smaller normalized
    endpoint of the first variable.

    Regression: Prevent exact component ties from being broken by unrelated coordinate order.
    """
    bounds = Box([0.0], [1.0])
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
    """Both orders keep the viable row and remove both rejected rows.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Order (2, 1) first removes (0.9, 0.3) with component 1 at 0.3 - 0.05 = 0.25. Order (1, 2)
    first removes (0.3, 0.9) with component 0 at 0.25. The pass rankings tie, so the first pass
    wins although the second has the smaller endpoint of the first variable.

    Regression: Prevent equal component-pass rankings from replacing the first removal order.
    """
    bounds = Box([0.0], [1.0])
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
    """Select the custom cut retaining the most rows and preserve the input region.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Limits 0.45 and 0.7 both remove 0.8. The latter also retains 0.6, so it wins the retention
    criterion.

    Regression: Custom trial cuts mutating their source or ignoring retained nonexcluded rows.
    """
    points = np.array([[0.2], [0.6], [0.8]])
    region = _IntervalRegion(Box([0.0], [1.0]))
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
    """Every supported region can win one shared coordinator's component selection.

    Parameters
    ----------
    selected_component : int
        Zero-based selected component index, from zero through three.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each selected component owns its proposal and update; unselected components keep their
    original memberships.

    Regression: Prevent mixed-region coordination from applying another region type's geometry.
    """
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
    """A newly fitted hull peer contributes its actual span to product selection.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Refreshing the hull supplies span 0.6, making the box-cut product 0.12 smaller than the
    hull-cut product 0.2.

    Regression: Prevent cut ranking from using unavailable or stale peer measures.
    """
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
    # Cutting the box gives product .2*.6=.12; cutting the hull gives 1*.2=.2.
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
    """The literal three-component case keeps three viable product designs.

    Parameters
    ----------
    custom_cost : bool
        Whether to rank cuts with the explicit viability/exclusion callback rather than the
        default.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A product design remains inside only when every component retains its local row.

    Regression: Local cut ranking treating component viability as complete-design viability.
    """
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
    """A pass cap is explicit and residual requested exclusions stay visible.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A hard pass cap limits explored alternatives without proving that every requested row can be
    removed.

    Regression: Prevent a pass-limited trim from claiming full search or hiding residual exclusions.
    """

    class NoProposalRegion(PlanarRegion):
        """Model a region whose excluded point has no admissible geometric update."""

        def propose_trimming(
            self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
        ) -> tuple[BoolArray, tuple[PlanarCut, ...]]:
            """Return no proposals while preserving one removal-mask row per sample.

            Parameters
            ----------
            samples : array-like
                Finite real design matrix with one row per sample and one column per coordinate.
            remove_index : int
                Zero-based index of the sample row that the proposal should remove. Ignored by
                this controlled callback.
            is_keep : array-like
                Boolean mask of sample rows that the proposed trim should protect. Ignored by
                this controlled callback.

            Returns
            -------
            tuple[ndarray of bool, tuple[PlanarCut, ...]]
                Boolean removal matrix with one column per proposal, and the matching ordered
                geometry payloads. Zero columns means no proposals.

            Notes
            -----
            A hard pass cap limits explored alternatives without proving that every requested
            row can be removed.
            """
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


def _defined(box: Box, cuts: tuple[PlanarCut, ...] = ()) -> PlanarRegion:
    """Construct full proposal bounds with controlled definition evidence.

    Parameters
    ----------
    box : Box
        Box that defines the coordinate bounds of the requested samples.
    cuts : tuple[PlanarCut, ...]
        Already applied planar half-space cuts to attach to the controlled region. Default: ().

    Returns
    -------
    PlanarRegion
        Construct full proposal bounds with controlled definition evidence.

    Notes
    -----
    Box endpoints are retained as inside evidence so proposal bounds exist before controlled
    unavailable trial work.
    """
    return PlanarRegion(
        box,
        cuts=cuts,
        sampling_bounds=box,
        definition=RegionDefinition(box.as_array(), np.ones(2, dtype=bool)),
    )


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
        """Refresh evidence normally, but reject a requested trial's geometry.

        Parameters
        ----------
        samples : array-like
            Finite real design matrix with one row per sample and one column per coordinate.
        is_inside : array-like
            Boolean labels of sample membership in the current region.
        information : Sequence[PlanarCut]
            Region-owned proposal descriptions; an empty sequence requests evidence refresh
            without a cut.
        trial : bool
            Whether the workflow requests an independent trial rather than a committed update.
            Default: False.

        Returns
        -------
        PlanarRegion
            Refresh evidence normally, but reject a requested trial's geometry.

        Notes
        -----
        An empty payload refreshes evidence normally. A nonempty payload deliberately raises
        TrimmingGeometryUnavailableError.
        """
        if information:
            raise TrimmingGeometryUnavailableError("controlled individual trial geometry")
        return super().apply_trimming(samples, is_inside, information, trial=trial)


def test_unavailable_individual_trials_do_not_certify_complete_trim_or_leanness() -> None:
    """Available peer cuts survive, but omitted trial geometry remains explicit.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Component trimming reports incomplete evidence. The planar region ranks from its mask, so its
    update first runs for the selected pass. That update is unavailable, so the region stays
    unchanged and the row stays inside. The tuple-only leanness interface cannot
    return that evidence, so it raises instead of returning geometry as complete.

    Regression: Prevent unavailable trial geometry from being reported as a complete trim.
    """
    points = np.array([[0.2, 0.2], [0.8, 0.8]])
    regions = (_UnavailableTrialRegion(Box([0.0], [1.0])), BoundingBoxRegion(Box([0.0], [1.0])))
    layout = ComponentLayout(([0], [1]), 2)
    trimmed = trim_components(
        points, [True, False], [1], regions, layout, passes=TrimmingPasses.SINGLE
    )
    assert trimmed.search_complete is False
    assert trimmed.residual_exclusions == 1
    assert any(
        not item.complete and item.change is None for item in trimmed.trimming_geometry_evidence
    )
    with pytest.raises(TrimmingGeometryUnavailableError):
        component_trimming_leanness(points, [True, False], [1], layout, regions)


def test_rank_deficient_hull_trials_are_rejected_without_an_incomplete_trim_or_leanness() -> None:
    """A hull trial that keeps fewer than three rows in two coordinates is rejected and counted.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A box component on the first coordinate and a 2-D hull component share four rows. Only the
    first row is viable, and the second row is the rejected target. Each hull proposal that
    removes the target also removes one more row, so its trial keeps two rows. Two rows span a
    segment in two coordinates, a region with zero measure that a hull cannot represent. The
    trim rejects both hull trials, counts them, and records no unavailable geometry. The box
    cut removes the target, so the search is complete. Leanness rejects the same proposals and
    returns its regions.

    Regression: The rank-deficient trials were recorded as ``arithmetic-unavailable``, so the
    trim reported an incomplete search, component SSO ended ``geometry-unavailable``, and
    ``component_trimming_leanness`` raised ``TrimmingGeometryUnavailableError``.
    """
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
        """Refresh evidence normally, but fail every trial that applies a proposal.

        Parameters
        ----------
        samples : array-like
            Finite local rows with one column per coordinate.
        is_inside : array-like
            Boolean labels of sample membership after the proposal.
        information : Sequence[object]
            Proposal descriptions; an empty sequence requests evidence refresh.
        trial : bool
            Whether the workflow requests a trial copy. Default: False.

        Returns
        -------
        ConvexHullRegion
            The refreshed hull for an empty ``information``.

        Raises
        ------
        TrimmingGeometryUnavailableError
            For a nonempty ``information``. The parent class of the rank-deficient error
            stands for a fit failure on evidence that passes the rank test.
        """
        if information:
            raise TrimmingGeometryUnavailableError("controlled full-rank fit failure")
        return super().apply_trimming(samples, is_inside, information, trial=trial)


def test_hull_trial_failure_on_full_rank_evidence_stays_unavailable() -> None:
    """A hull trial that fails on evidence of full rank still makes the search incomplete.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The rows match those of
    :func:`test_rank_deficient_hull_trials_are_rejected_without_an_incomplete_trim_or_leanness`,
    with one more viable row, so each hull trial keeps three rows that span the plane. The
    controlled hull fails these trials with the parent error class, as a Qhull or consistency
    failure does. The box cut still removes the target, but the search reports the failure.

    Regression: The rejection of rank-deficient trials caught every trimming error of a trial,
    so a real fit failure was counted as rank-deficient and the search reported complete.
    """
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
    """A single pass in one removal order reuses the membership of a repeated hull trial.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Wraps ``ConvexHullRegion.apply_trimming`` with a recorder and restores it after the
        test.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Thirty seeded rows in four coordinates are trimmed by two 2-D hull components in one
    removal order. Several proposals of the pass retain the same labels of one region, so
    their trials repeat. The recorder keys each trial fit (``trial=True``) by the region object
    and the labels. Each key must occur once.

    Regression: Prevents single passes in one removal order from running a repeated hull trial
    again, without the membership cache of the other pass modes.
    """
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
        """Record the region and the labels of one trial fit, then run the update.

        Parameters
        ----------
        self : ConvexHullRegion
            Region of the update.
        samples : array_like, shape (n_samples, 2)
            Update rows in component coordinates.
        is_inside : array_like, shape (n_samples,)
            Update labels.
        information : sequence of object
            Proposal descriptions, passed on unchanged.
        trial : bool, default=False
            True for a trial fit, which the recorder records.

        Returns
        -------
        ConvexHullRegion
            The result of the original method.
        """
        if trial:
            calls.append((id(self), np.asarray(is_inside, dtype=bool).tobytes()))
        return original(self, samples, is_inside, information, trial=trial)

    monkeypatch.setattr(ConvexHullRegion, "apply_trimming", recorded)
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
    """A hull trial that fails the rank test by rounding is rejected, with or without shortcuts.

    Parameters
    ----------
    fast_trial_membership : bool
        False uses the default hull, which runs every full trial. True enables the shortcuts.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The hull rows are ``a`` repeated 100 times, ``b``, ``c``, and the removed row ``d``. The kept
    rows form a triangle of height 2.2e-15, with a smallest singular value of about 2e-15. The
    rank tolerance of :func:`numpy.linalg.matrix_rank` is the row count times the spacing of the
    largest singular value. The full trial first checks the 102 kept rows, with a tolerance of
    about 1e-14, so its rank test fails and the trial is rank-deficient. The trim rejects it and
    counts it. The box component removes ``d`` with the same counts, so it performs the cut, the
    hull keeps every row, and the search is complete.

    The single-fit shortcut fits the three unique kept rows, whose tolerance is about 3e-16. Its
    own rank test passes, but it also applies the rank test of the full trial to the 102 rows.
    That test fails, so the shortcut gives no membership, and the full trial rejects the trial.

    Regression: The rank-deficient trial was recorded as ``arithmetic-unavailable``. With the
    shortcuts, the single-fit shortcut gave a membership to the trial that the full trial
    rejects.
    """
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
    """A hull trial whose physical volume underflows ranks by its membership, without a measure.

    Parameters
    ----------
    fast_trial_membership : bool
        False uses the default hull, which runs every full trial. True enables the shortcuts.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The hull lies on ``[0, 1e-155]**2`` and normalizes its variables. Its trial keeps three
    closely spaced rows and removes the row at the far corner. Its physical facet coefficients
    stay finite (about 1e155), but the positive physical triangle area, about 5e-327, underflows
    to zero. The trial fit therefore keeps its facets and membership, and its measure is
    ``None``. The search ranks the trial from that membership, so the trial is not dropped. The
    box component also excludes the row, so it wins, and the search is complete with either
    setting. With the hull as the only component, the hull cut is selected, and the trim raises
    ``GeometryUnavailableError``: the returned region has no measure to report.

    Regression: An underflowing volume made the whole trial fit unavailable, so a valid
    membership was dropped and the search reported incomplete geometry.
    """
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
        """Report the selected cause at the proposal stage, or produce normal cuts.

        Parameters
        ----------
        samples : array-like
            Finite real design matrix with one row per sample and one column per coordinate.
        remove_index : int
            Zero-based index of the sample row that the proposal should remove.
        is_keep : array-like
            Boolean mask of sample rows that the proposed trim should protect.

        Returns
        -------
        tuple[ndarray of bool, tuple[PlanarCut, ...]]
            Boolean removal matrix with one column per proposal, and the matching ordered
            geometry payloads. Zero columns means no proposals.

        Notes
        -----
        Only the selected proposal stage raises the configured geometry status; other calls use
        the normal planar proposal algorithm.
        """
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
        """Refresh normally, and report the selected cause for an individual trial.

        Parameters
        ----------
        samples : array-like
            Finite real design matrix with one row per sample and one column per coordinate.
        is_inside : array-like
            Boolean labels of sample membership in the current region.
        information : Sequence[PlanarCut]
            Region-owned proposal descriptions; an empty sequence requests evidence refresh
            without a cut.
        trial : bool
            Whether the workflow requests an independent trial rather than a committed update.
            Default: False.

        Returns
        -------
        PlanarRegion
            Refresh normally, and report the selected cause for an individual trial.

        Notes
        -----
        Only a nonempty trial payload at the selected trial stage raises. Empty evidence refresh
        remains available.
        """
        if information and self.unavailable_stage == "trial":
            raise GeometryUnavailableError("controlled trial", status=self.unavailable_status)
        return PlanarRegion.apply_trimming(self, samples, is_inside, information, trial=trial)


@pytest.mark.parametrize("stage", ["proposal", "trial"])
@pytest.mark.parametrize("resource_first", [False, True])
def test_distinct_unavailable_causes_survive_trim_and_leanness_collection(
    stage: str, resource_first: bool
) -> None:
    """Both resource and arithmetic causes survive either order; repeated causes appear once.

    Parameters
    ----------
    stage : str
        Operation stage where the controlled failure is injected.
    resource_first : bool
        Whether resource unavailability is encountered before arithmetic unavailability.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The tuple-only leanness interface reports any unavailable cause by raising.

    Regression: Retain distinct unavailable causes once each, regardless of discovery order.
    """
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
    with pytest.raises(TrimmingGeometryUnavailableError):
        component_trimming_leanness(points, [True, False], [1], layout, regions)


@pytest.mark.parametrize("initialize", [False, True])
@pytest.mark.parametrize("lean", [False, True])
def test_no_exclusion_refresh_keeps_box_endpoints_and_retains_new_evidence(
    initialize: bool, lean: bool
) -> None:
    """An untouched box ingests evaluated rows without losing its original envelope.

    Parameters
    ----------
    initialize : bool
        Whether the source box has explicit endpoint evidence from initialization.
    lean : bool
        Whether to run leanness rather than the main component trimmer.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An untouched candidate retains its envelope while adding evaluated membership evidence.

    Regression: Prevent no-cut evidence refresh from shrinking a box to interior sample bounds.
    """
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
    """Growth contributes envelope evidence that survives a later no-cut refresh.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Growth contributes endpoint evidence that remains valid during a later no-cut refresh.

    Regression: Prevent interior-only evidence refresh from undoing previously accepted box growth.
    """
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
    """Insufficient fresh hull evidence leaves that seed available to later growth.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two collinear points cannot initialize a full two-dimensional hull, while the box peer can
    ingest its rows.

    Regression: Insufficient hull evidence losing the seed or blocking another component's refresh.
    """
    bounds = Box([0.0], [1.0])
    box = BoundingBoxRegion(bounds).initialize_from_box(bounds)
    hull = ConvexHullRegion(Box([0.0, 0.0], [1.0, 1.0]))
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
        """Return no candidates with one removal-mask row per supplied sample.

        Parameters
        ----------
        samples : array-like
            Finite real design matrix with one row per sample and one column per coordinate.
        remove_index : int
            Zero-based index of the sample row that the proposal should remove. Ignored by this
            controlled callback.
        is_keep : array-like
            Boolean mask of sample rows that the proposed trim should protect. Ignored by this
            controlled callback.

        Returns
        -------
        tuple[ndarray of bool, tuple[PlanarCut, ...]]
            Boolean removal matrix with one column per proposal, and the matching ordered
            geometry payloads. Zero columns means no proposals.

        Notes
        -----
        A zero-column Boolean mask represents no available proposals while retaining one row per
        supplied sample.
        """
        del remove_index, is_keep
        return np.empty((len(np.asarray(samples)), 0), dtype=bool), ()


def test_no_proposal_result_still_retains_evaluated_component_evidence() -> None:
    """Unresolved exclusions preserve geometry while updating its evidence record.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Unresolved exclusions preserve geometry while evidence ingestion records completed
    evaluations.

    Regression: An empty proposal set discarding observed rows or mutating the source region.
    """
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
        """Return geometry that drops a previously inside row.

        Parameters
        ----------
        samples : array-like
            Finite real design matrix with one row per sample and one column per coordinate.
            Ignored by this controlled callback.
        is_inside : array-like
            Boolean labels of sample membership in the current region. Ignored by this
            controlled callback.
        information : Sequence[PlanarCut]
            Region-owned proposal descriptions; an empty sequence requests evidence refresh
            without a cut. Ignored by this controlled callback.
        trial : bool
            Whether the workflow requests an independent trial rather than a committed update.
            Default: False. Ignored by this controlled callback.

        Returns
        -------
        PlanarRegion
            Geometry that drops a previously inside row.

        Notes
        -----
        The deliberately invalid refresh narrows the interval to [0.6, 1], exposing a
        coordinator that accepts changed observed membership.
        """
        del samples, is_inside, information, trial
        return self.initialize_from_box(Box([0.6], [1.0]))


def test_untouched_refresh_rejects_changes_to_observed_membership() -> None:
    """An evidence refresh cannot alter the membership of rows that no trim removed.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Evidence refresh may update records but cannot silently change observed membership without
    an accepted cut.

    Regression: Prevent a no-cut refresh from dropping a previously inside sample.
    """
    source = _MembershipChangingRefreshRegion(Box([0.0], [1.0]))
    result = trim_components([[0.2], [0.8]], [True, True], [], (source,), _UNIT_LAYOUT)
    refreshed = result.regions[0]
    np.testing.assert_array_equal(refreshed.classify([[0.2], [0.8]]).is_inside, [True, True])
    assert refreshed.definition is None


@pytest.mark.parametrize("region_type", [BoundingBoxRegion, ConvexHullRegion])
def test_combined_sample_backed_leanness_preserves_global_kept_designs(
    region_type: type[BoundingBoxRegion] | type[ConvexHullRegion],
) -> None:
    """Combined refitting retains a kept triangle while excluding upper-corner rows.

    Parameters
    ----------
    region_type : type[BoundingBoxRegion] | type[ConvexHullRegion]
        Built-in region class selected to exercise its specific trimming semantics.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The kept triangle must survive while upper-corner rejections leave the candidate.

    Regression: Prevent combined box or hull refits from removing globally protected designs.
    """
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
    """Retain all observed designs and ingest evidence when no kept-safe cut exists.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Every half-space excluding the interior rejection would also exclude one required endpoint
    row.

    Regression: Prevent leanness from removing protected rows when a rejection lies between them.
    """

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
    """Remove only the rejected samples that admit a kept-sample-safe cut.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The exterior row admits a kept-safe cut; the row enclosed by kept points does not.

    Regression: Leanness removing unsafe interior rows or retaining safe exterior rejections.
    """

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
    """Preserve kept samples when every component may propose its own cut.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Product membership is the conjunction of component memberships, so every kept local row must
    survive.

    Regression: Prevent independent component cuts from removing a globally kept design.
    """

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
    """Trim the rows of a 7 x 7 grid on [-1, 1]^2 outside the disc of radius 0.6.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A default two-variable planar component ranks cuts on trial copies and applies each selected
    cut again. Every viable row must stay inside, the residual count must match the rejected
    rows still inside, and the last cut diagnostic must measure the returned region.

    Regression: Keep viable rows and match final planar diagnostics to the applied geometry.
    """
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
    assert result.diagnostics[-1].component_measure == pytest.approx(
        result.component_measure[0], rel=1e-12
    )


def test_empty_order_retains_observed_geometry_and_ingests_evidence() -> None:
    """Refresh evidence without removing observed rows or changing the source region.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A no-cut result records the observed rows while preserving their memberships and the
    original immutable candidate.

    Regression: Empty-order leanness skipping evidence ingestion or changing the source region.
    """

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
    """Leanness decided by exact proposal masks gives the same planar regions as full trials.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture that hides the exact proposal masks of planar regions for one run and restores
        them afterwards.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A planar region has exact proposal masks, so leanness reads each mask instead of building a
    trial region for each proposal. Hiding the masks makes leanness build a full update for
    every proposal, with the redundancy proof at every update (cadence one). Both runs must
    keep the same cuts, bit for bit, and the same membership.

    Regression: a mask-based leanness that selects other cuts, or leaves another redundancy
    state, than one full trial per proposal.
    """
    rng = np.random.default_rng(11)
    points = rng.uniform(0.0, 1.0, size=(60, 2))
    is_keep = np.linalg.norm(points - 0.5, axis=1) <= 0.3
    bounds = Box(np.zeros(2), np.ones(2))
    region = PlanarRegion(bounds, check_redundancy_cadence=1).generated(points, ())
    order = np.flatnonzero(~is_keep)
    layout = ComponentLayout((np.array([0, 1]),), 2)
    cheap = component_trimming_leanness(points, is_keep, order, layout, (region,))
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
