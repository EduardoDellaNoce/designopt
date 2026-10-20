"""Test component trimming, leanness trimming, and trimming-choice criteria.

Component trimming removes requested sample rows by cutting one component region at a time.
Leanness trimming removes unsupported geometry and keeps every protected kept row. Selection
criteria rank the proposed cuts.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pytest

import designopt.sso.component as facade
from designopt.sso import (
    BoundingBoxRegion,
    Box,
    BoxTrimmingControls,
    ComponentLayout,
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
    component_trimming_component_choice,
    component_trimming_cost,
    component_trimming_leanness,
    component_trimming_optimal_choice,
    trim_box,
    trim_components,
)
from designopt.sso._component_trimming import _named_removal_cost
from designopt.sso.component import choose_component_trim_result
from designopt.sso.regions import GeometryUnavailableError
from designopt.sso.regions.base import TrimmingGeometryUnavailableError

_UNIT_REGION = PlanarRegion(Box(np.zeros(1), np.ones(1)))
_UNIT_LAYOUT = ComponentLayout((np.array([0]),), 1)


def _inside(regions: tuple[object, ...], layout: ComponentLayout, points: np.ndarray) -> np.ndarray:
    """Return the mask of samples inside every trimmed component."""
    inside = np.ones(points.shape[0], dtype=bool)
    for region, indices in zip(regions, layout.indices, strict=True):
        inside &= region.classify(points[:, indices]).is_inside  # type: ignore[attr-defined]
    return inside


def _trim_box_order(order: object) -> object:
    """Trim a two-row box sample with the supplied removal order."""
    return trim_box([[0.2], [0.8]], [True, False], order, Box([0], [1]))


def _trim_components_order(order: object) -> object:
    """Trim a two-row component sample with the supplied removal order."""
    return trim_components([[0.2], [0.8]], [True, False], order, (_UNIT_REGION,), _UNIT_LAYOUT)


def _leanness_order(order: object) -> object:
    """Apply component leanness to a two-row sample with the supplied removal order."""
    return component_trimming_leanness(
        [[0.2], [0.8]], [True, False], order, _UNIT_LAYOUT, (_UNIT_REGION,)
    )


@pytest.mark.parametrize("operation", [_trim_box_order, _trim_components_order, _leanness_order])
@pytest.mark.parametrize("order", [[0.5], [1.0], [True], [2], [-1]])
def test_trimming_rejects_removal_indices_that_cannot_address_a_sample(
    operation: Callable[[object], object], order: object
) -> None:
    """Fractional, floating, Boolean, and outside indices cannot select a different row.

    Two samples have the valid zero-based indices zero and one only.
    """
    with pytest.raises(ValueError, match="order"):
        operation(order)


def test_invalid_empty_order_inputs_do_not_bypass_validation() -> None:
    """No-work requests still enforce finite samples and binary masks."""
    layout = ComponentLayout(([0],), 1)
    region = PlanarRegion(Box([0], [1]))
    with pytest.raises(ValueError, match="finite"):
        trim_components([[np.nan]], [True], np.empty((0, 0), int), (region,), layout)
    with pytest.raises(ValueError, match="binary"):
        component_trimming_leanness([[0.2]], [2], [], layout, (region,))


def test_noop_component_trimming_uses_sampling_box_measure() -> None:
    """Unavailable geometric measure remains distinct from a zero-volume region."""
    result = trim_components(
        [[0.25], [0.75]],
        [True, True],
        np.empty((0, 1), dtype=int),
        [PlanarRegion(Box([0], [1]))],
        ComponentLayout((np.array([0]),), 1),
    )
    np.testing.assert_allclose(result.component_measure, [1.0], atol=1e-12)


def test_omitted_cut_history_keeps_the_generated_diagnostic_count() -> None:
    """Trimming keeps its useful geometry and count summary when history is not retained."""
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


def test_component_chooser_uses_final_counts_independently_of_cut_history() -> None:
    """Repeated overlapping diagnostics cannot outweigh the best final population."""
    region = (PlanarRegion(Box([0], [1])),)
    diagnostic = CutDiagnostics(0, None, 2, 0, 1, 2, (1.0, 1.0))
    incumbent = ComponentTrimResult(
        region, np.array([1.0]), (None,), final_viable_inside=3, final_nonexcluded_inside=3
    )
    candidate = ComponentTrimResult(
        region,
        np.array([1.0]),
        (None,),
        (diagnostic, diagnostic),
        final_viable_inside=2,
        final_nonexcluded_inside=2,
    )
    assert not choose_component_trim_result(incumbent, candidate)
    equivalent = ComponentTrimResult(
        region,
        np.array([1.0]),
        (None,),
        (diagnostic,),
        final_viable_inside=3,
        final_nonexcluded_inside=3,
    )
    assert not choose_component_trim_result(incumbent, equivalent)
    no_cut = trim_components([[0.2], [0.5]], [True, False], [], region, ComponentLayout(([0],), 1))
    assert no_cut.final_viable_inside == 1
    assert no_cut.final_nonexcluded_inside == 2


def test_cut_diagnostics_call_a_measuring_function_once_on_first_read() -> None:
    """A ranking that reads no measure leaves the function uncalled."""
    calls: list[None] = []

    def measures() -> tuple[float, float]:
        """Return a component measure and a product measure."""
        calls.append(None)
        return (0.25, 0.5)

    diagnostic = CutDiagnostics(0, None, 1, 0, 1, 1, measures)
    assert calls == []
    assert diagnostic.total_measure == 0.5
    assert diagnostic.component_measure == 0.25
    assert diagnostic.total_measure == 0.5
    assert len(calls) == 1


def test_component_trim_result_survives_pickle_round_trip() -> None:
    """A restored trim result is the public class and keeps its regions and counts."""
    region = BoundingBoxRegion(Box([0], [1]), Box([0.2], [0.8]))
    result = facade.ComponentTrimResult(
        (region,),
        np.array([0.6]),
        (None,),
        passes_completed=1,
        search_complete=False,
        residual_exclusions=2,
    )
    restored = pickle.loads(pickle.dumps(result))
    assert type(restored) is facade.ComponentTrimResult
    np.testing.assert_allclose(restored.component_measure, [0.6], atol=1e-12)
    np.testing.assert_array_equal(
        restored.regions[0].classify([[0.1], [0.5], [0.9]]).is_inside, [False, True, False]
    )
    assert restored.cuts == (None,)
    assert restored.passes_completed == 1
    assert restored.search_complete is False
    assert restored.residual_exclusions == 2


def test_component_cut_strategies_are_injectable_and_diagnosed() -> None:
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
        cost_calls.append(diagnostic)
        return (float(diagnostic.excluded_removed), diagnostic.component_measure)

    def prefer_later_component(diagnostic: CutDiagnostics) -> tuple[float, ...]:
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
    """A configured selector distinguishes two valid complete pass geometries."""

    class FixedCutRegion(PlanarRegion):
        """Return one of two known boundaries according to the rejected row."""

        def propose_trimming(
            self, samples: object, remove_index: int, is_keep: object
        ) -> tuple[np.ndarray, tuple[PlanarCut, ...]]:
            """Keep literal anchors and exclude both requested outer rows."""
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
            """Select the requested side of the literal 0.65 witness."""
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
    """The target itself limits slack when every retained-side row is considered."""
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
    """Inclusive geometry at the rejected anchor leaves the exclusion unresolved."""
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
        """Return the active interval used by samplers."""
        return Box(self.bounds.lower, [self.upper])

    @property
    def measure(self) -> float:
        """Return the interval length."""
        return float(self.upper - self.bounds.lower[0])

    @property
    def definition(self) -> None:
        """Declare that this analytic interval requires no sample evidence."""
        return None

    def classify(self, samples: object) -> RegionClassification:
        """Classify one-dimensional sample rows against the retained interval."""
        points = np.asarray(samples, dtype=float)
        inside = (points[:, 0] >= self.bounds.lower[0]) & (points[:, 0] <= self.upper)
        return RegionClassification(inside, points[:, 0] - self.upper)

    def expanded(self, growth_rate: float) -> _IntervalRegion:
        """Return a newly enlarged interval constrained by its domain."""
        return replace(self, upper=min(self.bounds.upper[0], self.upper + growth_rate))

    def initialize_from_box(self, initial_box: Box) -> _IntervalRegion:
        """Return an interval initialized at the supplied upper seed endpoint."""
        return replace(self, upper=float(initial_box.upper[0]))

    def propose_trimming(
        self, samples: object, remove_index: int, is_keep: object
    ) -> tuple[np.ndarray, tuple[_UpperLimit, ...]]:
        """Offer the configured upper limits, in order, for a currently inside target row."""
        del remove_index, is_keep
        points = np.asarray(samples, dtype=float)
        information = tuple(_UpperLimit(limit) for limit in self.limits)
        return np.column_stack([points[:, 0] > cut.upper for cut in information]), information

    def apply_trimming(
        self,
        samples: object,
        is_inside: object,
        information: Sequence[object],
        *,
        trial: bool = False,
    ) -> _IntervalRegion:
        """Apply custom proposal descriptions without changing either the best result so far or
        trials.
        """
        del samples, is_inside, trial
        limits = [cut.upper for cut in information if isinstance(cut, _UpperLimit)]
        return replace(self, upper=min([self.upper, *limits]))

    def _normalized_upper(self) -> float:
        """Return the upper endpoint in domain-width units."""
        return float((self.upper - self.bounds.lower[0]) / self.bounds.lengths[0])

    def geometry_change(self, current: RegionQuery, *, policy: GeometryWorkPolicy) -> float:
        """Return the analytic normalized displacement of the upper endpoint."""
        if not isinstance(current, _IntervalRegion) or not np.array_equal(
            self.bounds.as_array(), current.bounds.as_array()
        ):
            raise ValueError("interval geometry domains must match")
        del policy
        return abs(self._normalized_upper() - current._normalized_upper())

    def is_geometry_subset_of(self, container: RegionQuery, *, policy: GeometryWorkPolicy) -> bool:
        """Prove interval containment from its analytic endpoint ordering."""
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
        self, samples: object, remove_index: int, is_keep: object
    ) -> tuple[np.ndarray, tuple[_UpperLimit, ...]]:
        """Offer one limit that removes the target and every larger row."""
        del is_keep
        points = np.asarray(samples, dtype=float)
        limit = _UpperLimit(float(points[remove_index, 0]) - 0.05)
        return (points[:, 0] > limit.upper)[:, None], (limit,)


def test_exact_cut_tie_keeps_the_first_proposal() -> None:
    """Limits 0.7 and 0.45 both remove 0.8 and keep 0.2, so every count ties.

    The first proposal, 0.7, wins although 0.45 has the smaller endpoint.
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

    Component 0 owns variable 1. It wins although component 1 would keep the smaller
    normalized endpoint of the first variable.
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

    Order (2, 1) first removes (0.9, 0.3) with component 1 at 0.3 - 0.05 = 0.25; order
    (1, 2) first removes (0.3, 0.9) with component 0 at 0.25. The pass rankings tie, so the
    first pass wins although the second has the smaller endpoint of the first variable.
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

    Limits 0.45 and 0.7 both remove 0.8. The latter also retains 0.6,
    so it wins the retention criterion.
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
    """Every supported region can win one shared coordinator's component selection."""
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
    """A newly fitted hull peer contributes its actual span to product selection."""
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
    """The literal three-component case keeps three viable product designs."""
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
    """A pass cap is explicit and residual requested exclusions stay visible."""

    class NoProposalRegion(PlanarRegion):
        """Model a region whose excluded point has no admissible geometric update."""

        def propose_trimming(
            self, samples: object, remove_index: int, is_keep: object
        ) -> tuple[np.ndarray, tuple[object, ...]]:
            """Return no proposals while preserving one removal-mask row per sample."""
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
    """Construct full proposal bounds with controlled definition evidence."""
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
        samples: object,
        is_inside: object,
        information: Sequence[object],
        *,
        trial: bool = False,
    ) -> PlanarRegion:
        """Refresh evidence normally, but reject a requested trial's geometry."""
        if information:
            raise TrimmingGeometryUnavailableError("controlled individual trial geometry")
        return super().apply_trimming(samples, is_inside, information, trial=trial)


def test_unavailable_individual_trials_do_not_certify_complete_trim_or_leanness() -> None:
    """Available peer cuts survive, but omitted trial geometry remains explicit.

    Component trimming reports incomplete evidence. The tuple-only leanness interface cannot
    return that evidence, so it raises instead of returning geometry as complete.
    """
    points = np.array([[0.2, 0.2], [0.8, 0.8]])
    regions = (_UnavailableTrialRegion(Box([0.0], [1.0])), BoundingBoxRegion(Box([0.0], [1.0])))
    layout = ComponentLayout(([0], [1]), 2)
    trimmed = trim_components(
        points, [True, False], [1], regions, layout, passes=TrimmingPasses.SINGLE
    )
    assert trimmed.search_complete is False
    assert trimmed.residual_exclusions == 0
    assert any(
        not item.complete and item.change is None for item in trimmed.trimming_geometry_evidence
    )
    with pytest.raises(TrimmingGeometryUnavailableError):
        component_trimming_leanness(points, [True, False], [1], layout, regions)


@dataclass(frozen=True, slots=True, eq=False)
class _UnavailableStatusRegion(PlanarRegion):
    """Controlled proposal or trial failure with an explicit unavailable reason."""

    unavailable_status: str = "work-limit"
    unavailable_stage: str = "proposal"

    def propose_trimming(
        self, samples: object, remove_index: int, is_keep: object
    ) -> tuple[np.ndarray, tuple[object, ...]]:
        """Report the selected cause at the proposal stage, or produce normal cuts."""
        if self.unavailable_stage == "proposal":
            raise GeometryUnavailableError("controlled proposal", status=self.unavailable_status)
        return PlanarRegion.propose_trimming(self, samples, remove_index, is_keep)

    def apply_trimming(
        self,
        samples: object,
        is_inside: object,
        information: Sequence[object],
        *,
        trial: bool = False,
    ) -> PlanarRegion:
        """Refresh normally, and report the selected cause for an individual trial."""
        if information and self.unavailable_stage == "trial":
            raise GeometryUnavailableError("controlled trial", status=self.unavailable_status)
        return PlanarRegion.apply_trimming(self, samples, is_inside, information, trial=trial)


@pytest.mark.parametrize("stage", ["proposal", "trial"])
@pytest.mark.parametrize("resource_first", [False, True])
def test_distinct_unavailable_causes_survive_trim_and_leanness_collection(
    stage: str, resource_first: bool
) -> None:
    """Both resource and arithmetic causes survive either order; repeated causes appear once.

    The tuple-only leanness interface reports any unavailable cause by raising.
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
    for status in ("work-limit", "arithmetic-unavailable"):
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
    """An untouched box ingests evaluated rows without losing its original envelope."""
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
    """Growth contributes envelope evidence that survives a later no-cut refresh."""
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
    """Insufficient fresh hull evidence leaves that seed available to later growth."""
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
        self, samples: object, remove_index: int, is_keep: object
    ) -> tuple[np.ndarray, tuple[object, ...]]:
        """Return no candidates with one removal-mask row per supplied sample."""
        del remove_index, is_keep
        return np.empty((len(np.asarray(samples)), 0), dtype=bool), ()


def test_no_proposal_result_still_retains_evaluated_component_evidence() -> None:
    """Unresolved exclusions preserve geometry while updating its evidence record."""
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
        self, samples: object, is_inside: object, information: object, *, trial: bool = False
    ) -> PlanarRegion:
        """Return geometry that drops a previously inside row."""
        del samples, is_inside, information, trial
        return self.initialize_from_box(Box([0.6], [1.0]))


def test_untouched_refresh_rejects_changes_to_observed_membership() -> None:
    """An evidence refresh cannot alter the membership of rows that no trim removed."""
    source = _MembershipChangingRefreshRegion(Box([0.0], [1.0]))
    result = trim_components([[0.2], [0.8]], [True, True], [], (source,), _UNIT_LAYOUT)
    refreshed = result.regions[0]
    np.testing.assert_array_equal(refreshed.classify([[0.2], [0.8]]).is_inside, [True, True])
    assert refreshed.definition is None


@pytest.mark.parametrize("region_type", [BoundingBoxRegion, ConvexHullRegion])
def test_combined_sample_backed_leanness_preserves_global_kept_designs(
    region_type: type[BoundingBoxRegion] | type[ConvexHullRegion],
) -> None:
    """Combined refitting retains a kept triangle while excluding upper-corner rows."""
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
    """Retain all observed designs and ingest evidence when no kept-safe cut exists."""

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
    """Remove only the rejected samples that admit a kept-sample-safe cut."""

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
    """Preserve kept samples when every component may propose its own cut."""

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

    A default two-variable planar component ranks cuts on trial copies and applies each selected
    cut again. Every viable row must stay inside, the residual count must match the rejected rows
    still inside, and the last cut diagnostic must measure the returned region.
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
    """Refresh evidence without removing observed rows or changing the source region."""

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


@pytest.mark.parametrize(
    ("criterion", "expected", "broadcast_expected"),
    [
        ("Number_Inside_Viable", [-1, -2], [-1, -2]),
        ("NumberViable", [-1, -3], [-1, -2]),
        ("NumberInsideExclude", [-1, -1], [-1, -1]),
        ("NumberExclude", [-2, -1], [-2, -1]),
        ("NumberInsideNotExclude", [-1, -3], [-1, -2]),
    ],
)
def test_named_counts_use_each_candidates_component_membership(
    criterion: str, expected: list[int], broadcast_expected: list[int]
) -> None:
    """A component-local mask broadcasts; component-choice masks retain distinct columns.

    Viable rows are 0, 1, and 4; excluded rows are 2, 3, and 5. Proposal zero
    removes rows 0, 2, and 3. Proposal one removes rows 2 and 5. Costs negate
    retained viable counts or removed excluded counts, so larger counts rank first.
    For NumberInsideViable, the respective retained viable rows are {1} and {0, 1},
    giving -1 and -2. NumberViable omits membership; Inside criteria use its mask.
    NumberInsideNotExclude counts retained nonexcluded rows by the same rule.
    """
    points = np.arange(6.0)[:, None]
    viable = np.array([True, True, False, False, True, False])
    exclude = ~viable
    inside_all = np.array([True, True, True, False, False, False])
    inside = np.array([[1, 1], [1, 1], [1, 1], [1, 0], [0, 1], [0, 0]], dtype=bool)
    removal = np.array([[1, 0], [0, 0], [1, 1], [1, 0], [0, 0], [0, 1]], dtype=bool)
    np.testing.assert_allclose(
        _named_removal_cost(criterion, points, viable, exclude, inside, inside_all, removal),
        expected,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        _named_removal_cost(criterion, points, viable, exclude, inside[:, :1], inside_all, removal),
        broadcast_expected,
        atol=1e-12,
    )


def test_retained_volume_matches_manual_interval_lengths() -> None:
    """Keeping [0,1] or [0,1,2] has one-dimensional measure one or two."""
    points = np.arange(4.0)[:, None]
    inside = np.ones(4, dtype=bool)
    removal = np.array([[0, 0], [0, 0], [1, 0], [1, 1]], dtype=bool)
    costs = _named_removal_cost(
        "VolumeInsideViable", points, inside, ~inside, inside[:, None], inside, removal
    )
    np.testing.assert_allclose(costs, [-1.0, -2.0], atol=1e-12)


@pytest.mark.parametrize("component_choice", [False, True])
def test_custom_criterion_keeps_its_distinct_adapter_signature(component_choice: bool) -> None:
    """Custom costs see the active proposal subset through each public adapter."""
    points = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    viable = np.array([True, False, False])
    removal = np.eye(3, dtype=bool)

    def local_cost(
        samples: np.ndarray,
        keep: np.ndarray,
        exclude: np.ndarray,
        membership: np.ndarray,
        joint: np.ndarray,
        proposals: np.ndarray,
    ) -> np.ndarray:
        """Prefer the eligible proposal removing the largest first-coordinate value."""
        assert membership.ndim == 1 and joint.ndim == 1
        np.testing.assert_array_equal(keep, [True, False, False])
        np.testing.assert_array_equal(exclude, [False, True, True])
        np.testing.assert_array_equal(membership, [True, True, False])
        np.testing.assert_array_equal(joint, [True, False, False])
        np.testing.assert_array_equal(proposals, [[False, False], [True, False], [False, True]])
        return -np.sum(samples[:, :1] * proposals, axis=0)

    def component_cost(
        samples: np.ndarray,
        indices: tuple[object, ...],
        keep: np.ndarray,
        exclude: np.ndarray,
        membership: np.ndarray,
        proposals: np.ndarray,
    ) -> np.ndarray:
        """Use per-component membership and the selected variable mappings."""
        assert membership.shape == proposals.shape
        assert len(indices) == proposals.shape[1]
        assert tuple(tuple(selector) for selector in indices) == ((1,), (0, 1))
        np.testing.assert_array_equal(keep, [True, False, False])
        np.testing.assert_array_equal(exclude, [False, True, True])
        np.testing.assert_array_equal(membership, [[True, True], [True, False], [False, True]])
        np.testing.assert_array_equal(proposals, [[False, False], [True, False], [False, True]])
        return -np.sum(samples[:, :1] * proposals, axis=0)

    if component_choice:
        selected = component_trimming_component_choice(
            points,
            ([0], [1], [0, 1]),
            viable,
            ~viable,
            np.array([[True, True, True], [True, True, False], [False, False, True]]),
            removal,
            [True, False, False],
            selection_criteria=(component_cost,),
        )
    else:
        selected = component_trimming_cost(
            points,
            viable,
            ~viable,
            [True, True, False],
            [True, False, False],
            removal,
            [True, False, False],
            selection_criteria=(local_cost,),
        )
    assert selected == 2


@pytest.mark.parametrize("component_choice", [False, True])
def test_named_selection_keeps_first_eligible_tie(component_choice: bool) -> None:
    """Equal reductions preserve the first eligible index, including all-ineligible fallback."""
    points = np.array([[0.0], [1.0]])
    mask = np.ones(2, dtype=bool)
    removal = np.zeros((2, 3), dtype=bool)
    for ineligible, expected in (([True, False, False], 1), ([True, True, True], 0)):
        if component_choice:
            selected = component_trimming_component_choice(
                points,
                ([0], [0], [0]),
                mask,
                ~mask,
                np.ones((2, 3), dtype=bool),
                removal,
                ineligible,
                selection_criteria=("NumberViable",),
            )
        else:
            selected = component_trimming_cost(
                points,
                mask,
                ~mask,
                mask,
                mask,
                removal,
                ineligible,
                selection_criteria=("NumberViable",),
            )
        assert selected == expected


def test_cost_criterion_breaks_ties_between_trimming_proposals() -> None:
    """The cost selector returns the zero-based index of the preferred trimming proposal."""

    points = np.array([[0.0], [1.0], [2.0], [3.0]])
    viable = np.array([True, True, False, False])
    excluded = ~viable
    inside = np.ones(4, dtype=bool)
    removal = np.array([[False, False], [False, True], [True, True], [False, True]])
    assert component_trimming_cost(points, viable, excluded, inside, inside, removal) == 0
    assert (
        component_trimming_cost(
            points, viable, excluded, inside, inside, removal, selection_criteria=("NumberExclude",)
        )
        == 1
    )


def test_component_choice_prefers_preserved_viable_rows() -> None:
    """Component selection favors retaining viable rows before exclusion count."""

    points = np.array([[0.0], [1.0], [2.0], [3.0]])
    viable = np.array([True, True, False, False])
    excluded = ~viable
    removal = np.array([[False, False], [False, True], [True, True], [False, True]])
    inside_components = np.ones((4, 2), dtype=bool)
    assert (
        component_trimming_component_choice(
            points, (np.array([0]), np.array([0])), viable, excluded, inside_components, removal
        )
        == 0
    )


def test_complete_pass_choice_prefers_preserved_viable_rows() -> None:
    """Complete pass selection ranks retained viable evidence."""

    points = np.array([[0.0], [1.0], [2.0], [3.0]])
    viable = np.array([True, True, False, False])
    excluded = ~viable
    inside = np.ones(4, dtype=bool)
    complete_passes = (
        np.column_stack((inside, np.array([True, True, False, True]))),
        np.column_stack((inside, np.array([True, False, False, False]))),
    )
    assert (
        component_trimming_optimal_choice(
            points, (np.array([0]), np.array([0])), viable, excluded, complete_passes
        )
        == 0
    )
