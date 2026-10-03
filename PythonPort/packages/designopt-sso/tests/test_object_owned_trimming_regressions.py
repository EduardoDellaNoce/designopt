"""Test component trimming proposals with settings stored by each region.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pytest

from designopt.sso import (
    BoundingBoxRegion,
    ComponentLayout,
    ConvexHullRegion,
    CornerRemovalRegion,
    CornerTrimmingOptions,
    GeometryWorkPolicy,
    PlanarRegion,
    PlanarTrimmingOptions,
    RegionClassification,
    RegionQuery,
)
from designopt.sso.component import component_trimming_leanness, trim_components
from designopt.sso.models import Box, TrimmingPasses


def test_all_references_can_define_a_plane_toward_nonkept_evidence() -> None:
    """All-reference proposals include useful geometry absent from kept rows."""
    points = np.array([[0.0, 0.0], [-0.8, -0.2], [0.0, -0.8]])
    region = PlanarRegion(
        Box([-1.0, -1.0], [1.0, 1.0]),
        trimming_options=PlanarTrimmingOptions(
            reference_designs="all", normalize_variables=False, tolerance=0.0
        ),
    )
    removal, information = region.propose_trimming(points, 0, [False, True, False])
    trials = [
        region.apply_trimming(points, ~removal[:, index], (payload,))
        for index, payload in enumerate(information)
    ]
    memberships = [trial.classify(points).is_inside for trial in trials]
    assert any(np.array_equal(inside, [False, True, True]) for inside in memberships)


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


def test_corner_normalization_uses_nonkept_sample_spans() -> None:
    """Additional nonkept span evidence changes the retained corner boundary."""
    points = np.array([[2.0, 4.0], [4.0, 2.0], [8.0, 8.0], [100.0, 10.0]])
    region = CornerRemovalRegion(
        Box([0.0, 0.0], [100.0, 10.0]),
        trimming_options=CornerTrimmingOptions(corners_to_test="away"),
    )
    removal, information = region.propose_trimming(points, 2, [True, True, False, False])
    full_trial = region.apply_trimming(points, ~removal[:, 0], information)
    reduced = points[:3]
    removal_reduced, information_reduced = region.propose_trimming(reduced, 2, [True, True, False])
    reduced_trial = region.apply_trimming(reduced, ~removal_reduced[:, 0], information_reduced)
    np.testing.assert_array_equal(
        full_trial.classify([[6.0, 5.5], [8.0, 8.0]]).is_inside, [True, False]
    )
    np.testing.assert_array_equal(
        reduced_trial.classify([[6.0, 5.5], [8.0, 8.0]]).is_inside, [False, False]
    )


@pytest.mark.parametrize(
    ("points", "normalize_variables"),
    [
        (np.array([[0.0], [1e-18], [2e-18]]), False),
        (np.array([[0.0], [1e-200], [2e-200]]), False),
        (np.array([[0.0, 0.0], [1e-18, 1.0], [2e-18, 0.5]]), True),
    ],
)
def test_tiny_nonzero_evidence_can_separate_a_rejected_row(
    points: np.ndarray, normalize_variables: bool
) -> None:
    """Finite nonzero spans and reference vectors remain valid separating evidence."""
    dimension = points.shape[1]
    region = PlanarRegion(
        Box(np.full(dimension, -1.0), np.ones(dimension)),
        trimming_options=PlanarTrimmingOptions(
            normalize_variables=normalize_variables, tolerance=0.0
        ),
    )
    removal, _ = region.propose_trimming(points, 2, [True, True, False])
    assert any(np.array_equal(column, [False, False, True]) for column in removal.T)


def test_tiny_nonzero_span_preserves_the_normalized_plane_geometry() -> None:
    """The center plane uses the finite x span instead of replacing it by one."""
    points = np.array([[0.0, 0.0], [1e-18, 1.0], [2e-18, 1.5]])
    region = PlanarRegion(
        Box([-1e-17, -2.0], [1e-17, 2.0]),
        tolerance=0.0,
        trimming_options=PlanarTrimmingOptions(reference_designs="center", tolerance=0.0),
    )
    removal, information = region.propose_trimming(points, 2, [True, True, False])
    trial = region.apply_trimming(points, ~removal[:, 0], information)
    # In normalized coordinates the retained half-space is 1.5*x + y <= 3.5.
    np.testing.assert_array_equal(
        trial.classify([[0.0, 1.6], [2e-18, 1.5]]).is_inside, [True, False]
    )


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

    @property
    def sampling_box(self) -> Box:
        """Return the active interval used by samplers and geometry ranking."""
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
        """Offer two read-only upper limits for a currently inside target row."""
        del remove_index, is_keep
        points = np.asarray(samples, dtype=float)
        information = (_UpperLimit(0.45), _UpperLimit(0.7))
        return np.column_stack([points[:, 0] > cut.upper for cut in information]), information

    def apply_trimming(
        self, samples: object, is_inside: object, information: Sequence[object]
    ) -> _IntervalRegion:
        """Apply custom proposal descriptions without changing either the best result so far or
        trials.
        """
        del samples, is_inside
        limits = [cut.upper for cut in information if isinstance(cut, _UpperLimit)]
        return replace(self, upper=min([self.upper, *limits]))

    def geometry_key(self, *, policy: GeometryWorkPolicy) -> tuple[float, ...]:
        """Normalize the interval endpoints with a one-cell analytic proof."""
        del policy
        return (0.0, float((self.upper - self.bounds.lower[0]) / self.bounds.lengths[0]))

    def geometry_change(self, current: RegionQuery, *, policy: GeometryWorkPolicy) -> float:
        """Return the analytic normalized displacement of the upper endpoint."""
        if not isinstance(current, _IntervalRegion) or not np.array_equal(
            self.bounds.as_array(), current.bounds.as_array()
        ):
            raise ValueError("interval geometry domains must match")
        return abs(self.geometry_key(policy=policy)[1] - current.geometry_key(policy=policy)[1])

    def is_geometry_subset_of(self, container: RegionQuery, *, policy: GeometryWorkPolicy) -> bool:
        """Prove interval containment from its analytic endpoint ordering."""
        if not isinstance(container, _IntervalRegion) or not np.array_equal(
            self.bounds.as_array(), container.bounds.as_array()
        ):
            return False
        return self.geometry_key(policy=policy)[1] <= container.geometry_key(policy=policy)[1]


def test_custom_payload_trials_remain_independent_and_rank_by_observed_retention() -> None:
    """The coordinator accepts custom proposal descriptions and preserves competing trial values."""
    points = np.array([[0.2], [0.6], [0.8]])
    region = _IntervalRegion(Box([0.0], [1.0]))
    removal, information = region.propose_trimming(points, 2, [True, False, False])
    first = region.apply_trimming(points, ~removal[:, 0], (information[0],))
    second = region.apply_trimming(points, ~removal[:, 1], (information[1],))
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
    np.testing.assert_array_equal(first.classify(points).is_inside, [True, False, False])
    np.testing.assert_array_equal(second.classify(points).is_inside, [True, True, False])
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


def test_normalized_hull_apply_preserves_a_full_dimensional_tiny_span() -> None:
    """Normalization keeps a thin physical triangle representable during trimming."""
    bounds = Box([0.0, 0.0], [1e-18, 1.0])
    region = ConvexHullRegion(bounds, normalize_variables=True).initialize_from_box(bounds)
    trial = region.apply_trimming(
        [[0.0, 0.0], [1e-18, 0.0], [0.0, 1.0], [1e-18, 1.0]],
        [True, True, True, False],
        (),
    )
    np.testing.assert_array_equal(
        trial.classify([[0.25e-18, 0.25], [0.75e-18, 0.75]]).is_inside, [True, False]
    )
    assert trial.measure == pytest.approx(5e-19, rel=1e-12, abs=0.0)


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
