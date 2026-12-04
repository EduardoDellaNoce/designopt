# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect corner sampling bounds, exact pruning, and hull trial membership."""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from designoptpy.core.geometry import Box
from designoptpy.sso import ConvexHullRegion, CornerCut, CornerRemovalRegion
from designoptpy.sso.regions.geometry import geometry_is_subset


def test_corner_sampling_box_preserves_membership_and_growth_envelope() -> None:
    """Tightened corner sampling bounds keep membership and growth on the envelope."""
    bounds = Box([0.0], [1.0])
    region = CornerRemovalRegion(bounds, growth_direction_type="diagonal").generated(
        [[0.0], [0.5], [1.0]],
        (CornerCut([0.3], [False]), CornerCut([0.7], [True])),
        envelope=bounds,
    )
    # Opposite cuts leave [0.3, 0.7], but the envelope stays the unit interval.
    np.testing.assert_array_equal(region.sampling_box.as_array(), [[0.3], [0.7]])
    np.testing.assert_array_equal(region.membership_box.as_array(), bounds.as_array())
    np.testing.assert_array_equal(region.classify([[0.3], [0.5], [0.7]]).is_inside, True)
    grown = region.expanded(0.1)
    np.testing.assert_allclose(grown.sampling_box.as_array(), [[0.2], [0.8]])
    np.testing.assert_array_equal(grown.membership_box.as_array(), bounds.as_array())
    assert geometry_is_subset(region, grown)


def test_corner_sampling_box_keeps_singletons_and_empty_regions() -> None:
    """Corner sampling bounds keep an isolated retained face and fall back for an empty region."""
    bounds = Box([0.0], [1.0])
    point = CornerRemovalRegion(bounds).generated(
        [[0.5]], (CornerCut([0.5], [False]), CornerCut([0.5], [True])), envelope=bounds
    )
    np.testing.assert_array_equal(point.sampling_box.as_array(), [[0.5], [0.5]])
    assert point.classify([[0.5]]).is_inside[0]
    empty = point.updated((CornerCut([0.6], [False]),))
    # The previous containing box is a valid fallback for an empty retained set.
    np.testing.assert_array_equal(empty.sampling_box.as_array(), [[0.5], [0.5]])
    assert not empty.classify([[0.5]]).is_inside[0]


def test_corner_sampling_cap_keeps_a_conservative_box() -> None:
    """A capped slice search keeps every member of the corner region in the proposal box."""
    bounds = Box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    cuts = (
        CornerCut([0.4, 0.6, 0.6], [False, False, False]),
        CornerCut([0.7, 0.4, 0.4], [True, True, True]),
        CornerCut([0.5, 0.5, 0.5], [False, True, False]),
    )
    region = CornerRemovalRegion(bounds, sampling_box_maximum_points=1).generated(
        [[0.5, 0.5, 0.5]], cuts, envelope=bounds
    )
    grid = np.asarray(list(product(np.linspace(0.0, 1.0, 9), repeat=3)))
    assert np.all(region.sampling_box.contains(grid[region.classify(grid).is_inside]))


def test_corner_neighbor_proof_removes_only_covered_cuts() -> None:
    """A capped neighbor proof removes only a covered cut and keeps the exact membership."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    covered = CornerCut([0.5, 0.5], [True, True])
    covering = (CornerCut([0.5, 0.8], [True, False]), CornerCut([0.4, 0.7], [True, True]))
    cuts = (covered, *covering)
    base = CornerRemovalRegion(
        bounds, check_redundancy_cadence=1, redundancy_maximum_cells=35
    ).generated([[0.0, 0.0], [1.0, 1.0]], cuts, envelope=bounds)
    pruned = base.updated(cuts[:1])
    assert len(pruned.cuts) == 2
    disabled = (
        CornerRemovalRegion(
            bounds,
            check_redundancy_cadence=1,
            redundancy_maximum_cells=35,
            redundancy_neighbor_count=0,
        )
        .generated([[0.0, 0.0], [1.0, 1.0]], cuts, envelope=bounds)
        .updated(cuts[:1])
    )
    assert len(disabled.cuts) == 3
    grid = np.asarray(list(product(np.linspace(0.0, 1.0, 21), repeat=2)))
    np.testing.assert_array_equal(
        pruned.classify(grid).is_inside, disabled.classify(grid).is_inside
    )


def test_corner_cadence_counts_only_updates_that_add_cuts() -> None:
    """Only corner updates that add cuts consume redundancy-check cadence slots."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    region = CornerRemovalRegion(
        bounds, check_redundancy_cadence=2, check_redundant_trimming_growth=True
    ).generated(
        [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]],
        (CornerCut([0.2, 0.2], [False, False]),),
        envelope=bounds,
    )
    region = region.updated((CornerCut([0.8, 0.8], [True, True]),))
    assert region.redundancy_check_count == 1
    for _ in range(3):
        region = region.updated(()).expanded(0.01)
    assert region.redundancy_check_count == 1
    assert region.updated((CornerCut([0.3, 0.3], [False, False]),)).redundancy_check_count == 0


def test_corner_pruning_keeps_removal_on_a_flat_envelope() -> None:
    """A cut that removes points on a flat envelope is not pruned as redundant."""
    bounds = Box([-2.0, 0.0], [2.0, 1.0])
    envelope = Box([0.0, 0.0], [0.0, 1.0])
    cut = CornerCut([-1.0, 0.5], [True, True])
    region = CornerRemovalRegion(
        bounds, check_redundancy_cadence=1, redundancy_maximum_cells=1
    ).generated(
        [[0.0, 0.0], [0.0, 1.0]],
        (cut, CornerCut([1.0, 0.2], [True, True])),
        envelope=envelope,
    )
    updated = region.updated((cut,))
    np.testing.assert_array_equal(
        updated.classify([[0.0, 0.25], [0.0, 0.5], [0.0, 0.75]]).is_inside,
        [True, True, False],
    )


@pytest.mark.parametrize("tolerance", [None, 0.0, 1e-6])
def test_hull_trial_shortcuts_match_the_full_merge(tolerance: float | None) -> None:
    """Hull trial shortcuts give the membership of the full trial for each tolerance."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    # The last row (0.5, 0.5) lies on the boundary of the full fit.
    points = np.asarray([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.5, 0.5]])
    labels = np.array([True, True, True, False, True])
    region = ConvexHullRegion.fit(
        bounds, points, np.ones(5, dtype=bool), classification_tolerance=tolerance
    )
    # The shortcuts are off by default.
    assert region.shortcut_trial_membership(points, labels) is None
    region = replace(region, fast_trial_membership=True)
    assert region.shortcut_trial_membership(points, labels) is not None
    # An automatic or zero tolerance takes the guarded shortcut. A positive tolerance takes
    # the single fit only when the prior inside rows are present.
    for rows, row_labels in ((points, labels), (points[:-1], labels[:-1])):
        expected = region.apply_trimming(rows, row_labels, ()).classify(rows).is_inside
        np.testing.assert_array_equal(region.trial_membership(rows, row_labels), expected)
        shortcut = region.shortcut_trial_membership(rows, row_labels)
        if shortcut is not None:
            np.testing.assert_array_equal(shortcut, expected)


def test_hull_trial_without_prior_evidence_takes_no_shortcut() -> None:
    """An uninitialized hull takes no trial shortcut and gives the full-trial membership."""
    bounds = Box(np.zeros(4), np.ones(4))
    rows = np.vstack((np.zeros(4), np.eye(4), np.ones(4)))
    labels = np.array([True, True, True, True, True, False])
    # Four coordinates exclude the guarded shortcut. Without prior evidence, the full trial
    # is one fit, so the single-fit shortcut has nothing to skip.
    region = ConvexHullRegion(bounds, fast_trial_membership=True)
    assert region.shortcut_trial_membership(rows, labels) is None
    np.testing.assert_array_equal(region.trial_membership(rows, labels), labels)
