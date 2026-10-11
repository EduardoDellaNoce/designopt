"""Test stored trimming settings and sample-based region updates.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from functools import partial

import numpy as np
import pytest

from designopt.sso._component_regions import _initial_component_regions
from designopt.sso._component_trimming import _refresh_region_evidence
from designopt.sso.component import component_trimming_leanness, trim_components
from designopt.sso.models import Box, ComponentSsoOptions
from designopt.sso.regions import (
    BoundingBoxRegion,
    ComponentLayout,
    ConvexHullRegion,
    CornerRemovalRegion,
    CornerTrimmingOptions,
    PlanarRegion,
    PlanarTrimmingOptions,
)


@pytest.mark.parametrize(
    ("settings", "parameter"),
    [
        ({"reference_designs": "unsupported"}, "reference_designs"),
        ({"trimming_slack": np.nan}, "trimming_slack"),
        ({"trimming_slack": -0.1}, "trimming_slack"),
        ({"tolerance": -1.0}, "tolerance"),
    ],
)
def test_planar_settings_reject_invalid_proposal_values(
    settings: dict[str, object], parameter: str
) -> None:
    """Invalid fractions, tolerances, and reference selectors fail before use."""
    with pytest.raises(ValueError, match=parameter):
        PlanarTrimmingOptions(**settings)


@pytest.mark.parametrize(
    ("settings", "parameter"),
    [
        ({"corners_to_test": "unsupported"}, "corners_to_test"),
        ({"trimming_slack": np.inf}, "trimming_slack"),
        ({"maximum_candidates": 0}, "maximum_candidates"),
        ({"maximum_work_bytes": True}, "maximum_work_bytes"),
    ],
)
def test_corner_settings_reject_invalid_proposal_values(
    settings: dict[str, object], parameter: str
) -> None:
    """Invalid corner selectors and explicit enumeration budgets fail early."""
    with pytest.raises(ValueError, match=parameter):
        CornerTrimmingOptions(**settings)


def test_settings_are_immutable_and_independent_between_regions() -> None:
    """Two planar objects position their planes using their own slack values."""
    bounds = Box(np.array([0.0]), np.array([1.0]))
    first = PlanarRegion(bounds, trimming_options=PlanarTrimmingOptions(trimming_slack=0.25))
    second = PlanarRegion(bounds, trimming_options=PlanarTrimmingOptions(trimming_slack=0.75))
    samples = np.array([[0.1], [0.9]])
    _, first_payload = first.propose_trimming(samples, 0, [False, True])
    _, second_payload = second.propose_trimming(samples, 0, [False, True])
    np.testing.assert_allclose(first_payload[0].anchor, [0.7], atol=1e-12)
    np.testing.assert_allclose(second_payload[0].anchor, [0.3], atol=1e-12)
    with pytest.raises(FrozenInstanceError):
        first.trimming_options.trimming_slack = 0.8


@pytest.mark.parametrize("region_type", [PlanarRegion, BoundingBoxRegion, ConvexHullRegion])
def test_planar_settings_survive_initialization_generation_update_and_growth(
    region_type: type[PlanarRegion] | type[BoundingBoxRegion] | type[ConvexHullRegion],
) -> None:
    """Construction, update, and growth preserve each region's proposal settings."""
    bounds = Box(np.zeros(2), np.ones(2))
    options = PlanarTrimmingOptions(reference_designs="center", trimming_slack=0.25)
    region = region_type(bounds, trimming_options=options)
    initialized = region.initialize_from_box(Box(np.full(2, 0.1), np.full(2, 0.9)))
    generated = initialized.generated(np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8]]))
    updated = generated.apply_trimming(
        np.array([[0.3, 0.3], [0.7, 0.3], [0.3, 0.7], [0.7, 0.7]]),
        np.ones(4, dtype=bool),
        (),
    )
    grown = updated.expanded(0.05)
    for snapshot in (initialized, generated, updated, grown):
        assert snapshot.trimming_options.reference_designs == "center"
        assert snapshot.trimming_options.trimming_slack == pytest.approx(0.25)
        removal, payloads = snapshot.propose_trimming(
            [[0.2, 0.2], [0.2, 0.8], [0.8, 0.5]], 2, [True, True, False]
        )
        np.testing.assert_array_equal(removal, [[False], [False], [True]])
        assert len(payloads) == 1
        # The kept center is (0.2,0.5); slack 0.25 retains x<=0.35.
        np.testing.assert_allclose(payloads[0].anchor, [0.35, 0.5], rtol=0, atol=1e-12)
    assert region.definition is None
    np.testing.assert_allclose(initialized.sampling_box.as_array(), [[0.1, 0.1], [0.9, 0.9]])


def test_corner_settings_survive_lifecycle_and_control_enumeration() -> None:
    """Corner growth and updates retain away-only proposals and their slack."""
    bounds = Box(np.zeros(2), np.ones(2))
    options = CornerTrimmingOptions(corners_to_test="away", trimming_slack=0.25)
    region = CornerRemovalRegion(bounds, trimming_options=options)
    initialized = region.initialize_from_box(Box(np.full(2, 0.1), np.full(2, 0.9)))
    generated = initialized.generated(np.array([[0.2, 0.2], [0.8, 0.8]]))
    updated = generated.apply_trimming(np.array([[0.3, 0.3], [0.7, 0.7]]), [True, True], ())
    grown = updated.expanded(0.05)
    samples = np.array([[0.1, 0.1], [0.9, 0.9]])
    removal, payloads = grown.propose_trimming(samples, 0, [False, True])
    np.testing.assert_array_equal(removal, [[True], [False]])
    np.testing.assert_allclose(payloads[0].anchor, [0.7, 0.7], atol=1e-12)
    assert grown.trimming_options.corners_to_test == "away"
    assert grown.trimming_options.trimming_slack == pytest.approx(0.25)
    assert region.definition is None


def test_box_apply_restricts_old_evidence_and_new_labels_override_duplicates() -> None:
    """Removed history cannot stretch a freshly trimmed sample-backed box."""
    bounds = Box(np.array([0.0]), np.array([1.0]))
    original = BoundingBoxRegion.fit(bounds, [[0.0], [0.5], [1.0]], [True, True, True])
    updated = original.apply_trimming([[0.2], [0.8], [1.0]], [True, True, False], ())
    np.testing.assert_allclose(updated.box.as_array(), [[0.2], [0.8]], atol=1e-12)
    removed_endpoint = np.all(
        np.isclose(updated.definition.samples, [1.0], rtol=0, atol=1e-12), axis=1
    )
    assert np.any(removed_endpoint)
    assert not np.any(updated.definition.is_inside[removed_endpoint])
    np.testing.assert_array_equal(
        updated.classify([[0.0], [0.5], [1.0]]).is_inside, [False, True, False]
    )
    assert original.measure == pytest.approx(1.0)


def test_hull_apply_restricts_history_using_new_inside_evidence() -> None:
    """A new triangle removes old corner evidence while retaining interior history."""
    bounds = Box(np.zeros(2), np.ones(2))
    original = ConvexHullRegion.fit(
        bounds,
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.4, 0.4]],
        np.ones(5, dtype=bool),
    )
    updated = original.apply_trimming(
        [[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [1.0, 1.0]],
        [True, True, True, False],
        (),
    )
    assert updated.measure == pytest.approx(0.18, abs=1e-12)
    np.testing.assert_array_equal(
        updated.classify([[0.4, 0.4], [0.7, 0.7], [0.0, 0.0], [0.2, 0.2]]).is_inside,
        [True, False, False, True],
    )
    duplicate = np.all(
        np.isclose(updated.definition.samples, [1.0, 1.0], rtol=0, atol=1e-12), axis=1
    )
    assert np.any(duplicate)
    assert not np.any(updated.definition.is_inside[duplicate])
    assert original.measure == pytest.approx(1.0)


def test_box_outside_only_update_retains_other_history() -> None:
    """An outside-only label update removes its duplicate while preserving other rows."""
    bounds = Box(np.array([0.0]), np.array([1.0]))
    original = BoundingBoxRegion.fit(bounds, [[0.0], [0.5], [1.0]], [True, True, True])
    updated = original.apply_trimming([[1.0]], [False], ())
    np.testing.assert_allclose(updated.box.as_array(), [[0.0], [0.5]], atol=1e-12)
    np.testing.assert_array_equal(
        updated.classify([[0.0], [0.5], [1.0]]).is_inside, [True, True, False]
    )


def test_hull_inside_only_update_can_use_full_dimensional_history() -> None:
    """A sparse all-inside update merges history without requiring a separate fresh hull."""
    bounds = Box(np.zeros(2), np.ones(2))
    original = ConvexHullRegion.fit(
        bounds,
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        np.ones(4, dtype=bool),
    )
    updated = original.apply_trimming([[0.4, 0.4]], [True], ())
    assert updated.measure == pytest.approx(1.0)
    np.testing.assert_array_equal(
        updated.classify([[0.0, 0.0], [1.0, 1.0], [0.4, 0.4]]).is_inside, [True, True, True]
    )


def test_mixed_factories_initialize_in_declared_component_coordinates() -> None:
    """Distinct factory policies and seeds follow a nontrivial component layout."""
    domain = Box(np.zeros(4), np.ones(4))
    seed = Box(np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.9, 0.8, 0.7, 0.6]))
    layout = ComponentLayout((np.array([2, 0]), np.array([3, 1])), 4)
    options = ComponentSsoOptions(
        candidate_factories=(
            partial(BoundingBoxRegion, trimming_options=PlanarTrimmingOptions(trimming_slack=0.25)),
            partial(
                CornerRemovalRegion, trimming_options=CornerTrimmingOptions(corners_to_test="away")
            ),
        )
    )
    regions, _ = _initial_component_regions(seed, domain, layout, options)
    np.testing.assert_allclose(regions[0].sampling_box.as_array(), [[0.3, 0.1], [0.7, 0.9]])
    np.testing.assert_allclose(regions[1].sampling_box.as_array(), [[0.4, 0.2], [0.6, 0.8]])
    first_removed, first_payload = regions[0].propose_trimming(
        [[0.4, 0.2], [0.6, 0.8]], 0, [False, True]
    )
    second_removed, second_payload = regions[1].propose_trimming(
        [[0.45, 0.3], [0.55, 0.7]], 0, [False, True]
    )
    assert np.all(first_removed[0])
    np.testing.assert_array_equal(second_removed, [[True], [False]])
    assert first_payload[0].anchor[0] == pytest.approx(0.55, abs=1e-12)
    np.testing.assert_array_equal(second_payload[0].corner_direction, [False, False])


def test_corner_candidate_budget_applies_before_geometry_enumeration() -> None:
    """Region settings limit corner-direction combinations before geometry construction."""
    bounds = Box(np.zeros(3), np.ones(3))
    region = CornerRemovalRegion(
        bounds,
        trimming_options=CornerTrimmingOptions(maximum_candidates=4),
    )
    with pytest.raises(ValueError, match="maximum_candidates"):
        region.propose_trimming([[0.1, 0.1, 0.1], [0.9, 0.9, 0.9]], 0, [False, True])
    away = replace(
        region, trimming_options=CornerTrimmingOptions(corners_to_test="away", maximum_candidates=4)
    )
    removal, _ = away.propose_trimming([[0.1, 0.1, 0.1], [0.9, 0.9, 0.9]], 0, [False, True])
    np.testing.assert_array_equal(removal, [[True], [False]])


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
        self, samples: object, is_inside: object, information: object
    ) -> PlanarRegion:
        """Return geometry that drops a previously inside row."""
        del samples, is_inside, information
        return self.initialize_from_box(Box([0.6], [1.0]))


def test_untouched_refresh_rejects_changes_to_observed_membership() -> None:
    """An evidence refresh cannot alter a completed trimming pass's membership."""
    source = _MembershipChangingRefreshRegion(Box([0.0], [1.0]))
    refreshed = _refresh_region_evidence(
        (source,), (np.array([[0.2], [0.8]]),), np.array([[True], [True]])
    )[0]
    np.testing.assert_array_equal(refreshed.classify([[0.2], [0.8]]).is_inside, [True, True])
    assert refreshed.definition is None
