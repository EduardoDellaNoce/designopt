# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the trimming proposals of candidate regions and their options.

Cover reference selection, slack, candidate caps, and agreement with applied membership.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import FrozenInstanceError
from typing import TypedDict

import numpy as np
import pytest

from designoptpy.core.arrays import BoolArray
from designoptpy.core.geometry import Box
from designoptpy.sso import (
    BoundingBoxRegion,
    ConvexHullRegion,
    CornerCut,
    CornerRemovalRegion,
    CornerTrimmingOptions,
    PlanarCut,
    PlanarRegion,
    PlanarTrimmingOptions,
    corner_removal_candidates,
    planar_trimming_candidates,
)
from designoptpy.sso.geometry_policy import GeometryUnavailableError
from designoptpy.sso.regions.base import TrimmingGeometryUnavailableError
from designoptpy.sso.regions.corner import corner_cut_candidates
from designoptpy.sso.regions.planar import planar_cut_candidates


class _PlanarSettings(TypedDict, total=False):
    """Planar options tested outside their allowed ranges."""

    reference_designs: str
    trimming_slack: float
    tolerance: float


class _CornerSettings(TypedDict, total=False):
    """Corner options tested outside their allowed ranges."""

    corners_to_test: str
    trimming_slack: float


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
    settings: _PlanarSettings, parameter: str
) -> None:
    """Invalid planar fractions, tolerances, and reference selectors fail at construction."""
    with pytest.raises(ValueError, match=parameter):
        PlanarTrimmingOptions(**settings)


@pytest.mark.parametrize(
    ("settings", "parameter"),
    [
        ({"corners_to_test": "unsupported"}, "corners_to_test"),
        ({"trimming_slack": np.inf}, "trimming_slack"),
    ],
)
def test_corner_settings_reject_invalid_proposal_values(
    settings: _CornerSettings, parameter: str
) -> None:
    """Invalid corner selectors and slack values fail before enumeration."""
    with pytest.raises(ValueError, match=parameter):
        CornerTrimmingOptions(**settings)


@pytest.mark.parametrize(
    ("propose", "switch"),
    [
        (planar_trimming_candidates, "consider_only_keep_in_slack"),
        (planar_trimming_candidates, "normalize_variables"),
        (corner_removal_candidates, "use_vectorized_operations"),
    ],
)
def test_proposal_functions_name_a_switch_that_is_not_boolean(
    propose: Callable[..., tuple[BoolArray, tuple[PlanarCut, ...] | tuple[CornerCut, ...]]],
    switch: str,
) -> None:
    """A numeric proposal switch fails with an error that names the switch."""
    with pytest.raises(TypeError, match=switch):
        propose([[0.1, 0.1], [0.9, 0.9]], 0, [False, True], **{switch: 1})


def test_settings_are_immutable_and_independent_between_regions() -> None:
    """Each planar region positions planes with its own immutable slack settings."""
    bounds = Box(np.array([0.0]), np.array([1.0]))
    first = PlanarRegion(bounds, trimming_options=PlanarTrimmingOptions(trimming_slack=0.25))
    second = PlanarRegion(bounds, trimming_options=PlanarTrimmingOptions(trimming_slack=0.75))
    samples = np.array([[0.1], [0.9]])
    _, first_payload = first.propose_trimming(samples, 0, [False, True])
    _, second_payload = second.propose_trimming(samples, 0, [False, True])
    assert isinstance(first_payload[0], PlanarCut)
    np.testing.assert_allclose(first_payload[0].anchor, np.array([0.7]), atol=1e-12)
    assert isinstance(second_payload[0], PlanarCut)
    np.testing.assert_allclose(second_payload[0].anchor, np.array([0.3]), atol=1e-12)
    with pytest.raises(FrozenInstanceError):
        first.trimming_options.trimming_slack = 0.8  # type: ignore[misc]


@pytest.mark.parametrize("region_type", [PlanarRegion, BoundingBoxRegion, ConvexHullRegion])
def test_planar_settings_survive_initialization_generation_update_and_growth(
    region_type: type[PlanarRegion] | type[BoundingBoxRegion] | type[ConvexHullRegion],
) -> None:
    """Construction, update, and growth keep each region's planar proposal settings."""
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
        assert isinstance(payloads[0], PlanarCut)
        np.testing.assert_allclose(payloads[0].anchor, np.array([0.35, 0.5]), rtol=0, atol=1e-12)
    assert region.definition is None
    np.testing.assert_allclose(initialized.sampling_box.as_array(), [[0.1, 0.1], [0.9, 0.9]])


def test_corner_settings_survive_lifecycle_and_control_enumeration() -> None:
    """Corner lifecycle operations keep away-only proposals and their slack."""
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
    assert isinstance(payloads[0], CornerCut)
    np.testing.assert_allclose(payloads[0].anchor, np.array([0.7, 0.7]), atol=1e-12)
    assert grown.trimming_options.corners_to_test == "away"
    assert grown.trimming_options.trimming_slack == pytest.approx(0.25)
    assert region.definition is None


def test_all_references_can_define_a_plane_toward_nonkept_evidence() -> None:
    """All-reference proposals use geometry from nonkept reference rows."""
    points = np.array([[0.0, 0.0], [-0.8, -0.2], [0.0, -0.8]])
    region = PlanarRegion(
        Box(np.array([-1.0, -1.0]), np.array([1.0, 1.0])),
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


def test_corner_normalization_uses_nonkept_sample_spans() -> None:
    """Corner normalization uses the spans of nonkept samples."""
    points = np.array([[2.0, 4.0], [4.0, 2.0], [8.0, 8.0], [100.0, 10.0]])
    domain = Box(np.array([0.0, 0.0]), np.array([100.0, 10.0]))
    # The region starts as its whole domain, so the envelope is the domain and an update keeps
    # it (candidate-regions:CR03). Membership then differs only by the cut.
    region = CornerRemovalRegion(
        domain,
        trimming_options=CornerTrimmingOptions(corners_to_test="away"),
    ).initialize_from_box(domain)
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
    """Tiny but nonzero spans and reference vectors still separate a rejected row."""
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
    """Normalized planes use a tiny finite span instead of a unit scale."""
    points = np.array([[0.0, 0.0], [1e-18, 1.0], [2e-18, 1.5]])
    domain = Box(np.array([-1e-17, -2.0]), np.array([1e-17, 2.0]))
    # The region starts as its whole domain, so the envelope is the domain and an update keeps
    # it (candidate-regions:CR03). Membership then differs only by the cut.
    region = PlanarRegion(
        domain,
        tolerance=0.0,
        trimming_options=PlanarTrimmingOptions(reference_designs="center", tolerance=0.0),
    ).initialize_from_box(domain)
    removal, information = region.propose_trimming(points, 2, [True, True, False])
    trial = region.apply_trimming(points, ~removal[:, 0], information)
    # In normalized coordinates the retained half-space is 1.5*x + y <= 3.5.
    np.testing.assert_array_equal(
        trial.classify([[0.0, 1.6], [2e-18, 1.5]]).is_inside, [True, False]
    )


@pytest.mark.parametrize("propose", [planar_cut_candidates, corner_cut_candidates])
@pytest.mark.parametrize("slack", [-0.1, 2.0])
def test_simple_trimming_helpers_reject_an_extrapolating_slack(
    propose: Callable[..., tuple[PlanarCut, ...] | tuple[CornerCut, ...]], slack: float
) -> None:
    """A slack outside [0, 1] would extrapolate the anchor, so both helpers reject it."""
    with pytest.raises(ValueError, match=r"slack must lie in \[0, 1\]"):
        propose([1.0], [[0.0]], slack=slack)


def test_simple_trimming_helpers_place_separators_at_the_analytic_midpoint() -> None:
    """Simple trimming helpers place separators at the analytic midpoint."""
    domain = Box(np.array([-1.0]), np.array([1.0]))
    # The kept endpoint -1 and the rejected endpoint 1 have the midpoint zero.
    plane_cuts = planar_cut_candidates([1.0], [[-1.0]])
    corner_cuts = corner_cut_candidates([1.0], [[-1.0]])
    assert plane_cuts, "distinct endpoints require a separating plane proposal"
    assert corner_cuts, "distinct endpoints require a separating corner proposal"
    for cut in plane_cuts:
        np.testing.assert_allclose(cut.anchor, [0.0], atol=1e-12)
        region = PlanarRegion(domain).generated(domain.as_array(), (cut,))
        np.testing.assert_array_equal(region.classify(domain.as_array()).is_inside, [True, False])
    for corner in corner_cuts:
        np.testing.assert_allclose(corner.anchor, [0.0], atol=1e-12)
        corner_region = CornerRemovalRegion(domain).generated(domain.as_array(), (corner,))
        np.testing.assert_array_equal(
            corner_region.classify(domain.as_array()).is_inside, [True, False]
        )


def test_trimming_span_outside_the_float_range_reports_unavailable_geometry() -> None:
    """A span that overflows float64 reports unavailable geometry, not zero removals."""
    # The span 1e308 - (-1e308) = 2e308 exceeds the float64 maximum of 1.8e308.
    points = [[-1e308, 1e-308], [1e308, -1e-308]]
    with pytest.raises(TrimmingGeometryUnavailableError, match="floating-point range"):
        planar_trimming_candidates(points, 1, [True, False])
    with (
        np.errstate(over="raise"),
        pytest.raises(TrimmingGeometryUnavailableError, match="floating-point range"),
    ):
        corner_removal_candidates(points, 1, [True, False])


@pytest.mark.parametrize("vectorized", [False, True])
def test_away_corner_proposal_removes_only_the_target(vectorized: bool) -> None:
    """The away corner removes only the target and keeps both kept rows."""
    samples = np.array([[0, 0], [1, 1], [0.75, 0.75]])
    masks, cuts = corner_removal_candidates(
        samples,
        0,
        [0, 1, 1],
        corners_to_test="away",
        use_vectorized_operations=vectorized,
    )
    assert masks[0, 0] and not np.any(masks[1:])
    assert cuts


def test_planar_reference_choices_apply_keep_only_slack() -> None:
    """Each planar reference policy honors keep-only slack in target removal."""
    points = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    keep = np.array([False, False, True, True, True])
    for reference in ("all", "keep", "boundary", "boundary-center", "center"):
        removal, cuts = planar_trimming_candidates(
            points,
            0,
            keep,
            reference_designs=reference,
            trimming_slack=0.25,
            consider_only_keep_in_slack=False,
            normalize_variables=False,
            tolerance=0.0,
        )
        assert removal.shape == (5, len(cuts))
        assert len(cuts) > 0
        # With zero tolerance, all-row slack keeps the rejected boundary row.
        np.testing.assert_array_equal(removal[0], False)
        keep_only, _ = planar_trimming_candidates(
            points,
            0,
            keep,
            reference_designs=reference,
            trimming_slack=0.25,
            consider_only_keep_in_slack=True,
            normalize_variables=False,
            tolerance=0.0,
        )
        # Keep-only slack evidence permits a cut that removes that row.
        assert np.any(keep_only[0])


def test_corner_modes_and_keep_only_slack_control_target_removal() -> None:
    """Corner modes and keep-only slack control which rows a proposal removes."""
    points = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    keep = np.array([False, False, True, True, True])
    all_removal, all_cuts = corner_removal_candidates(
        points,
        1,
        keep,
        corners_to_test="all",
        use_vectorized_operations=False,
    )
    away_removal, away_cuts = corner_removal_candidates(
        points,
        1,
        keep,
        corners_to_test="away",
        normalize_variables=False,
        consider_only_keep_in_slack=False,
        use_vectorized_operations=True,
    )
    # A two-dimensional box has four orthant directions.
    assert all_removal.shape == (5, 4)
    assert len(all_cuts) == 4
    assert away_removal.shape == (5, 1)
    assert len(away_cuts) == 1
    assert np.any(all_removal[1])
    assert not away_removal[1, 0]
    # Slack evidence from kept rows only lets the away proposal remove the rejected point.
    keep_only_corner, _ = corner_removal_candidates(
        points, 1, keep, corners_to_test="away", consider_only_keep_in_slack=True
    )
    assert keep_only_corner[1, 0]


def test_vectorized_corner_masks_match_scalar_membership() -> None:
    """Vectorized and scalar corner calculations give the same removal masks."""
    points = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    keep = np.array([False, False, True, True, True])
    all_removal, _ = corner_removal_candidates(
        points,
        1,
        keep,
        corners_to_test="all",
        use_vectorized_operations=False,
    )
    vectorized, _ = corner_removal_candidates(
        points, 1, keep, corners_to_test="all", use_vectorized_operations=True
    )
    assert {tuple(column) for column in all_removal.T} == {tuple(column) for column in vectorized.T}


def test_one_dimensional_planar_slack_changes_the_retained_interval() -> None:
    """Planar slack changes the retained interval in one dimension."""
    # Slack interpolates the separator between the rejected 0 and the kept 1. Zero slack keeps
    # only the kept endpoint; half slack also keeps the probe 0.75.
    for slack, expected in ((0.0, [False, False]), (0.5, [False, True])):
        _, candidates = planar_trimming_candidates(
            [[0.0], [1.0]],
            0,
            [False, True],
            reference_designs="keep",
            trimming_slack=slack,
            normalize_variables=False,
            tolerance=0.0,
        )
        probe = PlanarRegion(Box(np.array([0.0]), np.array([1.0])), cuts=candidates)
        np.testing.assert_array_equal(
            probe.classify([[0.0], [0.75]], include_bounding_box=False).is_inside, expected
        )


@pytest.mark.parametrize("propose", [planar_trimming_candidates, corner_removal_candidates])
def test_empty_keep_set_returns_zero_proposals(
    propose: Callable[..., tuple[BoolArray, tuple[PlanarCut, ...] | tuple[CornerCut, ...]]],
) -> None:
    """An empty keep set returns zero proposals without an error."""
    removal, cuts = propose([[0.1, 0.1], [0.9, 0.9]], 0, [False, False])
    assert removal.shape == (2, 0)
    assert cuts == ()


@pytest.mark.parametrize("stored_tolerance", [None, 0.8])
def test_proposal_tolerance_and_stored_tolerance_keep_masks_equal_to_applied_membership(
    stored_tolerance: float | None,
) -> None:
    """Proposal masks match the applied membership for proposal and stored tolerances."""
    samples = np.array([[0.0], [0.55], [1.0]])
    region = PlanarRegion(
        Box(np.array([0.0]), np.array([1.0])),
        tolerance=stored_tolerance,
        trimming_options=PlanarTrimmingOptions(tolerance=0.2),
    ).generated(samples)
    inside = region.classify(samples).is_inside
    masks, cuts = region.propose_trimming(samples, 0, [False, False, True])
    # The proposal tolerance 0.2 only makes rows eligible as references. It does not move the
    # anchor from the raw midpoint 0.5 to 0.6.
    assert len(cuts) == 1
    assert isinstance(cuts[0], PlanarCut)
    np.testing.assert_allclose(cuts[0].anchor, np.array([0.5]), rtol=0, atol=1e-12)
    # The mask replays the stored membership tolerance. With 0.8, the cut x >= 0.5 accepts the
    # target, so the mask removes no row, as the applied cut does.
    expected = [True, False, False] if stored_tolerance is None else [False, False, False]
    np.testing.assert_array_equal(masks[:, 0], expected)
    trial = region.apply_trimming(samples, inside & ~masks[:, 0], cuts)
    np.testing.assert_array_equal(inside & trial.classify(samples).is_inside, ~masks[:, 0])


# Four rows with three coordinates; row 3 is the target and the other rows are keep rows.
_CAP_SAMPLES = [[0.1, 0.2, 0.3], [0.9, 0.1, 0.5], [0.4, 0.8, 0.2], [0.6, 0.5, 0.9]]
_CAP_KEEP = [True, True, True, False]
_UNIT_CUBE = Box(np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]))


# The complete corner search counts ``2**3 = 8`` orientations and the away search counts one.
# The planar keep references are the three keep rows plus the centroid, four candidates. A call
# without a keep row returns zero proposals before the cap check, so even a cap of zero passes.
@pytest.mark.parametrize(
    ("propose", "keep", "settings", "proposals"),
    [
        (corner_removal_candidates, _CAP_KEEP, {"maximum_candidates": 4}, None),
        (corner_removal_candidates, _CAP_KEEP, {"maximum_candidates": 8}, 8),
        (
            corner_removal_candidates,
            _CAP_KEEP,
            {"corners_to_test": "away", "maximum_candidates": 1},
            1,
        ),
        (corner_removal_candidates, [False] * 4, {"maximum_candidates": 0}, 0),
        (planar_trimming_candidates, _CAP_KEEP, {"maximum_candidates": 3}, None),
        (planar_trimming_candidates, _CAP_KEEP, {"maximum_candidates": 4}, 4),
    ],
)
def test_maximum_candidates_rejects_enumerations_above_the_cap(
    propose: Callable[..., tuple[BoolArray, tuple[PlanarCut, ...] | tuple[CornerCut, ...]]],
    keep: list[bool],
    settings: dict[str, str | int],
    proposals: int | None,
) -> None:
    """A candidate count above the cap raises a work-limit error before enumeration."""
    if proposals is None:
        with pytest.raises(GeometryUnavailableError, match="maximum_candidates") as caught:
            propose(_CAP_SAMPLES, 3, keep, **settings)
        # Component trimming records a work limit as an incomplete search, not an arithmetic error.
        assert caught.value.status == "work-limit"
        assert not isinstance(caught.value, TrimmingGeometryUnavailableError)
    else:
        removal, cuts = propose(_CAP_SAMPLES, 3, keep, **settings)
        assert removal.shape == (4, proposals)
        assert len(cuts) == proposals


def test_trimming_options_reject_a_boolean_or_negative_candidate_cap() -> None:
    """The trimming options reject a Boolean or negative ``maximum_candidates``."""
    with pytest.raises(TypeError, match="maximum_candidates"):
        PlanarTrimmingOptions(maximum_candidates=True)
    with pytest.raises(ValueError, match="maximum_candidates"):
        CornerTrimmingOptions(maximum_candidates=-1)


@pytest.mark.parametrize("maximum_candidates", [1, 2**14_999], ids=["small-cap", "large-cap"])
def test_maximum_candidates_refuses_counts_beyond_decimal_text(maximum_candidates: int) -> None:
    """Counts and caps beyond Python's decimal-text limit still give the work-limit error."""
    # 15000 coordinates ask for ``2**15000`` orientations, 4516 decimal digits. Python refuses
    # decimal text above 4300 digits, and the check runs before the orientation table exists.
    samples = np.zeros((2, 15_000))
    samples[1] = 1.0
    with pytest.raises(GeometryUnavailableError, match=r"2\*\*15000") as caught:
        corner_removal_candidates(samples, 0, [False, True], maximum_candidates=maximum_candidates)
    assert caught.value.status == "work-limit"


# The ``_CAP_SAMPLES`` fixture needs four planar candidates and eight corner orientations,
# so a cap of three or seven refuses it.
@pytest.mark.parametrize(
    "region",
    [
        BoundingBoxRegion(_UNIT_CUBE, trimming_options=PlanarTrimmingOptions(maximum_candidates=3)),
        ConvexHullRegion(_UNIT_CUBE, trimming_options=PlanarTrimmingOptions(maximum_candidates=3)),
        PlanarRegion(_UNIT_CUBE, trimming_options=PlanarTrimmingOptions(maximum_candidates=3)),
        CornerRemovalRegion(
            _UNIT_CUBE, trimming_options=CornerTrimmingOptions(maximum_candidates=7)
        ),
    ],
    ids=["box", "hull", "planar", "corner"],
)
def test_regions_pass_their_candidate_cap_to_the_proposals(
    region: BoundingBoxRegion | ConvexHullRegion | PlanarRegion | CornerRemovalRegion,
) -> None:
    """Each region passes the candidate cap of its trimming options to the proposals."""
    with pytest.raises(GeometryUnavailableError, match="maximum_candidates") as caught:
        region.propose_trimming(_CAP_SAMPLES, 3, _CAP_KEEP)
    assert caught.value.status == "work-limit"
