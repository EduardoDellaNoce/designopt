# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test bounding-box, convex-hull, and analytical candidate regions.

Also test the shared region evidence record and the component layout.
"""

from __future__ import annotations

import pickle
from dataclasses import replace

import numpy as np
import pytest

from designoptpy.core.evaluation import DeficitScoringPolicy
from designoptpy.core.geometry import Box
from designoptpy.sso import (
    AnalyticalRegion,
    BoundingBoxRegion,
    CandidateRegion,
    ComponentLayout,
    ConvexHullRegion,
    CornerRemovalRegion,
    PlanarRegion,
    RegionDefinition,
)
from designoptpy.sso.regions.base import RankDeficientEvidenceError
from designoptpy.sso.regions.corner import CornerCut
from designoptpy.sso.regions.geometry import (
    GeometryUnavailableError,
)


@pytest.mark.parametrize(
    "region_type", [BoundingBoxRegion, PlanarRegion, CornerRemovalRegion, ConvexHullRegion]
)
def test_ungenerated_regions_enforce_outer_bounds_and_unavailable_measure(
    region_type: type[BoundingBoxRegion]
    | type[ConvexHullRegion]
    | type[PlanarRegion]
    | type[CornerRemovalRegion],
) -> None:
    """An ungenerated region keeps outer-domain membership and reports no measure."""
    region = region_type(Box(np.zeros(2), np.ones(2)))
    classification = region.classify(np.array([[-1.0, -1.0], [0.5, 0.5], [2.0, 2.0]]))
    np.testing.assert_array_equal(classification.is_inside, [False, True, False])
    assert classification.score[1] <= 0.0
    assert np.all(classification.score[[0, 2]] > 0.0)
    assert region.active_design.shape == (0, 2)
    assert region.measure is None


@pytest.mark.parametrize(
    "region_type", [BoundingBoxRegion, ConvexHullRegion, PlanarRegion, CornerRemovalRegion]
)
def test_candidate_bounds_require_positive_width(
    region_type: type[BoundingBoxRegion]
    | type[ConvexHullRegion]
    | type[PlanarRegion]
    | type[CornerRemovalRegion],
) -> None:
    """A zero-width design interval cannot define a candidate domain."""
    with pytest.raises(ValueError, match="positive width"):
        region_type(Box(np.array([0.0, 1.0]), np.array([1.0, 1.0])))


@pytest.mark.parametrize(
    ("region_type", "field"),
    [
        (BoundingBoxRegion, "box"),
        (ConvexHullRegion, "sampling_bounds"),
        (PlanarRegion, "sampling_bounds"),
        (CornerRemovalRegion, "sampling_bounds"),
    ],
)
@pytest.mark.parametrize(
    "envelope",
    [Box(np.array([-0.5, 0.0]), np.array([0.5, 1.0])), Box(np.zeros(3), np.ones(3))],
)
def test_region_rejects_a_stored_box_outside_its_domain(
    region_type: type[BoundingBoxRegion]
    | type[ConvexHullRegion]
    | type[PlanarRegion]
    | type[CornerRemovalRegion],
    field: str,
    envelope: Box,
) -> None:
    """A stored candidate or proposal box must lie in the domain and match its dimension."""
    with pytest.raises(ValueError, match=field):
        region_type(Box(np.zeros(2), np.ones(2)), **{field: envelope})


def test_bounding_box_fit_and_growth() -> None:
    """A box fit uses only inside rows, and growth stays within the outer domain."""
    # The retained extrema are (0.2, 0.3) and (0.7, 0.8).
    region = BoundingBoxRegion.fit(
        Box(np.zeros(2), np.ones(2)),
        np.array([[0.2, 0.3], [0.7, 0.8], [0.9, 0.1]]),
        [True, True, False],
    )
    classification = region.classify([[0.5, 0.5], [0.9, 0.5]])
    np.testing.assert_array_equal(classification.is_inside, [True, False])
    # Growth by 0.2 moves each face and clips it to [0, 1].
    grown = region.expanded(0.2)
    assert grown.box is not None
    np.testing.assert_allclose(grown.box.as_array(), [[0, 0.1], [0.9, 1]])


def test_bounding_box_generation_slack_update_and_growth() -> None:
    """Proposal slack expands only the sampling box, not the retained box or its measure."""

    points = np.array(
        [[0, 0], [2, 1], [-1, 0], [3, 1], [0, -2], [2, 4]],
        dtype=float,
    )
    labels = np.array([True, True, False, False, False, False])
    strict = BoundingBoxRegion(Box(np.array([-2.0, -3.0]), np.array([4.0, 5.0]))).generated(
        points, labels
    )
    relaxed = BoundingBoxRegion(
        Box(np.array([-0.5, -1.0]), np.array([2.5, 3.0])),
        sampling_box_slack=1.0,
    ).generated(points, labels)
    # The kept corners [0, 0] and [2, 1] define area two.
    assert strict.box is not None
    np.testing.assert_allclose(strict.box.as_array(), [[0, 0], [2, 1]])
    np.testing.assert_allclose(strict.sampling_box.as_array(), [[0, 0], [2, 1]])
    # Unit slack permits the full supplied proposal domain.
    np.testing.assert_allclose(relaxed.sampling_box.as_array(), [[-0.5, -1], [2.5, 3]])
    assert strict.measure == pytest.approx(2.0, abs=1e-12)
    assert strict.definition.is_shape.shape == (6,)  # type: ignore[union-attr]
    replacement = BoundingBoxRegion(Box(np.array([-1.0]), np.array([4.0]))).generated(
        [[0.0], [1.0]]
    )
    # Replacement evidence moves the retained upper endpoint to two.
    replacement = replacement.update_candidate_space([[2.0]], [True])
    # Growth by a quarter of the five-unit domain adds 1.25 per side, clipped at minus one.
    replacement = replacement.expanded(0.25)
    assert replacement.box is not None
    np.testing.assert_allclose(replacement.box.as_array(), [[-1.0], [3.25]])


def test_expanded_fitted_box_samples_new_envelope() -> None:
    """A fitted box's proposal envelope follows its expanded geometry."""
    region = BoundingBoxRegion.fit(Box([0], [1]), [[0.4], [0.6]], [True, True]).expanded(0.2)
    np.testing.assert_allclose(region.sampling_box.as_array(), [[0.2], [0.8]], atol=1e-12)


@pytest.mark.parametrize("constructor", [BoundingBoxRegion, ConvexHullRegion])
def test_generate_replaces_update_accumulates(
    constructor: type[BoundingBoxRegion] | type[ConvexHullRegion],
) -> None:
    """Regeneration discards prior evidence, while an incremental update retains it."""
    first = constructor(Box([0], [1])).generated([[0.1], [0.4]])
    replacement = first.generated([[0.6], [0.9]])
    update = first.update_candidate_space([[0.6], [0.9]])
    assert not replacement.classify([[0.2]]).is_inside[0]
    assert update.classify([[0.2], [0.8]]).is_inside.all()


@pytest.mark.parametrize("labels", [[np.nan, 1], [2, 1], ["yes", "no"], [1 + 0j, 0j]])
@pytest.mark.parametrize("region_type", [BoundingBoxRegion, ConvexHullRegion])
def test_fitting_rejects_corrupt_raw_labels(
    labels: list[float | int | complex | str],
    region_type: type[BoundingBoxRegion]
    | type[ConvexHullRegion]
    | type[PlanarRegion]
    | type[CornerRemovalRegion],
) -> None:
    """Public fits reject invalid labels before Boolean conversion."""
    with pytest.raises(ValueError, match="is_inside"):
        region_type.fit(Box([0], [1]), [[0], [1]], labels)


def test_box_fit_rejects_inside_evidence_outside_declared_domain() -> None:
    """An inside row outside the outer domain cannot survive as active box evidence."""
    with pytest.raises(ValueError, match="inside"):
        BoundingBoxRegion.fit(Box([0], [1]), [[-1], [0.5]], [1, 1])
    region = BoundingBoxRegion.fit(Box([0], [1]), [[-1], [0.5], [0.75]], [0, 1, 1])
    np.testing.assert_allclose(region.active_design, [[0.5], [0.75]], atol=1e-12)


def test_box_apply_restricts_old_evidence_and_new_labels_override_duplicates() -> None:
    """Removed or duplicate history cannot stretch a newly trimmed box."""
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


def test_box_trial_copy_ranks_like_the_full_refit_without_evidence() -> None:
    """A box trial copy has the full refit's box, membership, and measure, but no evidence."""
    bounds = Box(np.array([0.0]), np.array([1.0]))
    original = BoundingBoxRegion.fit(bounds, [[0.0], [0.5], [1.0]], [True, True, True])
    arguments = ([[0.2], [0.8], [1.0]], [True, True, False], ())
    full = original.apply_trimming(*arguments)
    trial = original.apply_trimming(*arguments, trial=True)
    assert trial.box == full.box
    assert trial.measure == full.measure
    queries = [[0.0], [0.2], [0.5], [0.8], [1.0]]
    np.testing.assert_array_equal(
        trial.classify(queries).is_inside, full.classify(queries).is_inside
    )
    assert trial.definition is None
    assert full.definition is not None
    new_rows = arguments[0]
    np.testing.assert_array_equal(
        original.trial_membership(new_rows, arguments[1]), full.classify(new_rows).is_inside
    )
    assert original.trial_membership(new_rows, [True, True, True]) is None


def test_box_outside_only_update_retains_other_history() -> None:
    """An outside-only label update removes its duplicate and keeps other history."""
    bounds = Box(np.array([0.0]), np.array([1.0]))
    original = BoundingBoxRegion.fit(bounds, [[0.0], [0.5], [1.0]], [True, True, True])
    updated = original.apply_trimming([[1.0]], [False], ())
    np.testing.assert_allclose(updated.box.as_array(), [[0.0], [0.5]], atol=1e-12)
    np.testing.assert_array_equal(
        updated.classify([[0.0], [0.5], [1.0]]).is_inside, [True, True, False]
    )


def test_convex_hull_membership() -> None:
    """Hull membership requires every facet inequality, not only the bounding box."""
    points = np.array([[0, 0], [1, 0], [0, 1], [0.2, 0.2]])
    region = ConvexHullRegion.fit(Box(np.zeros(2), np.ones(2)), points, np.ones(4, dtype=bool))
    classification = region.classify([[0.2, 0.2], [0.8, 0.8]])
    np.testing.assert_array_equal(classification.is_inside, [True, False])


def test_convex_hull_shape_marks_only_vertices_and_uses_physical_units() -> None:
    """Interior hull evidence is not a shape vertex, and the measure uses physical units."""

    points = np.array(
        [[10, 100], [20, 100], [10, 200], [12, 120]],
        dtype=float,
    )
    hull = ConvexHullRegion.fit(
        Box(np.array([10.0, 100.0]), np.array([20.0, 200.0])),
        points,
        np.ones(4, dtype=bool),
        normalize_variables=True,
    )
    # The right triangle has legs 10 and 100, so its area is 10 * 100 / 2 = 500.
    assert hull.measure == pytest.approx(500.0, abs=1e-7)
    assert hull.definition is not None
    np.testing.assert_array_equal(hull.definition.is_shape, [True, True, True, False])
    np.testing.assert_array_equal(
        hull.classify([[12, 120], [18, 180], [20, 100]]).is_inside,
        [True, False, True],
    )


_SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
_ROTATION = np.array([[np.cos(0.37), -np.sin(0.37)], [np.sin(0.37), np.cos(0.37)]])


@pytest.mark.parametrize(
    ("scale", "transform", "translation"),
    [
        (1.0, np.eye(2), np.zeros(2)),
        (3.0, _ROTATION, np.array([1e12, -1e12])),
        (8.0, np.eye(2), np.array([1e15, -1e15])),
        (1e-15, np.eye(2), np.zeros(2)),
    ],
)
@pytest.mark.parametrize("normalize_variables", [False, True])
@pytest.mark.parametrize("reverse_vertices", [False, True])
def test_convex_hull_classification_is_translation_and_scale_invariant(
    scale: float,
    transform: np.ndarray,
    translation: np.ndarray,
    normalize_variables: bool,
    reverse_vertices: bool,
) -> None:
    """Coordinate transforms and vertex order do not change hull classification."""
    vertices = scale * (_SQUARE @ transform.T) + translation
    # The center is inside, a point beyond one edge is outside, and a vertex is on the hull.
    queries = np.array([[0.5, 0.5], [1.5, 0.5], [1.0, 1.0], [-0.25, 0.5]])
    queries = scale * (queries @ transform.T) + translation
    bounds = Box(np.min(vertices, axis=0) - scale, np.max(vertices, axis=0) + scale)
    region = ConvexHullRegion.fit(
        bounds,
        vertices[::-1] if reverse_vertices else vertices,
        np.ones(4, dtype=bool),
        normalize_variables=normalize_variables,
    )
    classification = region.classify(queries)
    np.testing.assert_array_equal(classification.is_inside, [True, False, True, False])
    assert classification.score[0] < 0.0
    assert classification.score[1] > 0.0


def test_normalized_anisotropic_hull_is_immutable_and_has_analytic_measure() -> None:
    """A normalized hull with very different widths keeps its exact area and read-only arrays."""
    points = np.array([[0, 0], [1, 0], [1, 1e-15], [0, 1e-15]])
    region = ConvexHullRegion.fit(
        Box([0, 0], [1, 1e-15]), points, np.ones(4, dtype=bool), normalize_variables=True
    )
    # The physical widths are 1 and 1e-15, so the area is 1e-15.
    assert region.measure == pytest.approx(1e-15, rel=1e-12, abs=0)
    assert region.classify([[0.5, 0.5e-15]]).is_inside[0]
    with pytest.raises(ValueError):
        region.vertices[:] = 0
    with pytest.raises(ValueError):
        region.equations[:] = 0


def test_balanced_simplex_has_analytic_normalized_measure() -> None:
    """A four-dimensional unit simplex has the measure 1/24 in a unit-volume box."""
    widths = np.array([1e3, 1e3, 1e-3, 1e-3])
    points = np.vstack((np.zeros(4), np.diag(widths)))
    hull = ConvexHullRegion.fit(
        Box(np.zeros(4), widths), points, [True] * 5, normalize_variables=True
    )
    # A d-dimensional unit simplex has volume 1/d!. The product of these widths is one.
    assert hull.measure == pytest.approx(1.0 / 24.0, rel=1e-12)
    assert hull.classify((widths / 8.0)[None, :]).is_inside[0]


def test_normalized_hull_keeps_a_representable_area_in_an_overflowing_domain() -> None:
    """A normalized hull keeps a representable area although the domain area overflows."""
    points = np.array([[0.0, 0.0], [1e150, 0.0], [0.0, 1e150]])
    hull = ConvexHullRegion.fit(
        Box(np.zeros(2), np.full(2, 1e155)), points, [True] * 3, normalize_variables=True
    )
    # The triangle with legs 1e150 has the unit-domain area 5e-11 in [0, 1e155]**2.
    # The physical area is 5e-11 * 1e310 = 5e299, but the plain product 1e310 overflows.
    assert hull.measure == pytest.approx(5e299, rel=1e-12)


def test_physical_hull_with_an_overflowing_volume_keeps_its_membership() -> None:
    """A physical hull whose volume overflows keeps its membership and reports no measure."""
    # The simplex of the origin and six axis points 1e60 has the volume 1e360 / 720,
    # above the float64 range. A point is inside when its coordinate sum is at most 1e60.
    points = np.vstack((np.zeros(6), 1e60 * np.eye(6)))
    hull = ConvexHullRegion.fit(Box(np.zeros(6), np.full(6, 1e60)), points, [True] * 7)
    assert hull.measure is None
    np.testing.assert_array_equal(
        hull.classify(np.array([np.full(6, 1e59), np.full(6, 5e59)])).is_inside, [True, False]
    )


def test_subnormal_normalized_hull_reports_unrepresentable_physical_facets() -> None:
    """A subnormal normalized hull reports its infinite physical facets as unavailable."""
    with pytest.raises(GeometryUnavailableError, match="physical hull facet") as caught:
        ConvexHullRegion.fit(
            Box([0.0], [1e-320]), [[2e-321], [8e-321]], [True, True], normalize_variables=True
        )
    assert caught.value.status == "arithmetic-unavailable"


def test_thin_normalized_hull_reports_facets_that_disagree_with_its_evidence() -> None:
    """A thin normalized hull reports facets that disagree with its evidence as unavailable."""
    # The unit coordinate (y + 1.5) / 3 lies near 0.5, so each facet offset rounds by up
    # to about 1e-16 when it is transformed back to physical coordinates. The allowance is
    # 64 * eps times terms of at most 1e-4 for this 1e-4-thick triangle, about 1.4e-18.
    # The slanted-facet vertex residuals, about 8.7e-17, exceed it about 60 times.
    with pytest.raises(GeometryUnavailableError) as caught:
        ConvexHullRegion.fit(
            Box([-2.0, -1.5], [2.0, 1.5]),
            [[-1.0, 0.0], [0.0, 0.0001], [1.0, 0.0]],
            [True, True, True],
            normalize_variables=True,
        )
    assert caught.value.status == "hull-consistency"


def test_hull_growth_keeps_the_subclass_and_the_evidence_option() -> None:
    """A grown fitted hull keeps its subclass and ``keep_only_defining_evidence``."""

    class ChildHull(ConvexHullRegion):
        """Subclass whose growth must stay a subclass."""

    points = np.array([[0.2, 0.2], [0.8, 0.2], [0.5, 0.8]])
    region = ChildHull.fit(
        Box([0.0, 0.0], [1.0, 1.0]), points, [True] * 3, keep_only_defining_evidence=True
    )
    grown = region.expanded(0.05)
    assert type(grown) is ChildHull
    assert grown.keep_only_defining_evidence


@pytest.mark.parametrize("width", [1.0, 1e-20])
@pytest.mark.parametrize("normalize_direction", [False, True])
def test_square_hull_growth_preserves_direction_after_unit_change(
    width: float, normalize_direction: bool
) -> None:
    """Symmetric hull growth keeps its direction and size when the physical unit changes."""
    domain = Box([0.0, 0.0], [width, width])
    points = width * np.array([[0.4, 0.4], [0.6, 0.4], [0.4, 0.6], [0.6, 0.6]])
    region = ConvexHullRegion.fit(
        domain,
        points,
        [True] * 4,
        normalize_variables=True,
        normalize_growth_direction=normalize_direction,
    )
    grown = region.expanded(0.1)
    # Each corner moves 0.1 along a Euclidean unit diagonal: 0.4 - 0.1 / sqrt(2).
    np.testing.assert_allclose(
        domain.unit_coordinates(grown.sampling_box.as_array()),
        [[0.32928932188134525, 0.32928932188134525], [0.6707106781186548, 0.6707106781186548]],
        atol=1e-12,
    )
    assert grown.classify(points).is_inside.all()


def test_hull_membership_tolerance_is_retained_and_outer_bounds_stay_hard() -> None:
    """A retained hull facet tolerance accepts nearby points but never relaxes the outer domain."""
    points = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
    region = ConvexHullRegion.fit(
        Box([0, 0], [1, 1]), points, [1, 1, 1, 1], classification_tolerance=0.01
    )
    probes = [[0.5, 0.5], [0.8, 0.5], [0.805, 0.5], [0.82, 0.5], [1.001, 0.5]]
    np.testing.assert_array_equal(
        region.classify(probes).is_inside, [True, True, True, False, False]
    )
    assert region.classify(probes).score[2] <= 0
    assert region.generated(points).classify([[0.805, 0.5]]).is_inside[0]
    assert region.expanded(0).classify([[0.805, 0.5]]).is_inside[0]


def test_hull_pickle_retains_independent_read_only_geometry() -> None:
    """A restored hull keeps independent, read-only copies of its vertices and facets."""
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    region = ConvexHullRegion.fit(Box([0, 0], [1, 1]), points, [1, 1, 1, 1])
    points[:] = 0.5
    restored = pickle.loads(pickle.dumps(region))
    np.testing.assert_array_equal(restored.classify([[0.1, 0.9], [1.1, 0.5]]).is_inside, [1, 0])
    with pytest.raises(ValueError):
        restored.vertices[0, 0] = 0.5
    with pytest.raises(ValueError):
        restored.equations[0, 0] = 0.5


def test_hull_apply_restricts_history_using_new_inside_evidence() -> None:
    """Hull trimming removes excluded corners and duplicate labels but keeps interior history."""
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


def test_hull_inside_only_update_can_use_full_dimensional_history() -> None:
    """A sparse inside-only hull update merges with full-dimensional history."""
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


def test_normalized_hull_apply_preserves_a_full_dimensional_tiny_span() -> None:
    """Normalized hull trimming keeps a representable tiny-span triangle full-dimensional."""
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


def test_pending_hull_is_its_box_and_a_consistent_refresh_keeps_the_box() -> None:
    """A pending hull is its seed box, and consistent inside evidence does not shrink it."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    region = ConvexHullRegion(bounds).initialize_from_box(Box([0.3, 0.3], [0.7, 0.7]))
    # The seed box [0.3, 0.7]^2 has area 0.16.
    assert region.measure == pytest.approx(0.16, abs=1e-12)
    grown = region.expanded(0.1)
    assert grown.vertices is None
    np.testing.assert_allclose(grown.sampling_box.as_array(), [[0.2, 0.2], [0.8, 0.8]])
    # Growth by 0.1 moves each face to [0.2, 0.8]^2, with area 0.36.
    assert grown.measure == pytest.approx(0.36, abs=1e-12)
    samples = np.random.default_rng(3).uniform(0.4, 0.6, (30, 2))
    # All-inside interior samples also fit the box corners, so the area stays 0.36.
    refreshed = grown.apply_trimming(samples, np.ones(30, dtype=bool), ())
    assert refreshed.measure == pytest.approx(0.36, abs=1e-12)
    assert refreshed.classify([[0.2, 0.2], [0.8, 0.8]]).is_inside.all()


def test_flat_pending_hull_has_flat_box_membership_and_zero_measure() -> None:
    """A point seed accepts only itself and has measure zero."""
    region = ConvexHullRegion(Box([0.0, 0.0], [1.0, 1.0])).initialize_from_box(
        Box([0.4, 0.5], [0.4, 0.5])
    )
    np.testing.assert_array_equal(
        region.classify([[0.4, 0.5], [0.2, 0.5]]).is_inside, [True, False]
    )
    assert region.measure == 0.0


def test_pending_hull_fit_beyond_the_corner_limit_reports_work_limit() -> None:
    """Pending-hull corner enumeration beyond its limit reports a work-limit status."""
    # A 17-variable box has 2**17 = 131,072 corners, more than the limit of 100,000.
    bounds = Box(np.zeros(17), np.ones(17))
    region = ConvexHullRegion(bounds).initialize_from_box(bounds)
    with pytest.raises(GeometryUnavailableError) as unavailable:
        region.apply_trimming(np.full((1, 17), 0.5), [True], ())
    assert unavailable.value.status == "work-limit"


def test_hull_variant_score_policy_changes_the_score_but_not_the_labels() -> None:
    """A hull variant score policy changes the score but not the labels."""
    square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    domain = Box([-1.0, -1.0], [2.0, 2.0])
    plain = ConvexHullRegion.fit(domain, square, [True] * 4, classification_tolerance=0.0)
    variant = replace(plain, compute_variant_score=True)
    weighted = replace(
        plain, compute_variant_score=True, variant_score_policy=DeficitScoringPolicy(3.0)
    )
    # (1.2, 0.5) violates only the facet x <= 1, by 0.2; (0.5, 0.5) has all margins 0.5.
    probes = [[1.2, 0.5], [0.5, 0.5]]
    np.testing.assert_array_equal(variant.classify(probes).is_inside, [False, True])
    np.testing.assert_array_equal(weighted.classify(probes).is_inside, [False, True])
    # The default variant score is the Euclidean norm of the violations; weight three triples it.
    assert variant.classify(probes).score[0] == pytest.approx(0.2, abs=1e-12)
    assert weighted.classify(probes).score[0] == pytest.approx(0.6, abs=1e-12)
    # Inside rows score the negative geometric mean of their margins.
    assert variant.classify(probes).score[1] == pytest.approx(-0.5, abs=1e-12)
    with pytest.raises(TypeError, match="variant_score_policy"):
        replace(plain, variant_score_policy="max")  # type: ignore[arg-type]


@pytest.mark.parametrize("scores", [[np.nan, -1.0], [1j, -1.0], ["low", "high"]])
def test_analytical_scores_that_are_not_real_numbers_raise(
    scores: list[float | complex | str],
) -> None:
    """A NaN, complex, or text analytical score is a failed evaluation, not an outside label."""
    region = AnalyticalRegion(Box([0.0], [1.0]), score_function=lambda samples: scores)
    with pytest.raises(ValueError, match="real scores without NaN"):
        region.classify([[0.2], [0.8]])


def test_analytical_infinite_scores_keep_their_labels() -> None:
    """Negative infinite analytical scores are inside, and positive infinite scores are outside."""
    region = AnalyticalRegion(
        Box([0.0], [1.0]), score_function=lambda samples: np.array([-np.inf, np.inf])
    )
    np.testing.assert_array_equal(region.classify([[0.2], [0.8]]).is_inside, [True, False])


def test_unconstrained_analytical_region_scores_every_row_minus_infinity() -> None:
    """Without a score function and a box check, every row is inside with the score -inf."""
    region = AnalyticalRegion(Box([0.0, 0.0], [1.0, 1.0]), consider_sampling_box=False)
    # The declared bounds do not limit membership, so a row beyond them is also inside.
    result = region.classify([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [2.0, -1.0]])
    np.testing.assert_array_equal(result.is_inside, [True, True, True, True])
    np.testing.assert_array_equal(result.score, np.full(4, -np.inf))


def test_analytical_region_supports_queries_but_rejects_mutation() -> None:
    """An analytical region answers queries but rejects mutation, updates, and expansion."""

    definition = RegionDefinition(
        np.array([[0.25], [0.75]]),
        np.array([True, False]),
        np.array([True, True]),
    )
    region = AnalyticalRegion(
        Box(np.array([0.0]), np.array([1.0])),
        score_function=lambda samples: samples[:, 0] - 0.5,
        sampling_bounds=Box(np.array([0.1]), np.array([0.9])),
        definition=definition,
    )
    assert isinstance(region, CandidateRegion)
    assert region.definition is not None
    np.testing.assert_allclose(region.definition.samples, [[0.25], [0.75]], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(region.definition.is_inside, [True, False])
    np.testing.assert_array_equal(region.definition.is_shape, [True, True])
    for values in (
        region.definition.samples,
        region.definition.is_inside,
        region.definition.is_shape,
    ):
        assert not values.flags.writeable
        with pytest.raises(ValueError):
            values.flat[0] = 0
    np.testing.assert_array_equal(
        region.classify([[0.25], [0.75], [1.25]]).is_inside,
        [True, False, False],
    )
    assert region.measure is None
    with pytest.raises(NotImplementedError, match="does not support updates"):
        region.update_candidate_space([[0.5]], [True])
    with pytest.raises(NotImplementedError, match="does not support expansion"):
        region.expanded(0.1)


def test_definition_rejects_nonfinite_evidence() -> None:
    """A region evidence record rejects a NaN coordinate at construction."""
    with pytest.raises(ValueError, match="finite"):
        RegionDefinition([[np.nan]], [True])


@pytest.mark.parametrize("labels", [[np.nan], [2], [1j], ["yes"]])
def test_definition_rejects_labels_that_are_not_binary(
    labels: list[float | int | complex | str],
) -> None:
    """A region evidence record rejects NaN, integer two, complex, and text labels."""
    with pytest.raises(ValueError, match="is_inside"):
        RegionDefinition([[0.0]], labels)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_region_update_rejects_nonfinite_design_coordinates(value: float) -> None:
    """A region update rejects a NaN or infinite design coordinate."""
    with pytest.raises(ValueError, match="samples"):
        PlanarRegion(Box([0], [1])).update_candidate_space([[value]])


def test_region_equality_uses_exact_sample_shape_and_content() -> None:
    """Region evidence equality is exact in sample shape and content, not approximate."""
    first = RegionDefinition([[0.2], [0.8]], [1, 1])
    assert first == RegionDefinition(np.array([[0.2], [0.8]]), [True, True])
    assert first != RegionDefinition([[0.2], [0.800000000001]], [1, 1])


def test_component_layout_rejects_lossy_or_incomplete_inputs() -> None:
    """A component layout rejects lossy index conversion and incomplete coordinate coverage."""

    with pytest.raises(ValueError, match="finite nonnegative integers"):
        ComponentLayout((np.array([0.9]), np.array([1.1])), 2)
    with pytest.raises(ValueError, match="positive non-Boolean integer"):
        ComponentLayout((np.array([0]),), True)
    with pytest.raises(ValueError, match="positive non-Boolean integer"):
        ComponentLayout((np.array([0]),), 1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="missing"):
        ComponentLayout((np.array([0]),), 2)


def test_component_layout_stores_read_only_snapshots() -> None:
    """Caller aliases and returned arrays cannot change a component layout."""

    source = np.array([0, 1])
    layout = ComponentLayout((source,), 2)
    source[0] = 1
    np.testing.assert_array_equal(layout.indices[0], [0, 1])
    assert not layout.indices[0].flags.writeable
    with pytest.raises(ValueError):
        layout.indices[0][0] = 1


def test_hull_rank_overflow_is_reported_as_unavailable_not_rank_deficient() -> None:
    """A hull trial whose rank arithmetic overflows reports unavailable geometry, not low rank."""
    # Trimming rejects a rank-deficient trial and still reports a complete search, so a
    # false low rank would hide an arithmetic failure. Here the largest singular value
    # sqrt(10) * 1e308 overflows, but the trial is the interval of length 1e308.
    line = ConvexHullRegion(Box([0.0], [1e308]))
    rows = np.array([[0.0]] + [[1e308]] * 10)
    trial = line.apply_trimming(rows, np.ones(rows.shape[0], dtype=bool), (), trial=True)
    assert trial.measure == 1e308
    # In two variables, offsets of 2e308 overflow, so the trial reports unavailable geometry.
    plane = ConvexHullRegion(Box([-1e308, -1.0], [1e308, 1.0]))
    rows = np.array([[-1e308, 0.0], [1e308, 0.0], [0.0, 1.0]])
    with pytest.raises(GeometryUnavailableError) as unavailable:
        plane.apply_trimming(rows, np.ones(3, dtype=bool), (), trial=True)
    assert unavailable.value.status == "arithmetic-unavailable"
    assert not isinstance(unavailable.value, RankDeficientEvidenceError)
    # These cases overflow later: the rank tolerance of a triangle, an interval length,
    # and the infinite domain width of a normalized fit.
    late_overflows = (
        (Box([0.0, 0.0], [1e308, 1e308]), [[0.0, 0.0], [8e307, 0.0], [0.0, 8e307]], False),
        (Box([-1e308], [1e308]), [[-1e308], [0.0], [1e308]], False),
        (Box([-1e308, -1.0], [1e308, 1.0]), [[-1e307, 0.0], [1e307, 0.0], [0.0, 1.0]], True),
    )
    for bounds, case_rows, normalized in late_overflows:
        region = ConvexHullRegion(bounds, normalize_variables=normalized)
        with pytest.raises(GeometryUnavailableError) as unavailable:
            region.apply_trimming(np.array(case_rows), np.ones(3, dtype=bool), (), trial=True)
        assert not isinstance(unavailable.value, RankDeficientEvidenceError)


def test_label_query_returns_classify_labels_without_score_errors() -> None:
    """The label-only query gives the classify labels without the box score-range error."""
    bounds = Box(np.zeros(2), np.ones(2))
    samples = np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.9, 0.9]])
    labels = np.array([True, True, True, False])
    # The corner region removes the open orthant above (0.5, 0.5).
    corner = CornerRemovalRegion(bounds).generated(
        samples,
        (CornerCut(np.array([0.5, 0.5]), np.array([True, True])),),
        envelope=bounds,
    )
    regions = [
        BoundingBoxRegion.fit(bounds, samples, labels),
        ConvexHullRegion.fit(bounds, samples, labels),
        ConvexHullRegion.fit(bounds, samples, labels, compute_variant_score=True),
        corner,
        replace(corner, compute_variant_score=True),
    ]
    # The grid holds rows on every boundary and outside the domain, to test ties and bounds.
    axis = np.linspace(-0.25, 1.25, 13)
    queries = np.column_stack([np.repeat(axis, axis.size), np.tile(axis, axis.size)])
    for region in regions:
        np.testing.assert_array_equal(region.contains(queries), region.classify(queries).is_inside)
    np.testing.assert_array_equal(
        corner.contains(queries, include_bounding_box=False),
        corner.classify(queries, include_bounding_box=False).is_inside,
    )

    # The normalized box violation of (1e300, 0) overflows, so classify raises.
    tiny = Box(np.zeros(2), np.full(2, 1e-300))
    far = np.array([[1e300, 0.0]])
    box_region = BoundingBoxRegion.fit(tiny, tiny.as_array(), np.ones(2, dtype=bool))
    with pytest.raises(ValueError, match="not finite"):
        box_region.classify(far)
    np.testing.assert_array_equal(box_region.contains(far), [False])


@pytest.mark.parametrize("region_type", [BoundingBoxRegion, ConvexHullRegion])
def test_defining_evidence_option_bounds_evidence_and_keeps_the_fit(
    region_type: type[BoundingBoxRegion] | type[ConvexHullRegion],
) -> None:
    """The defining-evidence option keeps only defining rows and the same box or hull fit."""
    rng = np.random.default_rng(5)
    bounds = Box(np.zeros(2), np.ones(2))
    start = np.array([[0.2, 0.5], [0.8, 0.5], [0.5, 0.2], [0.5, 0.8]])
    regions = [
        region_type.fit(bounds, start, np.ones(4, dtype=bool), keep_only_defining_evidence=flag)
        for flag in (False, True)
    ]
    # Inside rows lie in the disk of radius 0.3, inside the earlier fit, so no update
    # restricts an earlier defining row.
    for _ in range(5):
        rows = rng.uniform(0.0, 1.0, (50, 2))
        labels = np.linalg.norm(rows - 0.5, axis=1) < 0.3
        regions = [region.apply_trimming(rows, labels, ()) for region in regions]
    full, compact = regions
    assert full.definition is not None and compact.definition is not None
    # Without the option, the evidence holds every distinct row.
    assert full.definition.samples.shape[0] == 4 + 5 * 50
    assert compact.definition.samples.shape[0] < 30
    assert full.measure is not None and compact.measure is not None
    assert compact.measure == pytest.approx(full.measure, rel=1e-12)
