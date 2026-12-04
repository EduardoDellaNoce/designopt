# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test planar-cut and corner-removal candidate regions against hand-calculated geometry.

An orthant is the set of points on one side of an anchor in every coordinate.
"""

from __future__ import annotations

import pickle
from dataclasses import replace
from statistics import NormalDist

import numpy as np
import pytest

from designoptpy.core.evaluation import DeficitScoringPolicy
from designoptpy.core.geometry import Box
from designoptpy.sso import (
    ConvexHullRegion,
    CornerCut,
    CornerRemovalRegion,
    PlanarCut,
    PlanarRegion,
    RegionDefinition,
    prune_corner_cuts,
    prune_planar_cuts,
)
from designoptpy.sso.regions import GeometryUnavailableError, GeometryWorkPolicy, geometry_is_subset
from designoptpy.sso.regions._planar_geometry import unit_directions
from designoptpy.sso.regions.corner import _corner_removed_rows
from designoptpy.sso.regions.geometry import geometry_change_evidence


def _defined(box: Box, cuts: tuple[PlanarCut, ...] = ()) -> PlanarRegion:
    """Return a planar region whose proposal bounds and evidence are the whole box."""
    return PlanarRegion(
        box,
        cuts=cuts,
        sampling_bounds=box,
        definition=RegionDefinition(box.as_array(), np.ones(2, dtype=bool)),
    )


def test_planar_cut_rejects_degenerate_geometry_and_is_immutable() -> None:
    """A planar cut rejects nonfinite or zero vectors and keeps read-only copies of its inputs."""

    for normal in (np.zeros(2), np.array([np.nan, 1.0]), np.array([np.inf, 1.0])):
        with pytest.raises(ValueError, match="inward_normal"):
            PlanarCut(np.zeros(2), normal, np.ones(2))
    with pytest.raises(ValueError, match="anchor"):
        PlanarCut(np.array([np.nan]), np.ones(1), np.ones(1))
    with pytest.raises(ValueError, match="normalization"):
        PlanarCut(np.zeros(1), np.ones(1), np.array([np.inf]))

    anchor = np.array([0.0, 1.0])
    normal = np.array([1.0, -1.0])
    cut = PlanarCut(anchor, normal, np.ones(2))
    anchor[:] = 5.0
    normal[:] = 5.0
    np.testing.assert_allclose(cut.anchor, [0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(cut.inward_normal, [1.0, -1.0], atol=1e-12)
    assert not cut.anchor.flags.writeable
    assert not cut.inward_normal.flags.writeable
    assert not cut.normalization.flags.writeable


def test_corner_cut_requires_boolean_directions_and_is_immutable() -> None:
    """A corner cut rejects numeric directions and keeps read-only copies of its inputs."""

    with pytest.raises(TypeError, match="Boolean"):
        CornerCut(np.zeros(2), np.array([0, 1]))
    with pytest.raises(ValueError, match="anchor"):
        CornerCut(np.array([np.nan]), np.array([True]))

    anchor = np.array([0.0, 1.0])
    direction = np.array([True, False])
    cut = CornerCut(anchor, direction)
    anchor[:] = 5.0
    direction[:] = False
    np.testing.assert_allclose(cut.anchor, [0.0, 1.0], atol=1e-12)
    np.testing.assert_array_equal(cut.corner_direction, [True, False])
    assert not cut.anchor.flags.writeable
    assert not cut.corner_direction.flags.writeable


def test_cut_direction_outside_the_float_range_is_rejected() -> None:
    """A planar cut rejects a direction that overflows the float64 range."""
    with pytest.raises(ValueError, match="direction"):
        # The ratio 1 / 1e-309 = 1e309 exceeds the float64 maximum of 1.8e308.
        PlanarCut([1.5], [-1.0], [1e-309])


def test_planar_and_corner_regions() -> None:
    """A planar cut and a corner removal keep the correct side of their boundaries."""
    planar = PlanarRegion(
        Box(np.zeros(2), np.ones(2)),
        (PlanarCut(np.array([0.5, 0.0]), np.array([1.0, 0.0]), np.ones(2)),),
    )
    # The plane keeps x >= 0.5.
    classification = planar.classify([[0.6, 0.5], [0.4, 0.5]])
    np.testing.assert_array_equal(classification.is_inside, [True, False])
    corner = CornerRemovalRegion(
        Box(np.zeros(2), np.ones(2)),
        (CornerCut(np.array([0.5, 0.5]), np.array([True, True])),),
    )
    # The corner removes only points with both coordinates above 0.5.
    classification = corner.classify([[0.4, 0.8], [0.8, 0.8]])
    np.testing.assert_array_equal(classification.is_inside, [True, False])


def test_candidate_cut_redundancy_pruning() -> None:
    """Pruning keeps the strongest parallel plane and the nondominated corner cuts."""
    one_dimensional = Box(np.array([0.0]), np.array([1.0]))
    planar, _ = prune_planar_cuts(
        (
            PlanarCut(np.array([0.2]), np.array([1.0]), np.ones(1)),
            PlanarCut(np.array([0.4]), np.array([1.0]), np.ones(1)),
            PlanarCut(np.array([0.4]), np.array([2.0]), np.full(1, 2.0)),
        ),
        one_dimensional,
    )
    # The bound x >= 0.4 implies x >= 0.2.
    assert len(planar) == 1
    assert planar[0].threshold == pytest.approx(0.4, abs=1e-7)
    corner = prune_corner_cuts(
        (
            CornerCut(np.array([0.2, 0.2]), np.array([True, True])),
            CornerCut(np.array([0.5, 0.5]), np.array([True, True])),
            CornerCut(np.array([0.5, 0.5]), np.array([False, True])),
        )
    )
    # The upper-right corner at (0.2, 0.2) contains the smaller removal at (0.5, 0.5).
    assert len(corner) == 2
    np.testing.assert_allclose(corner[0].anchor, [0.2, 0.2])


def test_planar_generation_growth_update_measure_and_shape() -> None:
    """Planar growth and updates keep measure, membership, and proposal bounds consistent."""

    samples = np.array([[-2.0], [-0.8], [0.0], [0.9], [2.0]])
    bounds = Box(np.array([-2.0]), np.array([2.0]))
    lower = PlanarCut(np.array([0.0]), np.array([-1.0]), np.ones(1))
    upper = PlanarCut(np.array([0.0]), np.array([1.0]), np.ones(1))
    region = PlanarRegion(
        bounds,
        check_redundant_trimming_update=False,
        check_duplicate_points_update=True,
        measure_estimation_factor=5,
    ).generated(samples, (lower,))
    np.testing.assert_array_equal(
        region.classify([[-1.0], [0.0], [0.1]]).is_inside,
        [True, True, False],
    )
    np.testing.assert_allclose(region.sampling_box.as_array(), [[-2.0], [0.0]])
    # The first cut retains [-2, 0], with length two.
    assert region.measure == pytest.approx(2.0, abs=1e-12)
    # Ten-percent growth of the four-unit domain moves the boundary by 0.4: length 2.4.
    region = region.expanded(0.1)
    np.testing.assert_allclose(region.cuts[0].anchor, [0.4])
    np.testing.assert_allclose(region.sampling_box.as_array(), [[-2.0], [0.4]])
    assert region.measure == pytest.approx(2.4, abs=1e-12)
    region = region.updated(
        (upper,),
        RegionDefinition(samples, np.ones(5, dtype=bool)),
        prune_redundant=False,
    )
    np.testing.assert_array_equal(
        region.classify([[-0.1], [0.2], [0.5]]).is_inside,
        [False, True, False],
    )
    np.testing.assert_allclose(region.sampling_box.as_array(), [[0.0], [0.4]])
    # Adding the opposite cut retains [0, 0.4], with length 0.4.
    assert region.measure == pytest.approx(0.4, abs=1e-12)
    assert region.definition is not None
    assert region.definition.is_shape.shape == region.definition.is_inside.shape


def test_planar_controls_normalize_validate_and_prune() -> None:
    """Planar control flags coerce to Boolean, validate, and prune redundant equal-normal cuts."""

    region = PlanarRegion(
        Box(np.zeros(2), np.ones(2)),
        normalize_growth_direction=0,  # type: ignore[arg-type]
        check_redundant_trimming_growth=1,  # type: ignore[arg-type]
        check_redundant_trimming_update=1,  # type: ignore[arg-type]
        check_duplicate_points_growth=0,  # type: ignore[arg-type]
        check_duplicate_points_update=1,  # type: ignore[arg-type]
        perform_detailed_redundancy_check=0,  # type: ignore[arg-type]
        compute_variant_score=1,  # type: ignore[arg-type]
    )
    assert not region.normalize_growth_direction
    assert region.check_redundant_trimming_growth
    assert region.check_redundancy_cadence == 5
    samples = np.array([[0, 0], [0, 1], [0.5, 0], [0.5, 1], [1, 1]], dtype=float)
    weak = PlanarCut(np.array([0.8, 0.5]), np.array([-1.0, 0.0]), np.ones(2))
    strong = PlanarCut(np.array([0.6, 0.5]), np.array([-1.0, 0.0]), np.ones(2))
    region = region.generated(samples, (weak,)).updated(
        (strong,),
        RegionDefinition(samples, np.ones(samples.shape[0], dtype=bool)),
    )
    assert len(region.cuts) == 1
    np.testing.assert_allclose(region.cuts[0].anchor, [0.6, 0.5])
    for name, value in (
        ("check_redundancy_cadence", 0),
        ("measure_estimation_factor", -1),
    ):
        with pytest.raises(ValueError, match=name):
            PlanarRegion(Box(np.zeros(1), np.ones(1)), **{name: value})


def test_planar_variant_score_and_convex_hull_slice() -> None:
    """Planar variant scores and full or fixed-variable hull reconstructions are exact."""

    bounds = Box(np.zeros(2), np.ones(2))
    samples = np.array(
        [[0, 0], [0, 1], [0.5, 0], [0.5, 1], [0.75, 0.5], [1, 0], [1, 1]],
        dtype=float,
    )
    cuts = (
        PlanarCut(np.array([0.6, 0.0]), np.array([-1.0, 0.0]), np.ones(2)),
        PlanarCut(np.array([0.0, 0.6]), np.array([0.0, -1.0]), np.ones(2)),
    )
    variant = PlanarRegion(bounds, compute_variant_score=True).generated(samples, cuts)
    result = variant.classify([[0.8, 0.8]], include_bounding_box=False)
    assert not result.is_inside[0]
    # Two violated cuts each contribute 0.2, giving the Euclidean score sqrt(0.08).
    assert result.score[0] == pytest.approx(np.sqrt(0.08), abs=1e-7)
    clipped = PlanarRegion(
        bounds,
        check_redundant_trimming_update=False,
    ).generated(
        samples,
        (PlanarCut(np.array([0.75, 0.5]), np.array([-1.0, 0.0]), np.ones(2)),),
    )
    points, index, measure = clipped.convex_hull()
    np.testing.assert_allclose(
        points[np.lexsort((points[:, 1], points[:, 0]))],
        [[0, 0], [0, 1], [0.75, 0], [0.75, 1]],
    )
    assert index.size > 0
    # The clipped rectangle and its horizontal slice both have measure 0.75.
    assert measure == pytest.approx(0.75, abs=1e-7)
    slice_points, slice_index, slice_measure = clipped.convex_hull(fixed_variables=[np.nan, 0.5])
    np.testing.assert_allclose(slice_points.ravel(), [0.0, 0.75])
    assert slice_index.size > 0
    assert slice_measure == pytest.approx(0.75, abs=1e-7)
    with pytest.raises(ValueError, match="one value per design variable"):
        clipped.convex_hull(fixed_variables=[np.nan, 0.5, 0.75])


def test_planar_convex_hull_with_many_cuts_matches_cut_cube_corner() -> None:
    """Many weaker parallel cuts do not change the cut-cube tetrahedron of x + y + z >= 2."""

    bounds = Box(np.zeros(3), np.ones(3))
    corner = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0], [1, 1, 1]], dtype=float)
    cuts = tuple(
        PlanarCut(np.full(3, level / 3), np.ones(3), np.ones(3))
        for level in np.linspace(1.0, 2.0, 40)
    )
    # The level-two plane dominates every weaker plane.
    region = PlanarRegion(bounds).generated(corner, cuts)
    points, _, measure = region.convex_hull()
    # The tetrahedron with these four vertices has volume 1/6.
    np.testing.assert_allclose(points[np.lexsort(points.T[::-1])], corner, atol=1e-12)
    assert measure == pytest.approx(1.0 / 6.0, abs=1e-12)


def test_planar_hull_and_fixed_slice_have_literal_measure() -> None:
    """Exported planar hull vertices and slice measures describe the classified region."""
    region = PlanarRegion(Box([0, 0], [1, 1])).generated([[0.2, 0.2], [0.8, 0.8]])
    vertices, _, area = region.convex_hull()
    # The square [0.2, 0.8]^2 has sides of length 0.6.
    assert area == pytest.approx(0.36, abs=1e-12)
    assert np.all(vertices >= 0.2) and np.all(vertices <= 0.8)
    assert np.all(region.classify(vertices).is_inside)
    _, _, length = region.convex_hull(fixed_variables=[0.5, np.nan])
    assert length == pytest.approx(0.6, abs=1e-12)


def test_explicit_measure_estimates_preserve_cached_meaning() -> None:
    """An explicit measure refinement is cached and does not overwrite the stored measure."""
    region = PlanarRegion(Box([0, 0], [1, 1]), measure_samples=100).generated(
        [[0, 0], [1, 1]], [PlanarCut([0, 0], [1, -1], [1, 1])]
    )
    scalar = region.measure
    refinement = region.estimate_measure(1000, seed=4)
    repeat = region.estimate_measure(1000, seed=4)
    assert refinement.value == pytest.approx(0.5, abs=0.06)
    assert refinement.evaluations == 1000
    assert repeat.cache_hit and repeat.evaluations == 0
    assert repeat.value == pytest.approx(refinement.value, abs=1e-12)
    assert repeat.accepted_count == refinement.accepted_count
    assert region.measure == pytest.approx(scalar, abs=1e-12)


def test_measure_estimate_does_not_depend_on_evaluation_batch_size() -> None:
    """The evaluation batch size does not change a measure estimate, its counts, or intervals."""
    region = PlanarRegion(Box([0, 0], [1, 1]), measure_samples=100).generated(
        [[0, 0], [1, 1]], [PlanarCut([0, 0], [1, -1], [1, 1])]
    )
    # Refresh skips the count-and-seed cache. The batches continue one row-major generator
    # stream, so every batch size classifies the same rows.
    estimates = {
        size: region.estimate_measure(1000, seed=5, refresh=True, evaluation_batch_size=size)
        for size in (None, 1, 7, 1000, 5000)
    }
    reference = estimates[None]
    for size, estimate in estimates.items():
        assert estimate.evaluation_batch_size == size
        assert estimate.evaluations == 1000
        assert estimate.value == reference.value
        assert estimate.accepted_count == reference.accepted_count
        assert estimate.fraction_interval == reference.fraction_interval
        assert estimate.measure_interval == reference.measure_interval
    with pytest.raises(ValueError, match="evaluation_batch_size"):
        region.estimate_measure(1000, seed=5, evaluation_batch_size=0)
    with pytest.raises(TypeError, match="evaluation_batch_size"):
        region.estimate_measure(1000, seed=5, evaluation_batch_size=True)  # type: ignore[arg-type]


def test_zero_and_full_hits_keep_a_positive_width_wilson_interval() -> None:
    """Zero or full sampled hits keep a positive-width Wilson interval, not a certain measure."""
    domain = Box([0.0], [1.0])
    z_squared = NormalDist().inv_cdf(0.975) ** 2
    # The Wilson bound z**2 / (n + z**2) is 3.8415 / 23.8415 = 0.1611 for n = 20 at 95%.
    bound = z_squared / (20 + z_squared)
    empty = PlanarRegion(domain).generated(
        np.empty((0, 1)), (PlanarCut([2.0], [1.0], [1.0]),), envelope=domain
    )
    # The cut x >= 0 keeps every sample, so the full region is still sampled.
    full = PlanarRegion(domain).generated([[0.0], [1.0]], (PlanarCut([0.0], [1.0], [1.0]),))
    none_inside = empty.estimate_measure(20)
    all_inside = full.estimate_measure(20)
    # The standard error is zero, but twenty samples cannot certify an empty or full box.
    assert none_inside.accepted_count == 0 and none_inside.standard_error == 0.0
    assert none_inside.fraction_interval == pytest.approx((0.0, bound), abs=1e-12)
    assert none_inside.measure_interval == pytest.approx((0.0, bound), abs=1e-12)
    assert all_inside.accepted_count == 20 and all_inside.standard_error == 0.0
    assert all_inside.fraction_interval == pytest.approx((1.0 - bound, 1.0), abs=1e-12)
    assert all_inside.confidence_level == pytest.approx(0.95)
    with pytest.raises(ValueError, match="confidence_level"):
        full.estimate_measure(20, confidence_level=1.0)


@pytest.mark.parametrize("region_type", [PlanarRegion, CornerRemovalRegion])
def test_uncut_region_measure_is_the_exact_envelope_measure(
    region_type: type[PlanarRegion] | type[CornerRemovalRegion],
) -> None:
    """An uncut region measures its envelope exactly, without samples."""
    region = region_type(Box([0.0, 0.0], [1.0, 1.0])).generated([[0.2, 0.1], [0.8, 0.6]])
    # The envelope [0.2, 0.8] x [0.1, 0.6] has area 0.3. No sample is drawn, so the
    # intervals have zero width.
    estimate = region.estimate_measure(50)
    assert estimate.value == pytest.approx(0.3, abs=1e-12)
    assert (estimate.evaluations, estimate.accepted_count) == (0, None)
    assert estimate.fraction_interval == (1.0, 1.0)
    assert estimate.measure_interval == pytest.approx((0.3, 0.3), abs=1e-12)


def test_measure_of_a_region_with_many_evidence_rows_stays_available() -> None:
    """A region with 20,000 evidence rows keeps an available measure."""
    evidence = np.random.default_rng(5).random((20_000, 2))
    region = PlanarRegion(Box([0, 0], [1, 1])).generated(
        evidence, [PlanarCut([0, 0], [1, -1], [1, 1])]
    )
    # x >= y keeps half of the unit square. 20,000 evidence rows ask for 200,000 samples,
    # whose standard error is about 0.0011.
    assert region.measure == pytest.approx(0.5, abs=0.01)


def test_redundancy_pruning_preserves_lower_dimensional_geometry() -> None:
    """Pruning cannot remove both of two mutually redundant lower-dimensional bounds."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    cuts = (
        PlanarCut(np.zeros(2), np.array([1.0, -1.0]), np.ones(2)),
        PlanarCut(np.zeros(2), np.array([-1.0, 1.0]), np.ones(2)),
        PlanarCut(np.array([0.5, 0.0]), np.array([1.0, 0.0]), np.ones(2)),
        PlanarCut(np.array([0.0, 0.5]), np.array([0.0, 1.0]), np.ones(2)),
    )
    reduced, _ = prune_planar_cuts(cuts, bounds)
    points = np.array([[0.25, 0.25], [0.5, 0.5], [0.75, 0.75], [0.75, 0.5]])
    labels = np.all(
        np.column_stack([points @ cut.direction >= cut.threshold - 1e-12 for cut in reduced]),
        axis=1,
    )
    np.testing.assert_array_equal(labels, [False, True, True, False])


def test_zero_planar_growth_retains_boundary_diagonal() -> None:
    """Zero growth keeps a diagonal cut anchored at an outer corner."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    cut = PlanarCut(np.zeros(2), np.array([1.0, -1.0]), np.ones(2))
    region = PlanarRegion(bounds).generated(np.array([[0, 0], [1, 1], [1, 0]]), [cut])
    assert not region.expanded(0).classify([[0.2, 0.8]]).is_inside[0]


@pytest.mark.parametrize("region_type", [PlanarRegion, CornerRemovalRegion])
def test_no_cut_region_can_ignore_its_definition_box(
    region_type: type[PlanarRegion] | type[CornerRemovalRegion],
) -> None:
    """A query without the evidence box still uses the outer design domain."""
    region = region_type(Box([0.0, 0.0], [1.0, 1.0])).generated([[0.2, 0.2], [0.8, 0.8]])
    assert region.classify([[0.1, 0.1]], include_bounding_box=False).is_inside[0]
    assert not region.classify([[0.1, 0.1]]).is_inside[0]


@pytest.mark.parametrize("region_type", [PlanarRegion, CornerRemovalRegion])
def test_pending_region_can_ignore_its_envelope(
    region_type: type[PlanarRegion] | type[CornerRemovalRegion],
) -> None:
    """A pending region query without its envelope [0.4, 0.6] uses the domain [0, 1]."""
    pending = region_type(Box([0.0], [1.0])).initialize_from_box(Box([0.4], [0.6]))
    assert not pending.classify([[0.2]]).is_inside[0]
    assert pending.classify([[0.2]], include_bounding_box=False).is_inside[0]


def test_planar_query_tolerance_is_not_limited_by_the_proposal_box() -> None:
    """A planar query tolerance accepts rows beyond a tight proposal box."""
    bounds = Box([0.0], [1.0])
    region = PlanarRegion(bounds, tolerance=0.0).generated(
        [[0.5], [1.0]], (PlanarCut([0.5], [1.0], [1.0]),), envelope=bounds
    )
    # The proposal box [0.5, 1] uses the configured tolerance 0, so a query tolerance
    # of 0.1 tests the envelope [0, 1] instead and accepts x = 0.45.
    np.testing.assert_allclose(region.sampling_box.as_array(), [[0.5], [1.0]])
    assert not region.classify([[0.45]]).is_inside[0]
    assert region.classify([[0.45]], distance_to_plane_tolerance=0.1).is_inside[0]


@pytest.mark.parametrize("width", [1e-16, 1e-9, 1.0, 1e9])
def test_halfspace_membership_scales_with_its_coordinates(width: float) -> None:
    """Half-space labels and scores do not depend on the physical unit."""
    region = _defined(Box([0], [width]), (PlanarCut([width / 2], [1], [width]),))
    classification = region.classify([[0], [width / 2], [width]], include_bounding_box=False)
    np.testing.assert_array_equal(classification.is_inside, [False, True, True])
    # Dividing differences by the domain width gives the same deficit in every unit.
    assert classification.score[0] == pytest.approx(0.5, abs=1e-13)
    # The upper box boundary has zero residual and controls the combined score.
    assert classification.score[2] == pytest.approx(0.0, abs=1e-13)


def test_translated_membership_and_query_rows_keep_local_tolerances() -> None:
    """Translation and a distant query row do not relax a local plane tolerance."""
    region = PlanarRegion(
        Box([1000, 0], [1001, 1e6]),
        cuts=(PlanarCut([1000.5, 0], [1, 0], [1, 1]),),
    )
    # The row lies 1e-9 outside the plane. A tolerance scaled by the distant coordinate
    # 1e6 would be about 2e-9 and would accept it.
    row = [1000.5 - 1e-9, 0.5]
    alone = region.classify([row], include_bounding_box=False)
    together = region.classify([row, [1001, 1e6]], include_bounding_box=False)
    assert not alone.is_inside[0]
    np.testing.assert_array_equal(together.is_inside, [False, True])
    assert together.score[0] == pytest.approx(alone.score[0], abs=1e-13)


def test_each_cut_anchor_is_inside_its_own_half_space() -> None:
    """Each cut anchor lies inside its own half-space despite projection roundoff."""
    # The threshold form anchor @ w - x @ w excluded 40 of these 200 seeded anchors.
    rng = np.random.default_rng(1)
    box = Box(np.zeros(6), np.ones(6))
    for _ in range(200):
        cut = PlanarCut(rng.uniform(0.0, 1.0, 6), rng.normal(size=6), rng.uniform(0.1, 10.0, 6))
        region = PlanarRegion(box, cuts=(cut,))
        assert region.classify(cut.anchor[None, :], include_bounding_box=False).is_inside[0]


def test_projection_outside_the_float_range_is_unavailable() -> None:
    """A projection outside the float64 range reports unavailable geometry, not a label."""
    # The difference 1e308 - (-1e308) = 2e308 exceeds the float64 maximum of 1.8e308.
    region = PlanarRegion(Box([-1e308], [1e308]), cuts=(PlanarCut([1e308], [1.0], [1.0]),))
    with pytest.raises(GeometryUnavailableError) as unavailable:
        region.classify([[-1e308]], include_bounding_box=False)
    assert unavailable.value.status == "arithmetic-unavailable"


def test_planar_label_query_returns_classify_labels_without_unused_arithmetic() -> None:
    """The planar label query matches classify and skips projections that the box excludes."""
    # Forty tangent cuts of the circle of radius 0.3 around (0.5, 0.5) bound a polygon.
    angles = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    cuts = tuple(PlanarCut(0.5 + 0.3 * normal, -normal, np.ones(2)) for normal in normals)
    bounds = Box(np.zeros(2), np.ones(2))
    envelope = Box([0.1, 0.1], [0.9, 0.9])
    region = PlanarRegion(bounds, cuts=cuts, sampling_bounds=envelope)
    # The grid holds rows on and off the planes and on the envelope faces. More than 32
    # cuts and many rows make the query test the cuts in several chunks.
    axis = np.linspace(0.0, 1.0, 41)
    queries = np.column_stack([np.repeat(axis, axis.size), np.tile(axis, axis.size)])
    for candidate in (region, replace(region, compute_variant_score=True)):
        for include_bounding_box in (True, False):
            for tolerance in (None, 0.05):
                np.testing.assert_array_equal(
                    candidate.contains(
                        queries, include_bounding_box, distance_to_plane_tolerance=tolerance
                    ),
                    candidate.classify(
                        queries, include_bounding_box, distance_to_plane_tolerance=tolerance
                    ).is_inside,
                )
    # The corner (0, 0) is outside the envelope, and the center is inside every cut.
    np.testing.assert_array_equal(region.contains(queries[:1]), [False])
    np.testing.assert_array_equal(region.contains([[0.5, 0.5]]), [True])

    # The row -1e308 is in the domain but outside the envelope [0, 1e308]. Its projection
    # on the cut at 1e308 overflows, so classify raises; the box alone labels it outside.
    overflowing = PlanarRegion(
        Box([-1e308], [1e308]),
        cuts=(PlanarCut([1e308], [1.0], [1.0]),),
        sampling_bounds=Box([0.0], [1e308]),
    )
    with pytest.raises(GeometryUnavailableError):
        overflowing.classify([[-1e308]])
    np.testing.assert_array_equal(overflowing.contains([[-1e308]]), [False])
    with pytest.raises(GeometryUnavailableError) as unavailable:
        overflowing.contains([[-1e308]], include_bounding_box=False)
    assert unavailable.value.status == "arithmetic-unavailable"


def test_planar_label_query_stops_at_first_removing_cut() -> None:
    """A planar label query skips later cut arithmetic after the first cut removes a row."""
    bounds = Box([-1.0, -1.0], [1.0, 1.0])
    # The first cut keeps x >= 0. The second keeps y >= 0.9 with the direction weight
    # 1e308. Both cuts lie in one chunk of the query.
    first = PlanarCut([0.0, 0.0], [1.0, 0.0], [1.0, 1.0])
    second = PlanarCut([0.0, 0.9], [0.0, 1e308], [1.0, 1.0])
    region = PlanarRegion(bounds, cuts=(first, second), sampling_bounds=bounds)

    # (-0.9, -0.9) violates the first cut, and its projection on the second cut overflows.
    np.testing.assert_array_equal(region.contains([[-0.9, -0.9]]), [False])
    # (0.5, 0.5) needs the finite second projection, which removes it.
    np.testing.assert_array_equal(
        region.contains([[-0.9, -0.9], [0.5, 0.5], [0.5, 0.95]]), [False, False, True]
    )
    # (0.5, -0.9) passes the first cut, so its overflow is needed arithmetic and raises.
    with pytest.raises(GeometryUnavailableError) as unavailable:
        region.contains([[-0.9, -0.9], [0.5, -0.9]])
    assert unavailable.value.status == "arithmetic-unavailable"


@pytest.mark.parametrize("width", [1e-16, 1e-9, 1.0])
def test_redundant_cut_preserves_analytic_interval(width: float) -> None:
    """A plane behind the lower bound does not change the analytic interval in any unit."""
    cut = PlanarCut([-width / 2], [1], [width])
    region = _defined(Box([0], [width]), (cut,))
    vertices, _, length = region.convex_hull()
    np.testing.assert_allclose(vertices, [[0], [width]], rtol=1e-12, atol=width * 1e-12)
    assert length == pytest.approx(width, rel=1e-12)


def test_fixed_slice_keeps_small_free_interval_and_plane_tolerance() -> None:
    """A fixed slice near its plane keeps plane tolerance and a tiny free interval."""
    box = Box([0, 0], [1, 1e-9])
    region = _defined(box, (PlanarCut([0.5, 0], [1, 0], [1, 1]),))
    vertices, _, length = region.convex_hull(tolerance=1e-9, fixed_variables=[0.5 - 1e-12, np.nan])
    np.testing.assert_allclose(vertices, [[0], [1e-9]], rtol=1e-12, atol=1e-21)
    assert length == pytest.approx(1e-9, rel=1e-12)
    empty, _, zero = region.convex_hull(fixed_variables=[0.4, np.nan])
    assert empty.size == 0
    assert zero == pytest.approx(0, abs=1e-21)


def test_box_redundancy_is_removed_before_intersection_budget() -> None:
    """Box-redundant cuts are removed before they can exhaust the intersection budget."""
    box = Box(np.zeros(6), np.ones(6))
    # Twenty-four box-redundant cuts leave the six-dimensional unit box with volume one.
    cuts = tuple(PlanarCut(-np.ones(6), np.arange(1, 7) + index, np.ones(6)) for index in range(24))
    result = _defined(box, cuts).convex_hull_evidence(maximum_candidates=1000)
    assert result.complete and result.status == "complete"
    assert result.measure == pytest.approx(1, abs=1e-11)
    np.testing.assert_allclose(result.vertices.min(axis=0), np.zeros(6), atol=1e-12)
    np.testing.assert_allclose(result.vertices.max(axis=0), np.ones(6), atol=1e-12)


def test_unavailable_hull_does_not_mean_empty_geometry() -> None:
    """A work-limited hull reports unavailable geometry, not empty or unchanged geometry."""
    # The cut x + y >= 1 makes the region need reconstruction work; an uncut box does not.
    region = _defined(Box([0, 0], [1, 1]), (PlanarCut([0.5, 0.5], [1.0, 1.0], [1.0, 1.0]),))
    result = region.convex_hull_evidence(maximum_candidates=1)
    assert not result.complete and result.status == "work-limit"
    assert result.vertices is None and result.simplices is None and result.measure is None
    assert region.classify([[0.5, 0.5]]).is_inside[0]
    policy = GeometryWorkPolicy(maximum_cells=1, maximum_combinations=1)
    # Unavailable change evidence has no change value, so it cannot certify an unchanged region.
    evidence = geometry_change_evidence(region, region, policy=policy)
    assert evidence.change is None and not evidence.complete and evidence.status == "work-limit"
    with pytest.raises(GeometryUnavailableError, match="maximum_candidates"):
        region.convex_hull(maximum_candidates=1)
    with pytest.raises(GeometryUnavailableError) as unavailable:
        geometry_is_subset(region, replace(region), policy=policy)
    assert unavailable.value.status == "work-limit"


def test_empty_completed_hull_keeps_zero_measure() -> None:
    """An infeasible half-space gives complete empty geometry, not unavailable geometry."""
    region = _defined(Box([0], [1]), (PlanarCut([2], [1], [1]),))
    result = region.convex_hull_evidence()
    assert result.complete and result.status == "complete"
    assert result.vertices.size == 0
    assert result.measure == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("width", [1e-16, 1.0, 1e9])
def test_growth_uses_the_same_fraction_in_every_physical_unit(width: float) -> None:
    """Ten-percent growth moves [0.4, 0.6] to [0.3, 0.7] in every physical unit."""
    box = Box([0], [width])
    region = PlanarRegion(box).generated([[0.4 * width], [0.6 * width]])
    expanded = region.expanded(0.1)
    np.testing.assert_allclose(expanded.sampling_box.as_array() / width, [[0.3], [0.7]], atol=1e-12)
    np.testing.assert_array_equal(
        expanded.classify(np.array([[0.31], [0.69], [0.8]]) * width).is_inside,
        [True, True, False],
    )


def test_unit_directions_keep_small_and_large_finite_vectors() -> None:
    """Unit directions keep finite nonzero vectors whose squares overflow or underflow."""
    # The squares of 1e-300 and 1e308 leave the float64 range, but the scaled rows do not.
    np.testing.assert_allclose(
        unit_directions(np.array([[1e-300, 0], [1e308, 1e308], [0, 0]])),
        [[1, 0], [2**-0.5, 2**-0.5], [0, 0]],
        atol=1e-12,
    )


@pytest.mark.parametrize("normalization", [-1.0, 0.0])
def test_planar_cut_rejects_a_normalization_at_or_below_zero(normalization: float) -> None:
    """A planar cut rejects a zero or negative normalization, which would reverse its side."""
    with pytest.raises(ValueError, match="normalization"):
        PlanarCut([0.5], [1.0], [normalization])


@pytest.mark.parametrize("region_type", [PlanarRegion, CornerRemovalRegion])
def test_growth_moves_the_cuts_of_a_region_without_evidence(
    region_type: type[PlanarRegion] | type[CornerRemovalRegion],
) -> None:
    """Growth of a region with cuts but no evidence moves its cuts, not only its envelope."""
    domain = Box([0.0, 0.0], [1.0, 1.0])
    region: PlanarRegion | CornerRemovalRegion
    if region_type is PlanarRegion:
        cut = PlanarCut([0.5, 0.5], [1.0, 0.0], [1.0, 1.0])
        region = PlanarRegion(domain, cuts=(cut,), sampling_bounds=domain)
    else:
        corner = CornerCut([0.5, 0.5], [True, True])
        region = CornerRemovalRegion(
            domain, cuts=(corner,), sampling_bounds=domain, growth_direction_type="diagonal"
        )
    grown = region.expanded(0.1)
    assert not np.array_equal(grown.cuts[0].anchor, [0.5, 0.5])
    assert grown.definition is not None


def test_growth_drops_moved_cuts_that_touch_the_domain_only_at_a_corner() -> None:
    """Growth drops every moved cut that keeps the whole domain, also at an exact tie."""
    domain = Box(np.zeros(8), np.ones(8))
    # Both cuts have nonpositive normals and anchors at the upper corner, so each holds on
    # the whole box and touches it only there. Growth clips the moved anchors to that
    # corner, so the smallest box projection equals the threshold exactly.
    cuts = (
        PlanarCut(np.ones(8), [-1.0] + [-0.1] * 7, np.ones(8)),
        PlanarCut(np.ones(8), -np.ones(8), np.ones(8)),
    )
    grown = PlanarRegion(domain, cuts=cuts, sampling_bounds=domain).expanded(0.01)
    # Without evidence, the grown region has no cuts and no definition.
    assert grown.cuts == ()
    assert grown.definition is None


def test_cheap_planar_pruning_has_only_the_equal_normal_rule() -> None:
    """Cheap pruning applies only the equal-normal rule and keeps the cut order and anchors."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    weak = PlanarCut([0.2, 0.0], [1.0, 0.0], [1.0, 1.0])
    other = PlanarCut([0.0, 0.5], [0.0, 1.0], [1.0, 1.0])
    strong = PlanarCut([0.4, 0.0], [1.0, 0.0], [1.0, 1.0])
    kept, _ = prune_planar_cuts((weak, other, strong), bounds, detailed=False)
    assert kept == (other, strong)
    retaining = PlanarCut([-1.0, 0.0], [1.0, 0.0], [1.0, 1.0])
    excluding = PlanarCut([2.0, 0.0], [1.0, 0.0], [1.0, 1.0])
    assert prune_planar_cuts((retaining,), bounds, detailed=False)[0] == (retaining,)
    kept, _ = prune_planar_cuts((other, excluding), bounds, detailed=False)
    assert kept == (other, excluding)


def test_corner_measure_is_exact_under_the_cell_cap_and_estimated_above_it() -> None:
    """A corner measure is exact under the cell cap and sampled when the cap is zero."""
    domain = Box([0.0, 0.0], [1.0, 1.0])
    cut = CornerCut([0.5, 0.5], [True, True])
    exact = CornerRemovalRegion(domain, cuts=(cut,), sampling_bounds=domain, measure_samples=7)
    # The unit square without its upper-right quarter has measure 0.75.
    assert exact.measure == 0.75
    assert exact.estimate_measure().fraction_interval == (0.75, 0.75)
    estimate = exact.estimate_measure(7)
    assert estimate.evaluations == 0
    assert estimate.accepted_count is None
    sampled = replace(exact, measure_maximum_cells=0).estimate_measure(7)
    assert sampled.evaluations == 7
    assert sampled.accepted_count is not None


def test_corner_growth_scales_by_a_tiny_domain_width() -> None:
    """Corner growth scales by a tiny domain width, with no floor in absolute units."""
    domain = Box([0.0, 0.0], [1e-20, 1.0])
    region = CornerRemovalRegion(domain).generated(
        [[0.1e-20, 0.85]], (CornerCut([0.9e-20, 0.9], [True, True]),), envelope=domain
    )
    # In unit coordinates the first axis limits the inside row, so the anchor moves along
    # it. A floor of scale one for this width would select the second axis.
    anchor = region.expanded(0.05).cuts[0].anchor
    assert anchor[0] > 0.9e-20
    assert anchor[1] == 0.9


def test_corner_measure_falls_back_when_cell_arithmetic_underflows() -> None:
    """The corner measure falls back to sampling when the product of cell widths underflows."""
    domain = Box([0.0, 0.0], [1e-200, 1e-200])
    cut = CornerCut([0.5e-200, 0.5e-200], [True, True])
    region = CornerRemovalRegion(domain, cuts=(cut,), sampling_bounds=domain)
    estimate = region.estimate_measure(32)
    assert estimate.sample_count == 32
    assert estimate.evaluations == 32
    assert estimate.accepted_count is not None


@pytest.mark.parametrize("region_type", [PlanarRegion, CornerRemovalRegion])
def test_applied_proposal_removes_exactly_the_rows_of_its_mask(
    region_type: type[PlanarRegion] | type[CornerRemovalRegion],
) -> None:
    """Each applied trial cut removes exactly the current members in its proposal mask."""
    rng = np.random.default_rng(5)
    # Continuous random rows lie off every boundary, so rounding decides no label.
    points = rng.random((60, 3))
    keep = np.sum((points - 0.5) ** 2, axis=1) < 0.12
    region = region_type(Box(np.zeros(3), np.ones(3))).generated(points)
    inside = region.classify(points).is_inside
    first = int(np.flatnonzero(~keep & inside)[0])
    rows = np.flatnonzero(inside)
    masks, cuts = region.propose_trimming(
        points[rows], int(np.flatnonzero(rows == first)[0]), keep[rows]
    )
    removal = np.zeros(points.shape[0], dtype=bool)
    removal[rows] = masks[:, 0]
    region = region.apply_trimming(points, inside & ~removal, cuts[:1])
    inside = region.classify(points).is_inside
    assert region.exact_proposal_masks
    rows = np.flatnonzero(inside)
    # The region already holds one cut, so the current members pass an earlier cut.
    target = int(np.flatnonzero(~keep[rows])[0])
    masks, cuts = region.propose_trimming(points[rows], target, keep[rows])
    assert len(cuts) > 1
    for column, cut in enumerate(cuts):
        removal = np.zeros(points.shape[0], dtype=bool)
        removal[rows] = masks[:, column]
        labels = inside & ~removal
        trial = region.apply_trimming(points, labels, (cut,), trial=True)
        np.testing.assert_array_equal(inside & trial.classify(points).is_inside, labels)


def test_planar_update_prunes_with_the_exact_half_space_proof() -> None:
    """Planar update pruning keeps the stronger bound x >= 0.4 by an exact half-space proof."""
    domain = Box([0.0], [1.0])
    region = PlanarRegion(domain).generated(domain.as_array())
    updated = region.updated((PlanarCut([0.4], [1.0], [1.0]), PlanarCut([0.2], [1.0], [1.0])))
    np.testing.assert_array_equal(
        updated.classify([[0.0], [0.3], [0.5], [1.0]]).is_inside, [False, False, True, True]
    )


def _cut_square() -> tuple[Box, tuple[PlanarCut, ...], PlanarCut]:
    """Return the unit domain, the cuts of a clipped square [0.2, 0.8]^2, and a new cut."""
    ones = np.ones(2)
    # The cuts are x >= 0.2, x <= 0.8, y >= 0.2, y <= 0.8, and x + y <= 1.4.
    square = (
        PlanarCut([0.2, 0.5], [1.0, 0.0], ones),
        PlanarCut([0.8, 0.5], [-1.0, 0.0], ones),
        PlanarCut([0.5, 0.2], [0.0, 1.0], ones),
        PlanarCut([0.5, 0.8], [0.0, -1.0], ones),
        PlanarCut([0.7, 0.7], [-1.0, -1.0], ones),
    )
    # The new cut y <= 0.55 + 0.25 x keeps y <= 0.75 on the square, so it makes y <= 0.8
    # redundant. The corner cut still removes the segment from (0.68, 0.72) to (0.8, 0.6).
    return Box([0.0, 0.0], [1.0, 1.0]), square, PlanarCut([0.0, 0.55], [0.25, -1.0], ones)


def _grid(bounds: Box, count: int) -> np.ndarray:
    """Return a ``count`` by ``count`` grid over two-variable bounds, endpoints included."""
    unit = np.stack(np.meshgrid(*[np.linspace(0.0, 1.0, count)] * 2), axis=-1).reshape(-1, 2)
    return bounds.interpolate(unit)


def test_stored_redundancy_witnesses_keep_the_cuts_of_a_full_check() -> None:
    """Reused redundancy witnesses remove the same cuts as a full check without them."""
    bounds, square, new = _cut_square()
    region = PlanarRegion(bounds, check_redundancy_cadence=1).generated(_grid(bounds, 6), square)
    # Only an update that adds cuts runs the detailed check. A copy of x >= 0.2 adds no
    # constraint, but it runs the check, which stores one witness per cut.
    checked = region.updated((square[0],))
    assert len(checked.cuts) == 5
    expected = (*square[:3], square[4], new)
    for updated in (checked.updated((new,)), replace(checked).updated((new,))):
        assert len(updated.cuts) == len(expected)
        assert all(kept is cut for kept, cut in zip(updated.cuts, expected, strict=True))
    # An evidence refresh without cuts keeps the redundant y <= 0.8.
    refreshed = region.generated(_grid(bounds, 6), (*square, new)).updated(())
    assert len(refreshed.cuts) == 6
    tightened = checked.updated((new,))
    # The new cut tightens the proposal box to y <= 0.72, at the corner (0.68, 0.72).
    np.testing.assert_allclose(tightened.sampling_box.upper, [0.8, 0.72], atol=1e-9)
    # Later updates keep the envelope of checked, the box [0.2, 0.8]^2 of its inside rows.
    np.testing.assert_array_equal(
        tightened.updated(()).membership_box.as_array(), checked.membership_box.as_array()
    )


def test_pruning_witnesses_prove_each_kept_cut_necessary() -> None:
    """Each pruning witness lies outside its own cut and on the kept side of the other cuts."""
    bounds, square, new = _cut_square()
    for rule in ("per-cut", "screened"):
        cuts, witnesses = prune_planar_cuts((*square, new), bounds, redundancy_proof=rule)
        assert len(cuts) == 5
        points = np.stack([witness for witness in witnesses if witness is not None])
        assert points.shape == (5, 2)
        projections = np.array(
            [[point @ cut.direction - cut.threshold for cut in cuts] for point in points]
        )
        # The per-cut witness violation is the linear-program minimum: 0.2 for each square
        # side, 0.15 for x + y <= 1.4 at (0.8, 0.75), and 0.4 for the new cut at (0.2, 1.0).
        if rule == "per-cut":
            np.testing.assert_allclose(
                np.diag(projections), [-0.2, -0.2, -0.2, -0.15, -0.4], atol=1e-9
            )
        # A screened witness can be another point, so it only has to satisfy these signs.
        assert np.all(np.diag(projections) < 0.0)
        assert np.all(projections[~np.eye(5, dtype=bool)] >= -1e-12)
        assert np.all((points >= 0.0) & (points <= 1.0))


@pytest.mark.parametrize("point", [[0.5, 0.95], [0.5, 0.5], [0.5, 5.0]])
def test_supplied_witness_cannot_keep_a_redundant_cut(point: list[float]) -> None:
    """A supplied witness that does not prove y <= 0.8 necessary cannot keep that cut."""
    bounds, square, new = _cut_square()
    # The new cut excludes the point, y <= 0.8 keeps it, or it lies outside the bounds.
    supplied = [None, None, None, np.array(point), None, None]
    cuts, _ = prune_planar_cuts((*square, new), bounds, witnesses=supplied)
    assert len(cuts) == 5
    assert not any(cut is square[3] for cut in cuts)


def test_planar_trial_copy_skips_the_redundancy_proof_but_keeps_membership() -> None:
    """A planar trial copy skips redundancy pruning but keeps the full update's membership."""
    bounds, square, new = _cut_square()
    grid = _grid(bounds, 11)
    region = PlanarRegion(bounds, check_redundancy_cadence=1).generated(grid, square)
    labels = np.ones(grid.shape[0], dtype=bool)
    trial = region.apply_trimming(grid, labels, (new,), trial=True)
    full = region.apply_trimming(grid, labels, (new,))
    assert any(cut is square[3] for cut in trial.cuts)
    assert not any(cut is square[3] for cut in full.cuts)
    # A redundant cut excludes no point, so membership and measure agree.
    np.testing.assert_array_equal(trial.classify(grid).is_inside, full.classify(grid).is_inside)
    assert trial.measure == pytest.approx(full.measure, rel=1e-12)


@pytest.mark.parametrize("factor", [1e-200, 1.0, 1e200])
def test_planar_pruning_preserves_rescaled_half_space(factor: float) -> None:
    """Pruning keeps the same half-space for any finite nonzero scale of its normal."""
    bounds = Box([0, 0], [1, 1])
    cut = PlanarCut([0.5, 0], [factor, 0], [1, 1])
    reduced, _ = prune_planar_cuts([cut], bounds)
    assert len(reduced) > 0
    unit = reduced[0].inward_normal / np.max(np.abs(reduced[0].inward_normal))
    labels = np.array([[0.25, 0.5], [0.5, 0.5], [0.75, 0.5]]) @ unit >= reduced[0].anchor @ unit
    np.testing.assert_array_equal(labels, [False, True, True])


@pytest.mark.parametrize("kind", ["planar", "corner"])
def test_cut_collections_are_independent_geometry_snapshots(kind: str) -> None:
    """Changing the caller's cut list does not change membership or a cached envelope."""
    bounds = Box([0], [1])
    if kind == "planar":
        cuts = [PlanarCut([0.5], [1], [1])]
        region = PlanarRegion(bounds, cuts)
        new = PlanarCut([0.9], [1], [1])
    else:
        cuts = [CornerCut([0.5], [False])]
        region = CornerRemovalRegion(bounds, cuts)
        new = CornerCut([0.9], [False])
    _ = region.sampling_box
    cuts.append(new)
    assert region.classify([[0.75]]).is_inside[0]
    assert pickle.loads(pickle.dumps(region)).classify([[0.75]]).is_inside[0]


@pytest.mark.parametrize("region_type", [PlanarRegion, CornerRemovalRegion])
def test_update_rejects_corrupt_labels_even_when_geometry_owns_membership(
    region_type: type[PlanarRegion] | type[CornerRemovalRegion],
) -> None:
    """Cut regions reject malformed supplied labels before they derive geometric membership."""
    with pytest.raises(ValueError, match="is_inside"):
        region_type(Box([0], [1])).update_candidate_space([[0], [1]], [np.nan, 1])


def test_region_updates_keep_prior_coordinate_extrema_and_all_new_evidence() -> None:
    """Updates keep prior coordinate extrema and all new rows, and drop obsolete interior rows."""

    bounds = Box(np.zeros(2), np.ones(2))
    earlier = np.array([[0.1, 0.5], [0.9, 0.5], [0.5, 0.1], [0.5, 0.9], [0.4, 0.5], [0.6, 0.5]])
    new = np.array([[0.3, 0.3], [0.7, 0.7]])
    # Without cuts every row is inside. The first four earlier rows hold the extrema 0.1
    # and 0.9; (0.4, 0.5) and (0.6, 0.5) bound no coordinate.
    for region in (CornerRemovalRegion(bounds), PlanarRegion(bounds)):
        updated = region.generated(earlier).update_candidate_space(new)
        assert updated.definition is not None
        retained = {tuple(row) for row in updated.definition.samples}
        assert {tuple(row) for row in earlier[:4]} <= retained
        assert {tuple(row) for row in new} <= retained
        assert not {tuple(row) for row in earlier[4:]} & retained


def test_corner_generation_vectorization_variant_update_and_growth() -> None:
    """Vectorized corner removal, updates, and growth give the expected lower-left geometry."""

    bounds = Box(np.zeros(2), np.ones(2))
    samples = np.array(
        [[0, 0], [0, 1], [1, 0], [1, 1], [0.4, 0.4], [0.6, 0.2]],
        dtype=float,
    )
    cuts = (
        CornerCut(np.array([0.4, 0.4]), np.array([False, False])),
        CornerCut(np.array([0.6, 0.2]), np.array([False, False])),
    )
    # False direction flags remove points below the anchor in every coordinate.
    loop = CornerRemovalRegion(bounds).generated(samples, cuts)
    vector = CornerRemovalRegion(bounds, use_3d_operations=True).generated(samples, cuts)
    query = np.array([[0.1, 0.1], [0.5, 0.5], [0.5, 0.7]])
    np.testing.assert_array_equal(
        loop.classify(query).is_inside,
        vector.classify(query).is_inside,
    )
    np.testing.assert_array_equal(loop.classify(query).is_inside, [False, True, True])
    np.testing.assert_array_equal(vector.classify(query).is_inside, [False, True, True])
    variant = CornerRemovalRegion(bounds, compute_variant_score=True).generated(samples, cuts)
    result = variant.classify([[0.1, 0.1]], include_bounding_box=False)
    assert not result.is_inside[0]
    assert result.score[0] == pytest.approx(np.sqrt(0.1), abs=1e-7)
    region = CornerRemovalRegion(
        bounds,
        perform_detailed_redundancy_check=False,
    ).generated(samples, (cuts[0],))
    region = region.updated(
        (CornerCut(np.array([0.6, 0.6]), np.array([False, False])),),
        RegionDefinition(samples, np.ones(samples.shape[0], dtype=bool)),
    )
    assert len(region.cuts) == 1
    # The larger lower-left removal at (0.6, 0.6) makes the smaller corner redundant.
    np.testing.assert_allclose(region.cuts[0].anchor, [0.6, 0.6])
    diagonal = CornerRemovalRegion(
        bounds,
        growth_direction_type="diagonal",
    ).generated(samples, (CornerCut(np.array([0.4, 0.4]), np.array([False, False])),))
    # Diagonal growth moves the anchor toward the removed corner by 0.1 / sqrt(2) per axis.
    grown = diagonal.expanded(0.1)
    np.testing.assert_allclose(
        grown.cuts[0].anchor,
        np.array([0.4, 0.4]) - 0.1 / np.sqrt(2),
    )


def test_corner_growth_keeps_prior_coordinate_extrema_and_moved_copies() -> None:
    """Corner growth keeps extreme rows and replaces interior rows with their moved copies."""

    bounds = Box(np.zeros(2), np.ones(2))
    earlier = np.array([[0.1, 0.5], [0.9, 0.5], [0.5, 0.1], [0.5, 0.9], [0.4, 0.5], [0.6, 0.5]])
    # Growth by 0.1 moves each row 0.1 away from and toward the centroid (0.5, 0.5), so
    # (0.4, 0.5) and (0.6, 0.5) become (0.3, 0.5), (0.5, 0.5), and (0.7, 0.5).
    grown = CornerRemovalRegion(bounds).generated(earlier).expanded(0.1)
    assert grown.definition is not None
    samples = grown.definition.samples
    for row in earlier[:4]:
        assert np.any(np.all(samples == row, axis=1))
    for row in ([0.3, 0.5], [0.5, 0.5], [0.7, 0.5]):
        assert np.any(np.all(np.isclose(samples, row, atol=1e-12), axis=1))
    for row in earlier[4:]:
        assert not np.any(np.all(np.isclose(samples, row, atol=1e-12), axis=1))


def test_corner_shape_flag_and_measure_do_not_touch_global_rng() -> None:
    """The shape policy decides anchor marking; measure estimation keeps the global random state."""

    samples = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [0.4, 0.4]], dtype=float)
    cut = CornerCut(np.array([0.4, 0.4]), np.array([False, False]))
    included = CornerRemovalRegion(
        Box(np.zeros(2), np.ones(2)),
        shape_definition="extremes-and-anchors",
        measure_estimation_factor=2,
    ).generated(samples, (cut,))
    excluded = CornerRemovalRegion(
        Box(np.zeros(2), np.ones(2)),
        shape_definition="extremes",
    ).generated(samples, (cut,))
    assert included.definition is not None and excluded.definition is not None
    anchor_index = 4
    assert included.definition.is_shape[anchor_index]
    assert not excluded.definition.is_shape[anchor_index]
    state_before = np.random.get_state()
    try:
        assert (included.measure or 0.0) > 0.0
        state_after = np.random.get_state()
    finally:
        np.random.set_state(state_before)
    assert state_before[0] == state_after[0]
    np.testing.assert_array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]


def test_default_corner_cadence_preserves_empty_geometry() -> None:
    """Scheduled corner pruning at the default cadence keeps an empty region empty."""
    # The open orthants x < 0.6 and x > 0.4 together cover the whole interval.
    cuts = (CornerCut([0.6], [False]), CornerCut([0.4], [True]))
    region = CornerRemovalRegion(Box([0], [1])).generated([[0], [1]], cuts, envelope=Box([0], [1]))
    # Nine updates with a repeated cut count nine pruning events. The tenth reaches the
    # default cadence and runs the partition proof.
    for _ in range(9):
        region = region.updated(cuts[:1])
    region = region.updated(cuts[:1])
    assert region.redundancy_check_count == 0
    assert len(region.cuts) == 2
    assert not np.any(region.classify([[0], [0.4], [0.5], [0.6], [1]]).is_inside)
    assert region.measure == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("maximum_cells", [1, 100])
def test_corner_proof_preserves_opposing_cuts_and_budgeted_boundary(maximum_cells: int) -> None:
    """A complete or capped corner proof keeps both cuts around a retained singleton."""
    # The open orthants x < 0.5 and x > 0.5 leave only the point 0.5. The update adds a
    # dominated copy of x > 0.5 and runs the proof; one cell stops it, 100 complete it.
    cuts = (CornerCut([0.5], [False]), CornerCut([0.5], [True]))
    region = (
        CornerRemovalRegion(
            Box([0], [1]), redundancy_maximum_cells=maximum_cells, check_redundancy_cadence=1
        )
        .generated([[0], [1]], cuts, envelope=Box([0], [1]))
        .updated(cuts[1:])
    )
    assert len(region.cuts) == 2
    np.testing.assert_array_equal(
        region.classify([[0.25], [0.5], [0.75]]).is_inside, [False, True, False]
    )


def test_corner_proof_keeps_a_necessary_open_boundary_cut() -> None:
    """The corner proof keeps the necessary cut x > 0 and removes the empty cut x < 0."""
    domain = Box([0.0], [1.0])
    region = CornerRemovalRegion(domain, check_redundancy_cadence=1).generated(domain.as_array())
    # The partition proof classifies the knots 0 and 1 and the midpoint 0.5, so it sees
    # the retained boundary point that finite anchor evidence could miss.
    updated = region.updated((CornerCut([0.0], [True]), CornerCut([0.0], [False])))
    assert len(updated.cuts) == 1
    np.testing.assert_array_equal(updated.cuts[0].corner_direction, [True])
    np.testing.assert_array_equal(
        updated.classify([[0.0], [0.5], [1.0]]).is_inside, [True, False, False]
    )


def test_corner_partition_proof_runs_only_at_updates_that_add_cuts() -> None:
    """The corner partition proof runs only at updates that add cuts, not at refreshes."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    first = CornerCut([0.5, 0.8], [True, False])
    second = CornerCut([0.4, 0.7], [True, True])
    # first and second cover the orthant of covered, but neither contains it, so only
    # the partition proof can remove it.
    covered = CornerCut([0.5, 0.5], [True, True])
    new = CornerCut([0.1, 0.1], [False, False])
    region = CornerRemovalRegion(bounds, check_redundancy_cadence=1).generated(
        bounds.as_array(), (first, second, covered), envelope=bounds
    )
    refreshed = region.updated(())
    assert len(refreshed.cuts) == 3
    updated = refreshed.updated((new,))
    np.testing.assert_array_equal(
        np.vstack([cut.anchor for cut in updated.cuts]), [[0.5, 0.8], [0.4, 0.7], [0.1, 0.1]]
    )
    grid = _grid(bounds, 21)
    unpruned = refreshed.updated((new,), prune_redundant=False)
    assert len(unpruned.cuts) == 4
    np.testing.assert_array_equal(
        updated.classify(grid).is_inside, unpruned.classify(grid).is_inside
    )


def test_candidate_region_constructor_options_are_behavioral() -> None:
    """Candidate-region constructor options change numerical, growth, and scoring behavior."""

    bounds = Box(np.zeros(2), np.ones(2))
    square = np.array([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]])
    hull = ConvexHullRegion.fit(
        bounds,
        square,
        np.ones(4, dtype=bool),
        sampling_box_slack=0.5,
        normalize_variables=True,
        normalize_growth_direction=True,
    )
    np.testing.assert_allclose(hull.sampling_box.lower, [0.2, 0.2])
    np.testing.assert_allclose(hull.sampling_box.upper, [0.8, 0.8])
    assert hull.expanded(0.05).measure >= hull.measure

    definition = RegionDefinition(square, np.ones(4, dtype=bool))
    planar = PlanarRegion(
        bounds,
        (PlanarCut(np.array([0.2, 0.2]), np.ones(2), np.ones(2)),),
        definition,
        measure_samples=64,
        normalize_growth_direction=False,
        check_redundant_trimming_growth=True,
        check_redundant_trimming_update=False,
        check_duplicate_points_growth=True,
        check_duplicate_points_update=False,
        check_redundancy_cadence=2,
        perform_detailed_redundancy_check=False,
        measure_estimation_factor=2,
        growth_direction_type="away-from-center",
        compute_variant_score=True,
    )
    outside_domain = planar.classify(
        np.array([[1.2, 1.2]]),
        include_bounding_box=False,
        distance_to_plane_tolerance=0.0,
    )
    assert not outside_domain.is_inside[0]
    grown_planar = planar.expanded(0.05)
    assert grown_planar.growth_direction_type == "away-from-center"
    probe = [[0.18, 0.2], [0.1, 0.1], [0.8, 0.8]]
    np.testing.assert_array_equal(planar.classify(probe).is_inside, [False, False, True])
    np.testing.assert_array_equal(grown_planar.classify(probe).is_inside, [True, False, True])

    for growth_type in (
        "proportional",
        "isotropic",
        "corner-direction",
        "diagonal",
    ):
        corner = CornerRemovalRegion(
            bounds,
            (CornerCut(np.array([0.8, 0.8]), np.array([True, True])),),
            definition,
            measure_samples=64,
            sampling_bounds=Box(np.full(2, 0.1), np.full(2, 0.9)),
            detach_tolerance=1e-12,
            shape_definition="extremes-and-anchors",
            normalize_growth_direction=True,
            growth_direction_type=growth_type,
            check_redundant_trimming_growth=True,
            check_redundant_trimming_update=False,
            check_duplicate_points_growth=True,
            check_duplicate_points_update=False,
            check_redundancy_cadence=2,
            redundancy_maximum_cells=8,
            perform_detailed_redundancy_check=False,
            measure_estimation_factor=2,
            use_3d_operations=True,
            compute_variant_score=True,
        )
        assert corner.active_design.shape[0] == 4
        grown_corner = corner.expanded(0.01)
        assert grown_corner.growth_direction_type == growth_type
        probe = [[0.801, 0.801], [0.9, 0.9], [0.2, 0.2]]
        np.testing.assert_array_equal(corner.classify(probe).is_inside, [False, False, True])
        expected = [False, False, True] if growth_type == "isotropic" else [True, False, True]
        np.testing.assert_array_equal(grown_corner.classify(probe).is_inside, expected)


@pytest.mark.parametrize("region_type", [PlanarRegion, CornerRemovalRegion])
def test_update_keeps_the_envelope_and_labels_rows_by_default_membership(
    region_type: type[PlanarRegion] | type[CornerRemovalRegion],
) -> None:
    """Outside update rows cannot widen the envelope, and each label equals row membership."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    region = region_type(bounds).generated([[0.4, 0.4], [0.6, 0.6]])
    # The new rows (0.1, 0.1) and (0.9, 0.9) lie outside the kept envelope [0.4, 0.6]^2.
    updated = region.update_candidate_space([[0.1, 0.1], [0.9, 0.9], [0.5, 0.5]])
    np.testing.assert_allclose(updated.sampling_box.as_array(), [[0.4, 0.4], [0.6, 0.6]])
    np.testing.assert_array_equal(
        updated.classify([[0.1, 0.1], [0.9, 0.9], [0.5, 0.5]]).is_inside, [False, False, True]
    )
    assert updated.definition is not None
    np.testing.assert_array_equal(
        updated.definition.is_inside, updated.classify(updated.definition.samples).is_inside
    )


@pytest.mark.parametrize(
    ("region", "row", "cut"),
    [
        (PlanarRegion(Box([0.0], [1.0])), [0.2], PlanarCut([0.5], [1.0], [1.0])),
        (CornerRemovalRegion(Box([0.0], [1.0])), [0.8], CornerCut([0.5], [True])),
    ],
)
def test_generation_without_an_envelope_or_inside_evidence_raises(
    region: PlanarRegion | CornerRemovalRegion, row: list[float], cut: PlanarCut | CornerCut
) -> None:
    """Generation without an envelope or inside evidence raises instead of inventing one."""
    # The cut removes the only row, so no evidence defines where the region is.
    with pytest.raises(ValueError, match="envelope or inside evidence"):
        region.generated([row], (cut,))  # type: ignore[arg-type]


@pytest.mark.parametrize("region_type", [PlanarRegion, CornerRemovalRegion])
def test_boundary_limited_growth_keeps_rows_on_their_rays_and_outside_rows_fixed(
    region_type: type[PlanarRegion] | type[CornerRemovalRegion],
) -> None:
    """Clipped growth keeps rows on their rays and leaves outside rows unchanged."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    region = region_type(bounds).generated([[0.1, 0.4], [0.9, 0.6], [0.5, 0.5]])
    region = region.update_candidate_space([[1.5, 0.5]])
    # Growth 0.5 moves (0.1, 0.4) from the centroid along (-0.4, -0.1) / sqrt(0.17). The
    # face x = 0 is 0.1 / 0.9701 = 0.1031 away, so the row stops at (0, 0.375).
    grown = region.expanded(0.5)
    assert grown.definition is not None
    samples = grown.definition.samples
    assert np.any(np.all(np.isclose(samples, [0.0, 0.375], rtol=0, atol=1e-12), axis=1))
    # The row (1.5, 0.5) lies outside the domain; it stays and adds no row at (1, 0.5).
    assert np.any(np.all(samples == [1.5, 0.5], axis=1))
    assert not np.any(np.all(np.isclose(samples, [1.0, 0.5], rtol=0, atol=1e-12), axis=1))


def test_planar_growth_moves_each_plane_by_the_growth_rate_in_unit_coordinates() -> None:
    """Planar growth moves each plane by the growth rate in unit coordinates."""
    domain = Box([0.0, 0.0], [10.0, 1.0])
    cut = PlanarCut([5.0, 0.5], [1.0, 1.0], [1.0, 1.0])
    region = PlanarRegion(domain).generated([[10.0, 1.0], [6.0, 0.5]], (cut,), envelope=domain)
    grown = region.expanded(0.1)

    def unit_offset(moved: PlanarCut) -> float:
        """Return the plane offset along its unit normal in unit-domain coordinates."""
        normal = moved.direction * domain.lengths
        anchor = domain.unit_coordinates(moved.anchor[None, :])[0]
        return float(anchor @ normal / np.linalg.norm(normal))

    assert len(grown.cuts) == 1
    # With u = x / 10 and v = y, the cut is 10 u + v >= 5.5. Its unit offset
    # 5.5 / |(10, 1)| = 0.5473 drops to 0.4473. A move along the physical normal (1, 1)
    # would move the plane by only 0.0774.
    assert unit_offset(cut) - unit_offset(grown.cuts[0]) == pytest.approx(0.1, abs=1e-12)


def test_nearly_parallel_cuts_that_bound_a_narrow_strip_are_both_kept() -> None:
    """Pruning keeps two nearly parallel cuts that bound a narrow strip."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    cuts = (
        PlanarCut([0.5, 0.0], [1.0, 0.0], [1.0, 1.0]),
        PlanarCut([0.5, 1.0], [1.0, 4e-11], [1.0, 1.0]),
    )
    reduced, _ = prune_planar_cuts(cuts, bounds)
    # At y = 0 the second cut requires x >= 0.5 + 4e-11, so it rejects (0.5 + 2e-11, 0),
    # which the first cut accepts. Neither cut implies the other.
    assert len(reduced) == 2
    region = PlanarRegion(bounds, cuts=reduced)
    assert not region.classify([[0.5 + 2e-11, 0.0]], include_bounding_box=False).is_inside[0]


def test_corner_update_detaches_anchors_with_the_spans_of_the_prior_region() -> None:
    """Corner anchor detachment uses the spans of the prior region, not of new evidence."""
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    region = CornerRemovalRegion(bounds, detach_tolerance=0.02).generated(
        corners, (CornerCut([0.96, 0.4], [True, True]),)
    )
    # The prior evidence spans the unit square, so the 0.02 tolerance moves the anchor
    # 0.95 to 0.96. The new inside rows span only 0.05 in x and would not align them.
    updated = region.updated(
        (CornerCut([0.95, 0.4], [False, True]), CornerCut([0.9, -1.0], [False, True]))
    )
    np.testing.assert_allclose(updated.cuts[1].anchor, [0.96, 0.4], rtol=0, atol=1e-12)
    assert not updated.classify([[0.955, 0.9]]).is_inside[0]


def test_planar_variant_score_policy_changes_the_score_but_not_the_labels() -> None:
    """A planar variant score policy changes the score but not the labels."""
    bounds = Box(np.zeros(2), np.ones(2))
    samples = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
    cuts = (
        PlanarCut(np.array([0.6, 0.0]), np.array([-1.0, 0.0]), np.ones(2)),
        PlanarCut(np.array([0.0, 0.6]), np.array([0.0, -1.0]), np.ones(2)),
    )
    worst = PlanarRegion(
        bounds,
        compute_variant_score=True,
        variant_score_policy=DeficitScoringPolicy(score_bad="worst-case"),
    ).generated(samples, cuts)
    default = PlanarRegion(bounds, compute_variant_score=True).generated(samples, cuts)
    # At (0.8, 0.8) both cuts have deficit 0.2: worst case 0.2, Euclidean norm sqrt(0.08).
    probes = [[0.8, 0.8], [0.3, 0.3]]
    result = worst.classify(probes, include_bounding_box=False)
    np.testing.assert_array_equal(
        result.is_inside, default.classify(probes, include_bounding_box=False).is_inside
    )
    assert result.score[0] == pytest.approx(0.2, abs=1e-12)
    assert default.classify(probes, include_bounding_box=False).score[0] == pytest.approx(
        np.sqrt(0.08), abs=1e-12
    )


# Forty coordinates give a projection sum with many roundings.
@pytest.mark.parametrize("dimension", [3, 40])
def test_planar_labels_follow_the_exact_plane_side(dimension: int) -> None:
    """Rows on the exact retained side are inside, with deficits independent of the batch."""
    from fractions import Fraction

    rng = np.random.default_rng(dimension)
    box = Box(np.full(dimension, -1e3), np.full(dimension, 1e3))
    cuts = tuple(
        PlanarCut(rng.uniform(-0.5, 0.5, dimension), rng.normal(size=dimension), np.ones(dimension))
        for _ in range(4)
    )
    rows = rng.uniform(-1.0, 1.0, (300, dimension))
    first = cuts[0]
    # Each row moves onto the first plane through its coordinate with the largest
    # direction entry. The rounded rows lie within rounding of the plane, on either side.
    pivot = int(np.argmax(np.abs(first.direction)))
    others = np.arange(dimension) != pivot
    rows[:, pivot] = (
        first.anchor[pivot]
        + ((first.anchor[others] - rows[:, others]) @ first.direction[others])
        / first.direction[pivot]
    )
    # Exact rational arithmetic gives the true projection (a - x) @ w.
    exact = np.array(
        [
            float(
                sum(
                    (Fraction(float(a)) - Fraction(float(x))) * Fraction(float(w))
                    for a, x, w in zip(first.anchor, row, first.direction, strict=True)
                )
            )
            for row in rows
        ]
    )
    retained = exact <= 0.0
    assert 0 < np.count_nonzero(retained) < rows.shape[0]
    single_cut = PlanarRegion(box, (first,)).classify(rows)
    assert np.all(single_cut.is_inside[retained])
    region = PlanarRegion(box, cuts)
    full = region.classify(rows)
    # Each projection adds its terms in coordinate order, independent of the other rows.
    subset = region.classify(rows[1::3])
    np.testing.assert_array_equal(subset.score, full.score[1::3])
    np.testing.assert_array_equal(subset.is_inside, full.is_inside[1::3])
    for index in (0, 7, 151, 299):
        alone = region.classify(rows[index : index + 1])
        assert alone.score[0] == full.score[index]


def test_corner_comparison_labels_equal_scored_labels() -> None:
    """Corner labels from coordinate comparisons equal the labels of the scored differences."""
    rng = np.random.default_rng(12)
    box = Box(np.zeros(3), np.ones(3))
    cuts = tuple(
        CornerCut(rng.uniform(0.2, 0.8, 3), rng.integers(0, 2, 3).astype(bool)) for _ in range(12)
    )
    region = CornerRemovalRegion(box, cuts)
    rows = rng.uniform(0.0, 1.0, (500, 3))
    # Face rows share an anchor coordinate; they stay inside because the orthants are open.
    faces = np.repeat(np.stack([cut.anchor for cut in cuts]), 3, axis=0)
    faces[:, 1:] = rng.uniform(0.0, 1.0, (faces.shape[0], 2))
    points = np.vstack((rows, faces))
    removed = _corner_removed_rows(
        points,
        np.stack([cut.anchor for cut in cuts]),
        np.stack([cut.corner_direction for cut in cuts]),
    )
    scored = region.classify(points, include_bounding_box=False)
    np.testing.assert_array_equal(~removed, scored.is_inside)
    assert 0 < np.count_nonzero(removed) < points.shape[0]


def _random_cuts(rng: np.random.Generator, bounds: Box, count: int) -> tuple[PlanarCut, ...]:
    """Return unit-normal planar cuts around the box center, many implied by others."""
    dimension = bounds.dimension
    center = (bounds.lower + bounds.upper) / 2.0
    cuts = []
    for _ in range(count):
        normal = rng.normal(size=dimension)
        normal /= np.linalg.norm(normal)
        distance = rng.uniform(0.05, 0.6) * float(np.mean(bounds.upper - bounds.lower))
        anchor = np.clip(center - normal * distance, bounds.lower, bounds.upper)
        cuts.append(PlanarCut(anchor, normal, np.ones(dimension)))
    return tuple(cuts)


def test_screened_redundancy_proof_removes_exactly_the_cuts_of_the_per_cut_proof() -> None:
    """The screened redundancy proof keeps the same cuts, in the same order, as the per-cut one."""
    square = Box(np.zeros(2), np.ones(2))
    # With a zero margin, x >= 0.5 and y >= 0.5 imply x + y >= 1 with equality, so both
    # proofs remove it.
    touching = (
        PlanarCut(np.array([0.5, 0.5]), np.array([1.0, 1.0]), np.ones(2)),
        PlanarCut(np.array([0.5, 0.0]), np.array([1.0, 0.0]), np.ones(2)),
        PlanarCut(np.array([0.0, 0.5]), np.array([0.0, 1.0]), np.ones(2)),
    )
    kept = {
        rule: [
            id(cut)
            for cut in prune_planar_cuts(
                touching, square, redundancy_margin=0.0, redundancy_proof=rule
            )[0]
        ]
        for rule in ("per-cut", "screened")
    }
    assert kept["screened"] == kept["per-cut"]
    # Random sets of up to 40 cuts in two to four coordinates exercise the screen, the
    # joint bounds, the keeps by point, and the fallback programs.
    rng = np.random.default_rng(3)
    for _ in range(25):
        dimension = int(rng.integers(2, 5))
        bounds = Box(np.zeros(dimension), rng.uniform(1.0, 500.0, dimension))
        cuts = _random_cuts(rng, bounds, int(rng.integers(2, 41)))
        per_cut, _ = prune_planar_cuts(cuts, bounds, redundancy_proof="per-cut")
        screened, witnesses = prune_planar_cuts(cuts, bounds, redundancy_proof="screened")
        assert [id(cut) for cut in screened] == [id(cut) for cut in per_cut]
        # Every returned witness satisfies the other returned cuts, as the contract states.
        for index, witness in enumerate(witnesses):
            if witness is None:
                continue
            for other, cut in enumerate(screened):
                if other != index:
                    assert witness @ cut.direction >= cut.threshold - 1e-7


def test_equal_unit_normals_that_differ_only_in_the_sign_of_a_zero_are_grouped() -> None:
    """Normals (1, 0) and (1, -0) form one group, so only the stronger cut stays."""
    bounds = Box(np.zeros(2), np.ones(2))
    weaker = PlanarCut(np.array([0.2, 0.5]), np.array([1.0, 0.0]), np.ones(2))
    stronger = PlanarCut(np.array([0.4, 0.5]), np.array([1.0, -0.0]), np.ones(2))
    # -0.0 equals 0.0, so both cuts share a group, and x >= 0.4 implies x >= 0.2.
    retained, _ = prune_planar_cuts((weaker, stronger), bounds, detailed=False)
    assert retained == (stronger,)
