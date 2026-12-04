# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check boxes, convex hulls, ellipsoids, and their membership classifications."""

from __future__ import annotations

import itertools
import pickle
import warnings
from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import ArrayLike

from designoptpy.core.evaluation import DeficitScoringPolicy
from designoptpy.core.geometry import (
    Box,
    ConvexPolytope,
    Ellipsoid,
    HullConsistencyError,
    bounding_boxes,
    box_measure,
    box_volumes,
    circle_2d,
    compute_affine_rank,
    compute_convex_hull,
    convex_hull,
    ellipse_2d,
    ellipsoid_3d,
    find_convex_hull_facet_normal_inside,
    find_facet_reference_point_normal,
    grow_box,
    is_in_convex_hull_linear_programming,
    is_in_convex_hull_with_facet_normal,
    sphere_3d,
)


def test_box_scores_zero_width_dimension() -> None:
    """A zero-width box side scores an off-plane point with its true violation."""
    box = Box(np.array([0.0, 2.0]), np.array([1.0, 2.0]))
    inside, score = box.classify([[0.5, 2.0], [0.5, 2.25]])
    assert_array_equal(inside, [True, False])
    # The zero-width side at 2 gives deficit 0 on the plane and 0.25 at 2.25.
    assert_allclose(score, [0.0, 0.25])


def test_strict_and_projected_relaxed_boxes() -> None:
    """Relaxed bounding boxes use the coordinate projections of rejected samples."""
    points = np.array([[0, 0], [1, 1], [-2, 0.5], [3, 0.5], [-5, 5], [8, -2]], dtype=float)
    strict, relaxed = bounding_boxes(points, np.array([True, True, False, False, False, False]))
    # The accepted square gives the strict bounds; rejected samples set the relaxed faces.
    assert_allclose(strict.as_array(), [[0, 0], [1, 1]])
    assert_allclose(relaxed.as_array(), [[-2, -2], [3, 5]])


def test_box_fixed_volume_zero_growth_and_clipped_growth() -> None:
    """Box volume and growth keep fixed sides and clip growth to the containing box."""
    # Side lengths 4 and 0.5 give volume 2; a fixed side gives zero.
    assert_allclose(Box([-2.0, 0.0], [2.0, 0.5]).measure, 2.0, rtol=1e-14)
    assert_allclose(Box([-2.0, 0.0], [2.0, 0.0]).measure, 0.0, rtol=0.0, atol=1e-14)
    containing = Box([-10.0], [10.0])
    current = Box([-1.0], [1.0])
    assert grow_box(current, containing, 0.0) == current
    # Growth 0.1 of the width 20 moves each face by 2. Growth 0.6 moves each face by 12,
    # so clipping returns the containing interval.
    assert_allclose(grow_box(current, containing, 0.1).as_array(), [[-3.0], [3.0]], rtol=1e-14)
    assert grow_box(current, containing, 0.6) == containing
    assert grow_box(current, containing, 1.0) == containing


def test_box_with_an_overflowing_side_length_maps_and_grows_but_its_measure_raises() -> None:
    """A box with an overflowing width maps and grows stably, but its measure raises."""
    # The width 2e308 exceeds the float64 maximum of 1.8e308.
    wide = Box([-1e308], [1e308])
    # After division by 1e308, the point 0 has the unit coordinate (0 + 1) / (1 + 1) = 0.5.
    # Growth 0.25 moves the unit bounds 0.5 of [-1, 1] to 0.25 and 0.75: -5e307 and 5e307.
    assert_array_equal(wide.unit_coordinates([[0.0]]), [[0.5]])
    assert_allclose(
        grow_box(Box([-1.0], [1.0]), wide, 0.25).as_array(), [[-5e307], [5e307]], rtol=1e-15
    )
    with pytest.raises(ValueError, match="not finite"):
        _ = wide.measure


def test_box_measure_compensates_extreme_widths_and_scales_by_a_reference() -> None:
    """Box measure compensates extreme widths and scales by reference widths and weights."""
    # The width product is 1, although 1e-200 * 1e-200 underflows.
    widths = np.array([1e-200, 1e-200, 1e200, 1e200])
    assert box_measure(Box(np.zeros(4), widths)) == pytest.approx(1.0, rel=1e-14)
    reference = Box([0.0, 0.0], [2.0, 4.0])
    box = Box([0.0, 0.0], [1.0, 2.0])
    # Relative widths 1 / 2 and 2 / 4 give 0.25; the weight 2 on the first side gives 0.125.
    assert box_measure(box, reference_box=reference) == 0.25
    assert box_measure(box, weights=[2.0, 1.0], reference_box=reference) == pytest.approx(
        0.125, rel=1e-15
    )
    assert box_measure(box, factor=0.0) == 0.0


@pytest.mark.parametrize("rows", [slice(None), [0, 2]], ids=["range-limits", "ordinary"])
def test_box_volumes_equal_box_measure_row_by_row(rows: slice | list[int]) -> None:
    """Batched box volumes equal single-box measures bit for bit, also at range limits."""
    # Rows: ordinary, compensating widths 1e-200 and 1e200, zero width, overflowing width,
    # and a product below the normal range. Rows 0 and 2 alone take the plain-product path.
    lower = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [-1.7e308, -1.0], [0.0, 0.0]])[rows]
    upper = np.array([[2.0, 3.0], [1e-200, 1e200], [0.0, 1.0], [1.7e308, 1.0], [1e-160, 1e-160]])
    upper = upper[rows]
    factors = np.array([0.5, 1.0, 1.0, 0.25, 1.0])[rows]
    expected = [
        box_measure(Box(low, high), factor=factor)
        for low, high, factor in zip(lower, upper, factors, strict=True)
    ]
    assert_array_equal(box_volumes(lower, upper, factors), expected)


@pytest.mark.parametrize("factor", [-1.0, np.nan, np.inf])
def test_empty_box_batch_rejects_invalid_raw_scalar_factors(factor: float) -> None:
    """Invalid scalar factors raise before they broadcast to zero box rows."""
    with pytest.raises(ValueError, match="factors"):
        box_volumes(np.empty((0, 1)), np.empty((0, 1)), factors=factor)


@pytest.mark.parametrize("factor", [1.0 + 2.0j, 1.0 + 0.0j])
def test_box_batch_rejects_complex_array_factors(factor: complex) -> None:
    """A complex factor raises, also with a zero imaginary part."""
    with pytest.raises(ValueError, match=r"factors.*real"):
        box_volumes([[0.0]], [[1.0]], factors=np.array([factor]))


def test_box_contains_is_the_membership_of_classify_without_scores() -> None:
    """Box membership equals the classify labels and needs no representable score."""
    box = Box([0.0, 0.0], [1e-300, 1.0])
    points = np.array([[0.0, 0.5], [1e-300, 1.0], [0.5e-300, -0.1]])
    assert_array_equal(box.contains(points), box.classify(points)[0])
    # The unit coordinate of this far point overflows, so classify raises for it.
    assert_array_equal(box.contains([[1e10, 0.5]]), [False])
    with pytest.raises(ValueError, match="not finite"):
        box.classify([[1e10, 0.5]])


def test_box_snapshot_survives_source_mutation_and_pickle() -> None:
    """A box owns its bounds and stays immutable and equal after a pickle round trip."""
    lower = np.array([0.0, 1.0])
    box = Box(lower, [2.0, 3.0])
    lower[0] = -10.0
    assert_allclose(box.lower, [0.0, 1.0], atol=1e-12)
    restored = pickle.loads(pickle.dumps(box))
    assert restored == box
    with pytest.raises(ValueError):
        restored.upper[0] = 4.0


def test_convex_hull_measure_and_membership() -> None:
    """A square hull keeps unit area, boundary membership, and score signs."""
    hull = convex_hull([[0, 0], [1, 0], [1, 1], [0, 1]])
    assert hull.measure == pytest.approx(1.0, abs=1e-12)
    inside, score = hull.classify([[0.5, 0.5], [1.1, 0.5], [1.0, 1.0]])
    assert_array_equal(inside, [True, False, True])
    assert score[0] <= 0.0
    assert score[1] > 0.0


def test_convex_hull_with_a_vertex_at_the_coordinate_origin() -> None:
    """A hull vertex at the origin keeps the facets, the area, and generator membership."""
    points = [[0.0, 0.0], [0.1, 0.1], [0.2, 1.0]]
    hull = convex_hull(points)
    # Shoelace area: |0.1 * 1.0 - 0.1 * 0.2| / 2 = 0.04.
    assert hull.measure == pytest.approx(0.04, abs=1e-14)
    assert_array_equal(hull.classify(points)[0], [True, True, True])


def test_convex_hull_of_rounded_four_dimensional_points_contains_every_point() -> None:
    """Rounded four-dimensional generators classify inside their own hull."""
    points = np.array(
        [
            [0.3, 0.6, 0.4, 0.8],
            [0.2, 0.2, 0.0, 0.5],
            [0.8, 0.8, 0.6, 0.2],
            [0.1, 0.8, 0.2, 0.7],
            [0.4, 0.8, 0.1, 0.9],
            [0.7, 0.4, 0.2, 0.5],
            [0.5, 0.4, 0.2, 0.9],
            [0.3, 0.9, 0.2, 0.6],
            [0.9, 0.8, 0.7, 0.6],
            [0.8, 0.6, 0.6, 0.3],
            [0.5, 0.2, 0.5, 0.8],
            [0.3, 0.5, 0.8, 0.4],
            [0.6, 0.6, 0.8, 0.3],
        ]
    )
    hull = convex_hull(points)
    # One-decimal coordinates make points coplanar, and Qhull rounds each facet normal.
    # Each offset is -max(points @ normal), so every point satisfies every inequality exactly.
    assert np.all(points @ hull.equations[:, :-1].T + hull.equations[:, -1] <= 0.0)
    assert np.all(hull.classify(points)[0])
    assert np.all(hull.classify(points, tolerance=0.0)[0])
    assert_array_equal(
        hull.classify([np.mean(points, axis=0), [2.0, 2.0, 2.0, 2.0]])[0], [True, False]
    )


def test_four_dimensional_cube_hull_has_no_zero_volume_facet() -> None:
    """A four-dimensional cube hull keeps one plane per face and no zero-volume facet."""
    corners = np.array(list(itertools.product([0.0, 1.0], repeat=4)))
    # Qhull splits each 8-corner face into simplices, and some of them have zero volume.
    facet_indices, measure = compute_convex_hull(corners)
    assert_allclose(measure, 1.0, rtol=1e-12)
    # The normal search raises for a kept zero-volume facet.
    find_facet_reference_point_normal(corners, facet_indices)
    planes = np.unique(np.round(convex_hull(corners).equations, 12), axis=0)
    assert planes.shape[0] == 8
    facet_points, inward_normals, _, _, facet_offsets = find_convex_hull_facet_normal_inside(
        corners
    )
    inside, _ = is_in_convex_hull_with_facet_normal(
        facet_points, inward_normals, corners, tolerance=0.0, facet_offset=facet_offsets
    )
    assert np.all(inside)
    inside, _ = is_in_convex_hull_with_facet_normal(
        facet_points, inward_normals, [[0.5, 0.5, 0.5, 0.5], [1.1, 0.5, 0.5, 0.5]]
    )
    assert_array_equal(inside, [True, False])


def test_polytope_classification_honors_a_stored_offset_beyond_its_points() -> None:
    """Polytope classification uses a stored facet offset beyond the vertex plane."""
    eps = np.finfo(float).eps
    # The facet x + y <= 1 + 32 * eps lies 32 * eps beyond its vertices (1, 0) and (0, 1).
    # This is inside the vertex allowance 128 * eps. All values are exact in binary.
    polytope = ConvexPolytope(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        [[0, 1], [1, 2], [2, 0]],
        [[0.0, -1.0, 0.0], [1.0, 1.0, -(1.0 + 32.0 * eps)], [-1.0, 0.0, 0.0]],
        0.5,
    )
    # The queries have x + y = 1 + 16 * eps and 1 + 48 * eps.
    inside, _ = polytope.classify([[0.5, 0.5 + 16.0 * eps], [0.5, 0.5 + 48.0 * eps]], tolerance=0.0)
    assert_array_equal(inside, [True, False])


@pytest.mark.parametrize(
    "equations",
    [
        [[0.0, -1.0, 0.0], [1.0, 1.0, -2.0], [-1.0, 0.0, 0.0]],
        [[0.0, -1.0, 0.0], [1.0, 1.0, -1.0], [-1.0, 0.0, 0.0]],
    ],
    ids=["facet-misses-its-vertices", "point-outside-a-facet"],
)
def test_polytope_reports_facets_that_disagree_with_their_points(
    equations: list[list[float]],
) -> None:
    """Polytope construction rejects facet equations that disagree with its points."""
    # Triangle facets: y >= 0, x + y <= 1, x >= 0. The offset -2 misses the vertices (1, 0)
    # and (0, 1); the extra point (2, 2) lies outside x + y <= 1.
    points = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]
    with pytest.raises(HullConsistencyError, match="equations"):
        ConvexPolytope(points, [[0, 1], [1, 2], [2, 0]], equations, 0.5)


def test_convex_hull_classification_is_translation_scale_and_rotation_invariant() -> None:
    """Hull membership is invariant under translation, scaling, and rotation."""
    vertices = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    queries = np.array([[0.5, 0.5], [1.5, 0.5], [1.0, 1.0], [-0.25, 0.5]])
    expected = np.array([True, False, True, False])
    angle = 0.37
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    transformations = (
        (1.0, np.eye(2), np.zeros(2)),
        (3.0, rotation, np.array([1e12, -1e12])),
        (8.0, np.eye(2), np.array([1e15, -1e15])),
    )
    for scale, transform, translation in transformations:
        transformed_vertices = scale * (vertices @ transform.T) + translation
        transformed_queries = scale * (queries @ transform.T) + translation
        for ordered_vertices in (transformed_vertices, transformed_vertices[::-1]):
            inside, score = convex_hull(ordered_vertices).classify(transformed_queries)
            assert_array_equal(inside, expected)
            assert score[0] < 0.0
            assert score[1] > 0.0

    facet_points, inward_normals, _, _, _ = find_convex_hull_facet_normal_inside(vertices)
    inside, score = is_in_convex_hull_with_facet_normal(
        facet_points + np.array([1e15, -1e15]),
        inward_normals,
        queries + np.array([1e15, -1e15]),
    )
    assert_array_equal(inside, expected)
    assert score[1] > 0.0
    scaled_inside, _ = is_in_convex_hull_with_facet_normal(
        facet_points, inward_normals * 1e-9, queries
    )
    assert_array_equal(scaled_inside, expected)


def test_facet_and_linear_programming_membership_agree_for_a_square() -> None:
    """Facet and linear-programming (LP) membership agree on a square."""
    points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    query = np.array([[0.5, 0.5], [2.0, 0.5]])
    indices, measure = compute_convex_hull(points)
    assert measure == pytest.approx(1.0, abs=1e-12)
    references, normals, found_indices, found_measure, _ = find_convex_hull_facet_normal_inside(
        points
    )
    expected_edges = {frozenset(edge) for edge in ((0, 1), (1, 2), (2, 3), (3, 0))}
    assert {frozenset(edge) for edge in indices} == expected_edges
    assert {frozenset(edge) for edge in found_indices} == expected_edges
    assert found_measure == pytest.approx(measure, abs=1e-12)
    inside, score = is_in_convex_hull_with_facet_normal(references, normals, query)
    assert_array_equal(inside, [True, False])
    assert score[0] <= 0.0
    assert score[1] > 0.0
    lp_inside, lp_score = is_in_convex_hull_linear_programming(points, query)
    assert_array_equal(lp_inside, inside)
    # LP membership scores -1 for a feasible and 1 for an infeasible point.
    assert_allclose(lp_score, [-1.0, 1.0], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("generators", "queries", "expected"),
    [
        ([[0, 0], [1, 0]], [[0.5, 0], [0.5, 0.1], [2, 0]], [True, False, False]),
        ([[2, 3]], [[2, 3], [2, 3.1]], [True, False]),
        ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0.25, 0.25, 0], [0.25, 0.25, 1]], [True, False]),
    ],
    ids=["segment", "point", "plane"],
)
def test_lp_membership_supports_lower_dimensional_convex_sets(
    generators: list[list[int]], queries: list[list[float]], expected: list[bool]
) -> None:
    """LP membership supports lower-dimensional convex sets that the facet hull rejects."""
    labels, scores = is_in_convex_hull_linear_programming(generators, queries)
    assert_array_equal(labels, expected)
    assert_allclose(scores, np.where(expected, -1, 1), rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="ambient dimension"):
        convex_hull(generators)


def test_lp_membership_with_hull_vertices_only_keeps_clear_labels() -> None:
    """LP membership on hull vertices only keeps clear labels and rejects a segment."""
    corners = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    # Interior generators add no convex combination, so clear queries keep their labels.
    generators = np.array([[0.5, 0.5], *corners, [0.25, 0.75], [0.6, 0.3]])
    queries = np.array([[0.5, 0.5], [0.25, 0.25], [1.5, 0.5], [0.5, -0.25]])
    expected = ([True, True, False, False], [-1.0, -1.0, 1.0, 1.0])
    for result in (
        is_in_convex_hull_linear_programming(generators, queries, hull_vertices_only=True),
        convex_hull(generators).classify_linear_programming(queries, hull_vertices_only=True),
    ):
        assert_array_equal(result[0], expected[0])
        assert_array_equal(result[1], expected[1])
    with pytest.raises(ValueError, match="ambient dimension"):
        is_in_convex_hull_linear_programming(
            [[0.0, 0.0], [1.0, 0.0]], [[0.5, 0.0]], hull_vertices_only=True
        )


def test_facet_offsets_keep_every_hull_point_inside() -> None:
    """Facet offsets keep every hull generator inside and shift scores by the offset."""
    points = np.array([[0.1, 0.2], [0.7, 0.3], [0.4, 0.9], [0.35, 0.45], [0.3, 0.6]])
    facet_points, normals, _, _, offsets = find_convex_hull_facet_normal_inside(points)
    assert offsets.shape == (facet_points.shape[0],)
    assert np.all(offsets >= 0.0)
    assert np.all(offsets < 1e-12)
    inside, _ = is_in_convex_hull_with_facet_normal(
        facet_points, normals, points, tolerance=0.0, facet_offset=offsets
    )
    assert np.all(inside)
    # The offset 0.5 on the upper facet of [0, 1] accepts 1.25 and rejects 1.75.
    shifted, score = is_in_convex_hull_with_facet_normal(
        [[0.0], [1.0]], [[1.0], [-1.0]], [[1.25], [1.75]], tolerance=0.0, facet_offset=[0.0, 0.5]
    )
    assert_array_equal(shifted, [True, False])
    assert_allclose(score, [-0.25, 0.25], atol=1e-12)


_REFERENCE_CHOICE_FIXTURES = [
    pytest.param(
        [[0.1, 0.2], [0.7, 0.3], [0.4, 0.9], [0.35, 0.45], [0.3, 0.6]],
        [[0.4, 0.45], [0.05, 0.2]],
        0.195,
        id="triangle-with-interior-points",
    ),
    pytest.param(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.1, 0.1, 0.1]],
        [[0.2, 0.2, 0.2], [0.6, 0.6, 0.6]],
        1.0 / 6.0,
        id="tetrahedron-with-an-interior-point",
    ),
]


@pytest.mark.parametrize(("points", "queries", "measure"), _REFERENCE_CHOICE_FIXTURES)
def test_inward_hull_vertex_reference_points_keep_normals_and_cover_the_points(
    points: list[list[float]], queries: list[list[float]], measure: float
) -> None:
    """Vertex reference points keep the normals, indices, measure, and generator coverage."""
    samples = np.asarray(points)
    center_points, center_normals, center_indices, center_measure, _ = (
        find_convex_hull_facet_normal_inside(samples)
    )
    vertex_points, vertex_normals, vertex_indices, vertex_measure, offsets = (
        find_convex_hull_facet_normal_inside(samples, face_point_preference="vertex")
    )
    assert_array_equal(vertex_points, samples[vertex_indices[:, 0]])
    # Both choices name a point on the same facet plane; the normals come from the facet edges.
    assert_array_equal(vertex_normals, center_normals)
    assert_array_equal(vertex_indices, center_indices)
    assert vertex_measure == center_measure
    assert_allclose(vertex_measure, measure, rtol=1e-12)
    # Some offsets are negative zero, so the check uses >= 0.0.
    assert np.all(offsets >= 0.0)
    assert np.all(offsets < 1e-12)
    inside, _ = is_in_convex_hull_with_facet_normal(
        vertex_points, vertex_normals, samples, tolerance=0.0, facet_offset=offsets
    )
    assert np.all(inside)
    for references, normals in ((center_points, center_normals), (vertex_points, vertex_normals)):
        labels, _ = is_in_convex_hull_with_facet_normal(references, normals, queries)
        assert_array_equal(labels, [True, False])


def test_inward_hull_rejects_an_unknown_reference_choice_before_hull_work() -> None:
    """An unknown reference-point choice raises before the hull construction."""
    # The hull construction would raise for affine rank 1; the error must name the choice.
    collinear = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
    with pytest.raises(ValueError, match="face_point_preference"):
        find_convex_hull_facet_normal_inside(collinear, face_point_preference="edge")  # type: ignore[arg-type]


def test_variant_score_policy_ranks_facet_deficits_without_changing_labels() -> None:
    """Variant score policies change facet scores without changing labels."""
    references, normals, queries = [[0.0], [1.0]], [[1.0], [-1.0]], [[0.25], [1.5]]
    default_inside, default_score = is_in_convex_hull_with_facet_normal(
        references, normals, queries, tolerance=0.0, compute_variant_score=True
    )
    worst_inside, worst_score = is_in_convex_hull_with_facet_normal(
        references,
        normals,
        queries,
        tolerance=0.0,
        compute_variant_score=True,
        variant_score_policy=DeficitScoringPolicy(score_good="worst-case"),
    )
    assert_array_equal(default_inside, [True, False])
    assert_array_equal(worst_inside, [True, False])
    # The point 0.25 has the facet margins 0.25 and 0.75; the point 1.5 violates by 0.5.
    assert_allclose(default_score, [-np.sqrt(0.25 * 0.75), 0.5], atol=1e-12)
    assert_allclose(worst_score, [-0.25, 0.5], atol=1e-12)
    with pytest.raises(TypeError, match="variant_score_policy"):
        is_in_convex_hull_with_facet_normal(
            references,
            normals,
            queries,
            variant_score_policy="max",  # type: ignore[arg-type]
        )


def test_facet_membership_is_translation_invariant_in_local_units() -> None:
    """A large coordinate origin does not hide a representable exterior facet offset."""
    # The exterior offset 2**-11 is representable next to the origin 1e12.
    for origin in (0.0, 1e12):
        labels, _ = is_in_convex_hull_with_facet_normal(
            [[origin], [origin + 1]],
            [[1], [-1]],
            [[origin], [origin + 0.5], [origin + 1 + 2**-11]],
        )
        assert_array_equal(labels, [True, True, False])


def test_facet_membership_does_not_depend_on_array_memory_layout() -> None:
    """Facet labels and scores do not depend on the memory layout of the input arrays."""
    # The query lies within rounding distance of 17 facets in 16 coordinates. NumPy sums
    # contiguous values pairwise and strided values in sequence; the allowances differ 2x.
    references = np.zeros((17, 16))
    normals = np.ones((17, 16))
    queries = np.full((31, 16), 2.0**-57)
    queries[:, 0] = 0.5 - 12 * 2.0**-54
    queries[:, 1] = -0.5 - 5 * 2.0**-53
    expected_labels, expected_score = is_in_convex_hull_with_facet_normal(
        references, normals, queries
    )
    for facet_order, query_order in (("F", "C"), ("C", "F"), ("F", "F")):
        labels, score = is_in_convex_hull_with_facet_normal(
            np.asarray(references, order=facet_order),
            np.asarray(normals, order=facet_order),
            np.asarray(queries, order=query_order),
        )
        assert_array_equal(labels, expected_labels)
        assert_array_equal(score, expected_score)


def test_explicit_facet_tolerance_does_not_need_the_automatic_allowance() -> None:
    """An explicit facet tolerance avoids the automatic allowance and its failure modes."""
    # Facet references 2e308 apart give an infinite reference range.
    references = [[-1e308, 0.0], [1e308, 0.0]]
    normals = [[0.0, 1.0], [0.0, 1.0]]
    queries = [[0.0, 1.0], [0.0, -1.0]]
    inside, score = is_in_convex_hull_with_facet_normal(references, normals, queries, tolerance=0.1)
    assert_array_equal(inside, [True, False])
    # The projections 1 and -1 with the tolerance 0.1 give the deficits -1.1 and 0.9.
    assert_allclose(score, [-1.1, 0.9], atol=1e-12)
    with pytest.raises(ValueError, match="allowance"):
        # The automatic allowance multiplies a zero normal entry by the infinite range: NaN.
        is_in_convex_hull_with_facet_normal(references, normals, queries, tolerance=None)


# Square [0, 1]^2: facet reference points and inward normals of its four edges.
_SQUARE_FACET_POINTS = [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]
_SQUARE_INWARD_NORMALS = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]


def test_coordinate_range_sets_the_automatic_facet_tolerance() -> None:
    """A supplied coordinate range replaces the facet range in the automatic tolerance."""
    # The query lies 1e-15 outside [0, 1e-3]. The range 1 gives the allowance
    # 10 * spacing(1), about 2.2e-15; the range 1e-3 gives about 2e-18.
    references, normals, query = [[0.0], [1e-3]], [[1.0], [-1.0]], [[-1e-15]]
    inside, score = is_in_convex_hull_with_facet_normal(
        references, normals, query, coordinate_range=[1.0]
    )
    assert_array_equal(inside, [True])
    assert_allclose(score, [1e-15 - 10.0 * np.spacing(1.0)], rtol=1e-12)
    outside_score = 1e-15 - 10.0 * np.spacing(1e-3)
    for coordinate_range in ([1e-3], None):
        inside, score = is_in_convex_hull_with_facet_normal(
            references, normals, query, coordinate_range=coordinate_range
        )
        assert_array_equal(inside, [False])
        assert_allclose(score, [outside_score], rtol=1e-12)
    with pytest.raises(ValueError, match="coordinate_range"):
        is_in_convex_hull_with_facet_normal(references, normals, query, coordinate_range=[1.0, 1.0])
    # A distant query in the same call does not enlarge the tolerance of the query 2.
    for queries in ([[2.0]], [[2.0], [1e16]]):
        inside, _ = is_in_convex_hull_with_facet_normal([[0.0], [1.0]], [[1.0], [-1.0]], queries)
        assert not inside[0]


@pytest.mark.parametrize(
    "variant_score_policy",
    [None, DeficitScoringPolicy(score_good="worst-case")],
    ids=["largest-deficit", "worst-case-variant"],
)
def test_facet_membership_does_not_depend_on_the_batch_size(
    variant_score_policy: DeficitScoringPolicy | None,
) -> None:
    """Facet labels and scores are the same for every membership batch size."""
    queries = [[0.5, 0.5], [1.2, 0.5], [1.0, 0.25], [0.9, 0.1], [-0.5, 2.0]]
    results = [
        is_in_convex_hull_with_facet_normal(
            _SQUARE_FACET_POINTS,
            _SQUARE_INWARD_NORMALS,
            queries,
            compute_variant_score=variant_score_policy is not None,
            variant_score_policy=variant_score_policy,
            membership_batch_size=batch_size,
        )
        for batch_size in (1, 2, None)
    ]
    assert_array_equal(results[0][0], [True, False, True, True, False])
    for labels, score in results[1:]:
        assert_array_equal(labels, results[0][0])
        assert_array_equal(score, results[0][1])


def test_variant_scorer_receives_bounded_row_batches() -> None:
    """A custom variant scorer receives row batches no larger than the batch size."""
    calls: list[int] = []

    def largest_deficit(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Record the row count of one call and return the largest deficit of each row."""
        del weights
        calls.append(deficits.shape[0])
        return np.asarray(np.max(deficits, axis=1))

    # All queries are inside, so every row reaches the inside-row scorer.
    queries = [[0.5, 0.5], [0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]]
    policy = DeficitScoringPolicy(score_good=largest_deficit)
    batched = is_in_convex_hull_with_facet_normal(
        _SQUARE_FACET_POINTS,
        _SQUARE_INWARD_NORMALS,
        queries,
        compute_variant_score=True,
        variant_score_policy=policy,
        membership_batch_size=2,
    )
    assert calls == [2, 2, 1]
    unbatched = is_in_convex_hull_with_facet_normal(
        _SQUARE_FACET_POINTS,
        _SQUARE_INWARD_NORMALS,
        queries,
        compute_variant_score=True,
        variant_score_policy=policy,
    )
    assert calls == [2, 2, 1, 5]
    assert_array_equal(batched[0], unbatched[0])
    assert_array_equal(batched[1], unbatched[1])


def test_facet_membership_rejects_zero_normals_empty_facets_and_a_conflicting_range() -> None:
    """Facet membership rejects zero normals, no facets, a conflicting range, and bad batches."""
    with pytest.raises(ValueError, match="nonzero entry"):
        is_in_convex_hull_with_facet_normal([[0.0, 0.0]], [[0.0, 0.0]], [[1.0, 1.0]])
    with pytest.raises(ValueError, match="at least one facet"):
        is_in_convex_hull_with_facet_normal(np.empty((0, 2)), np.empty((0, 2)), [[1.0, 1.0]])
    # A coordinate range applies only to the automatic tolerance.
    with pytest.raises(ValueError, match="automatic tolerance"):
        is_in_convex_hull_with_facet_normal(
            [[0.0], [1.0]], [[1.0], [-1.0]], [[0.5]], tolerance=0.0, coordinate_range=[1.0]
        )
    with pytest.raises(ValueError, match="nonnegative"):
        is_in_convex_hull_with_facet_normal(
            [[0.0], [1.0]], [[1.0], [-1.0]], [[0.5]], coordinate_range=[-1.0]
        )
    with pytest.raises(ValueError, match="membership_batch_size"):
        is_in_convex_hull_with_facet_normal(
            [[0.0], [1.0]], [[1.0], [-1.0]], [[0.5]], membership_batch_size=0
        )
    with pytest.raises(TypeError, match="membership_batch_size"):
        is_in_convex_hull_with_facet_normal(
            [[0.0], [1.0]],
            [[1.0], [-1.0]],
            [[0.5]],
            membership_batch_size=2.0,  # type: ignore[arg-type]
        )


def test_vertex_reference_points_and_unit_facet_normals() -> None:
    """Vertex preference selects the first facet vertex as reference and gives unit normals."""
    vertices = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    facets = np.array([[0, 1], [1, 2]])
    references, normals = find_facet_reference_point_normal(
        vertices, facets, face_point_preference="vertex"
    )
    assert_allclose(references, [[0.0, 0.0], [1.0, 0.0]], atol=1e-12)
    assert_allclose(np.linalg.norm(normals, axis=1), 1.0)


@pytest.mark.parametrize("invalid", [[[0.9, 1.9]], [[False, True]], [[0j, 1j]], [[0, np.inf]]])
def test_facet_indices_reject_raw_noninteger_data(invalid: ArrayLike) -> None:
    """Facet indices reject fractional, Boolean, complex, and infinite raw values."""
    # Casting these values to integers could select other vertices.
    with pytest.raises(ValueError, match="facet_indices"):
        find_facet_reference_point_normal([[0, 0], [2, 0], [0, 2]], invalid)


@pytest.mark.parametrize(
    ("points", "expected"),
    [
        (np.empty((0, 2)), 0),
        ([[1.0, 2.0]], 0),
        ([[0.0], [1.0], [0.5]], 1),
        ([[2.0], [2.0]], 0),
        ([[-1e308], [1e308]], None),
        ([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], 1),
        ([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], 2),
        ([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]], 2),
        ([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 3),
        ([[-1e308, 0.0], [1e308, 0.0]], None),
        # Finite offsets, but the first singular value sqrt(10) * 8e307 overflows.
        ([[0.0, 0.0]] + 10 * [[8e307, 0.0]] + [[0.0, 8e307]], None),
        ([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], 1),
    ],
    ids=[
        "no-point",
        "one-point",
        "interval",
        "repeated-value",
        "overflowing-length",
        "line",
        "triangle",
        "planar-square",
        "tetrahedron",
        "overflowing-offset",
        "overflowing-singular-value",
        "repeated-point",
    ],
)
def test_affine_rank_counts_independent_point_offsets(
    points: ArrayLike, expected: int | None
) -> None:
    """The affine rank counts independent point offsets, or is None when values overflow."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert compute_affine_rank(points) == expected


def test_convex_hull_reports_overflowing_offsets_as_a_range_error() -> None:
    """A hull of points with overflowing offsets raises a range error, not a rank error."""
    # The offset 1e308 - (-1e308) overflows, although the points span the plane.
    with pytest.raises(ValueError, match="float64 range"):
        convex_hull([[-1e308, 0.0], [1e308, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="affine rank is 1"):
        convex_hull([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])


def test_geometry_value_records_compare_exact_array_values() -> None:
    """Geometry records compare by array values, not by array identity."""
    assert Ellipsoid(np.zeros(2), np.ones(2), np.eye(2)) == Ellipsoid(
        np.zeros(2), np.ones(2), np.eye(2)
    )
    assert Ellipsoid(np.zeros(2), np.ones(2), np.eye(2)) != Ellipsoid(
        np.array([0.0, 1.0]), np.ones(2), np.eye(2)
    )
    assert convex_hull([[0.0], [1.0]]) == convex_hull([[0.0], [1.0]])


def test_ellipse_and_circle_radii_follow_their_semi_axes() -> None:
    """Ellipse and circle radii normalize offsets by their semi-axes."""
    # The squared radius is (x / a)**2 + (y / b)**2.
    points = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    assert_allclose(
        ellipse_2d([0.0, 0.0], [2.0, 1.0]).normalized_radius_squared(points),
        [0.0, 1.0, 4.0],
        atol=1e-12,
    )
    assert_allclose(
        circle_2d([0.0, 0.0], 2.0).normalized_radius_squared(points[:2]), [0.0, 1.0], atol=1e-12
    )


def test_rotated_ellipse_swaps_its_world_axes() -> None:
    """A quarter-turn rotation moves the long ellipse axis to the world y direction."""
    ellipse = ellipse_2d([1.0, 2.0], [2.0, 1.0], np.pi / 2)
    assert_allclose(ellipse.normalized_radius_squared([[1.0, 4.0], [2.0, 2.0]]), [1.0, 1.0])


def test_valid_rotation_matrix_keeps_boundary_and_interior_geometry() -> None:
    """An orthonormal rotation matrix keeps signed boundary and interior classification."""
    ellipsoid = Ellipsoid(np.array([1.0, 2.0]), np.array([2.0, 1.0]), [[0, -1], [1, 0]])
    inside, score = ellipsoid.classify([[1, 4], [1, 3.999998], [1, 4.2]])
    assert_array_equal(inside, [True, True, False])
    # The point (1, 4.2) has normalized radius 1.1, so its score is 1.1**2 - 1 = 0.21.
    assert_allclose(score[[0, 2]], [0, 0.21], atol=1e-12)
    assert score[1] < 0


def test_rotated_ellipsoid_preserves_independent_world_boundaries() -> None:
    """A rotated ellipsoid keeps its world boundaries and quadratic form."""
    # The right-angle rotation swaps the unequal world axes 2 and 3.
    geometry = ellipsoid_3d([1.0, 2.0, 3.0], [2.0, 3.0, 4.0], 0, 0, np.pi / 2)
    inside, score = geometry.classify([[1, 2, 3], [1, 4, 3], [1, 6, 3]])
    assert_array_equal(inside, [True, True, False])
    assert_allclose(score, [-1.0, 0.0, 3.0], atol=1e-12)
    assert geometry.dimension == 3
    assert_allclose(geometry.quadratic_form, np.diag([1 / 9, 1 / 4, 1 / 16]), atol=1e-12)


def test_ellipsoid_and_sphere_default_to_zero_rotation() -> None:
    """Ellipsoid and sphere factories default to zero rotation."""
    # Without rotation, the semi-axis endpoint (3, 2, 3) has normalized radius one.
    points = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 3.0]])
    assert_allclose(
        ellipsoid_3d([1.0, 2.0, 3.0], [2.0, 3.0, 4.0]).normalized_radius_squared(points),
        [0.0, 1.0],
        atol=1e-12,
    )
    assert_allclose(
        sphere_3d([1.0, 2.0, 3.0], 2.0).normalized_radius_squared(points), [0.0, 1.0], atol=1e-12
    )


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_ellipsoid_radius_is_invariant_under_uniform_scale(scale: float) -> None:
    """Uniform scaling of coordinates and semi-axes keeps normalized radii and scores."""
    shape = Ellipsoid(np.zeros(2), np.full(2, scale), np.eye(2))
    samples = np.array([[0, 0], [scale, 0], [2 * scale, 0]])
    assert_allclose(shape.normalized_radius_squared(samples), [0, 1, 4], atol=1e-14)
    labels, scores = shape.classify(samples)
    assert_array_equal(labels, [True, True, False])
    assert_allclose(scores, [-1, 0, 3], atol=1e-14)


def test_rotated_anisotropic_ellipsoid_uses_local_principal_axes() -> None:
    """A rotated anisotropic ellipsoid measures radii along its local principal axes."""
    rotation = np.array([[0.6, -0.8], [0.8, 0.6]])
    shape = Ellipsoid(np.zeros(2), np.array([1e5, 2e5]), rotation)
    # The inverse rotation maps (6e4, 8e4) to the local point (1e5, 0) on the 1e5 semi-axis.
    assert_allclose(shape.normalized_radius_squared([[6e4, 8e4]]), [1], rtol=1e-14)


@pytest.mark.parametrize(
    "rotation",
    [np.ones((2, 2)), np.diag([1.000004, 1]), [[1, 1e-6], [0, 1]]],
    ids=["singular", "scaled", "sheared"],
)
def test_ellipsoid_rejects_a_rotation_that_is_not_orthonormal(
    rotation: np.ndarray | list[list[float]],
) -> None:
    """An ellipsoid rejects singular, scaled, and sheared rotation matrices."""
    with pytest.raises(ValueError, match="orthonormal"):
        Ellipsoid(np.zeros(2), np.ones(2), rotation)


def test_ellipsoid_validation_rejects_invalid_semi_axes_query_width_and_tolerance() -> None:
    """Ellipsoids reject nonpositive semi-axes, a wrong query width, and a negative tolerance."""
    geometry = Ellipsoid(np.array([1, 2, 3]), np.ones(3), np.eye(3))
    with pytest.raises(ValueError, match="positive"):
        ellipse_2d([0.0, 0.0], [1.0, 0.0])
    with pytest.raises(ValueError, match="sample width"):
        geometry.normalized_radius_squared([[0.0, 0.0]])
    with pytest.raises(ValueError, match="tolerance"):
        geometry.classify([[1.0, 2.0, 3.0]], tolerance=-1.0)


@pytest.mark.parametrize(
    ("factory", "center", "size", "token"),
    [
        (ellipse_2d, np.zeros((2, 2)), [0.0, 0.0, 2.0, 1.0, 0.0], "center"),
        (circle_2d, np.zeros((2, 2)), [0.0, 0.0, 2.0], "radius"),
        (ellipsoid_3d, np.zeros((2, 3)), [1.0, 2.0, 3.0, 2.0, 3.0, 4.0], "center"),
        (sphere_3d, np.zeros((2, 3)), [1.0, 2.0, 3.0, 2.0], "radius"),
    ],
)
def test_geometry_factories_reject_a_sample_matrix_and_parameter_vector(
    factory: Callable[..., Ellipsoid], center: np.ndarray, size: list[float], token: str
) -> None:
    """Geometry factories reject a sample matrix as center and a malformed size vector."""
    with pytest.raises(ValueError, match=token):
        factory(center, size)


def test_ellipsoid_radius_outside_float64_range_raises_value_error() -> None:
    """An ellipsoid radius outside the float64 range raises and names the sample."""
    # The offset 1e308 - (-1e308) = 2e308 exceeds the float64 maximum of 1.8e308.
    wide = Ellipsoid(np.array([-1e308, 0]), np.full(2, 1e308), np.eye(2))
    with pytest.raises(ValueError, match="radius squared of sample 1"):
        wide.normalized_radius_squared([[0, 0], [1e308, 0]])


def test_quadratic_form_outside_float64_range_raises_value_error() -> None:
    """A quadratic form that underflows raises instead of returning a zero matrix."""
    with pytest.raises(ValueError, match="quadratic_form"):
        # The semi-axes 1e200 give inverse squares 1e-400, which underflow to zero.
        _ = Ellipsoid(np.zeros(2), np.full(2, 1e200), np.eye(2)).quadratic_form


@pytest.mark.parametrize("dimension", [3, 40])
def test_hull_labels_follow_the_exact_facet_side(dimension: int) -> None:
    """Queries on the exact inward side of a facet are inside, and scores ignore the batch."""
    from fractions import Fraction

    rng = np.random.default_rng(100 + dimension)
    references = rng.uniform(-0.5, 0.5, (3, dimension))
    normals = rng.normal(size=(3, dimension))
    queries = rng.uniform(-1.0, 1.0, (300, dimension))
    # Move each query onto the first facet plane: solve for its largest-normal coordinate.
    pivot = int(np.argmax(np.abs(normals[0])))
    others = np.arange(dimension) != pivot
    queries[:, pivot] = (
        references[0, pivot]
        - ((queries[:, others] - references[0, others]) @ normals[0, others]) / normals[0, pivot]
    )
    # Exact rational arithmetic gives the true projection (q - p) @ n.
    exact = np.array(
        [
            float(
                sum(
                    (Fraction(float(q)) - Fraction(float(p))) * Fraction(float(n))
                    for q, p, n in zip(query, references[0], normals[0], strict=True)
                )
            )
            for query in queries
        ]
    )
    inward = exact >= 0.0
    assert 0 < np.count_nonzero(inward) < queries.shape[0]
    inside, _ = is_in_convex_hull_with_facet_normal(references[:1], normals[:1], queries)
    # The automatic tolerance of max(10, d + 2) spacings must keep inward queries inside.
    assert np.all(inside[inward])
    _, full = is_in_convex_hull_with_facet_normal(references, normals, queries)
    _, subset = is_in_convex_hull_with_facet_normal(references, normals, queries[1::3])
    assert_array_equal(subset, full[1::3])
    for index in (0, 7, 151, 299):
        _, alone = is_in_convex_hull_with_facet_normal(
            references, normals, queries[index : index + 1]
        )
        assert alone[0] == full[index]
