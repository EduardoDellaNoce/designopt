"""Check boxes, convex hulls, ellipsoids, and their membership classifications.

Classification returns a Boolean label and a signed score for each point. A nonpositive score
marks a point inside or on the boundary. Literal vertices and semi-axes give the expected
values.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designopt.core.evaluation import DeficitScoringPolicy
from designopt.core.geometry import (
    Box,
    ConvexPolytope,
    Ellipsoid,
    HullConsistencyError,
    bounding_boxes,
    box_measure,
    box_volumes,
    circle_2d,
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
    box = Box(np.array([0.0, 2.0]), np.array([1.0, 2.0]))
    inside, score = box.classify([[0.5, 2.0], [0.5, 2.25]])
    assert_array_equal(inside, [True, False])
    assert_allclose(score, [0.0, 0.25])


def test_strict_and_projected_relaxed_boxes() -> None:
    points = np.array([[0, 0], [1, 1], [-2, 0.5], [3, 0.5], [-5, 5], [8, -2]], dtype=float)
    strict, relaxed = bounding_boxes(points, np.array([True, True, False, False, False, False]))
    assert_allclose(strict.as_array(), [[0, 0], [1, 1]])
    assert_allclose(relaxed.as_array(), [[-2, -2], [3, 5]])


def test_box_fixed_volume_zero_growth_and_clipped_growth() -> None:
    """Side lengths 4 and 0.5 give volume 2; a fixed side gives zero.

    Growth 0.1 of the width 20 moves each face of [-1, 1] by 2. Growth 0.6 moves each face by
    12, so clipping returns the containing interval [-10, 10].
    """
    assert_allclose(Box([-2.0, 0.0], [2.0, 0.5]).measure, 2.0, rtol=1e-14)
    assert_allclose(Box([-2.0, 0.0], [2.0, 0.0]).measure, 0.0, rtol=0.0, atol=1e-14)
    containing = Box([-10.0], [10.0])
    current = Box([-1.0], [1.0])
    assert grow_box(current, containing, 0.0) == current
    assert_allclose(grow_box(current, containing, 0.1).as_array(), [[-3.0], [3.0]], rtol=1e-14)
    assert grow_box(current, containing, 0.6) == containing
    assert grow_box(current, containing, 1.0) == containing


def test_box_with_an_overflowing_side_length_maps_and_grows_but_its_measure_raises() -> None:
    """The side length 1e308 - (-1e308) = 2e308 exceeds the float64 maximum of 1.8e308.

    Division by the largest bound magnitude 1e308 gives the unit coordinate
    (0 - (-1)) / (1 - (-1)) = 0.5 for the point 0. The box [-1, 1] also has the unit bounds
    0.5 at this scale. Growth 0.25 moves them to 0.25 and 0.75, which interpolate to -5e307
    and 5e307.
    """
    wide = Box([-1e308], [1e308])
    assert_array_equal(wide.unit_coordinates([[0.0]]), [[0.5]])
    assert_allclose(
        grow_box(Box([-1.0], [1.0]), wide, 0.25).as_array(), [[-5e307], [5e307]], rtol=1e-15
    )
    with pytest.raises(ValueError, match="not finite"):
        _ = wide.measure


def test_box_measure_compensates_extreme_widths_and_scales_by_a_reference() -> None:
    """Side lengths 1e-200 and 1e200 have the product 1, although 1e-200 * 1e-200 underflows.

    Relative to the reference widths 2 and 4, the box [0, 1] x [0, 2] has the measure
    (1 / 2) * (2 / 4) = 0.25. The weight two on the first side gives (1 / 2)**2 * (2 / 4) =
    0.125. A zero factor gives zero.
    """
    widths = np.array([1e-200, 1e-200, 1e200, 1e200])
    assert box_measure(Box(np.zeros(4), widths)) == pytest.approx(1.0, rel=1e-14)
    reference = Box([0.0, 0.0], [2.0, 4.0])
    box = Box([0.0, 0.0], [1.0, 2.0])
    assert box_measure(box, reference_box=reference) == 0.25
    assert box_measure(box, weights=[2.0, 1.0], reference_box=reference) == pytest.approx(
        0.125, rel=1e-15
    )
    assert box_measure(box, factor=0.0) == 0.0


def test_box_volumes_equal_box_measure_row_by_row() -> None:
    """Many boxes at once give the single-box measures bit for bit, also at range limits.

    The rows cover an ordinary box, compensating widths 1e-200 and 1e200, a zero width,
    opposite-sign bounds whose width overflows, and a product below the normal range.
    """
    lower = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [-1.7e308, -1.0], [0.0, 0.0]])
    upper = np.array([[2.0, 3.0], [1e-200, 1e200], [0.0, 1.0], [1.7e308, 1.0], [1e-160, 1e-160]])
    factors = np.array([0.5, 1.0, 1.0, 0.25, 1.0])
    expected = [
        box_measure(Box(low, high), factor=factor)
        for low, high, factor in zip(lower, upper, factors, strict=True)
    ]
    assert_array_equal(box_volumes(lower, upper, factors), expected)


@pytest.mark.parametrize("factor", [-1.0, np.nan, np.inf])
def test_empty_box_batch_rejects_invalid_raw_scalar_factors(factor: float) -> None:
    """Reject invalid scalar factors before broadcasting them to zero box rows."""
    with pytest.raises(ValueError, match="factors"):
        box_volumes(np.empty((0, 1)), np.empty((0, 1)), factors=factor)


@pytest.mark.parametrize("factor", [1.0 + 2.0j, 1.0 + 0.0j])
def test_box_batch_rejects_complex_array_factors(factor: complex) -> None:
    """Reject a complex factor for one unit interval, including a zero imaginary part."""
    with pytest.raises(ValueError, match=r"factors.*real"):
        box_volumes([[0.0]], [[1.0]], factors=np.array([factor]))


def test_box_contains_is_the_membership_of_classify_without_scores() -> None:
    """A far point whose unit coordinate overflows is outside; classify raises for it."""
    box = Box([0.0, 0.0], [1e-300, 1.0])
    points = np.array([[0.0, 0.5], [1e-300, 1.0], [0.5e-300, -0.1]])
    assert_array_equal(box.contains(points), box.classify(points)[0])
    assert_array_equal(box.contains([[1e10, 0.5]]), [False])
    with pytest.raises(ValueError, match="not finite"):
        box.classify([[1e10, 0.5]])


def test_box_snapshot_survives_source_mutation_and_pickle() -> None:
    lower = np.array([0.0, 1.0])
    box = Box(lower, [2.0, 3.0])
    lower[0] = -10.0
    assert_allclose(box.lower, [0.0, 1.0], atol=1e-12)
    restored = pickle.loads(pickle.dumps(box))
    assert restored == box
    with pytest.raises(ValueError):
        restored.upper[0] = 4.0


def test_convex_hull_measure_and_membership() -> None:
    hull = convex_hull([[0, 0], [1, 0], [1, 1], [0, 1]])
    assert hull.measure == pytest.approx(1.0, abs=1e-12)
    inside, score = hull.classify([[0.5, 0.5], [1.1, 0.5], [1.0, 1.0]])
    assert_array_equal(inside, [True, False, True])
    assert score[0] <= 0.0
    assert score[1] > 0.0


def test_convex_hull_with_a_vertex_at_the_coordinate_origin() -> None:
    """The shoelace area is |0.1 * 1.0 - 0.1 * 0.2| / 2 = 0.04.

    Every generator lies in its hull.
    """
    points = [[0.0, 0.0], [0.1, 0.1], [0.2, 1.0]]
    hull = convex_hull(points)
    assert hull.measure == pytest.approx(0.04, abs=1e-14)
    assert_array_equal(hull.classify(points)[0], [True, True, True])


def test_convex_hull_of_rounded_four_dimensional_points_contains_every_point() -> None:
    """One-decimal coordinates make several points coplanar on a facet.

    Qhull rounds each facet normal, so a coplanar point can lie a few machine epsilons outside
    the plane through the facet vertices. Each offset is -max(points @ normal), so every point
    satisfies every stored inequality exactly and classifies inside, also with zero tolerance.
    """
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
    assert np.all(points @ hull.equations[:, :-1].T + hull.equations[:, -1] <= 0.0)
    assert np.all(hull.classify(points)[0])
    assert np.all(hull.classify(points, tolerance=0.0)[0])
    assert_array_equal(
        hull.classify([np.mean(points, axis=0), [2.0, 2.0, 2.0, 2.0]])[0], [True, False]
    )


def test_polytope_classification_honors_a_stored_offset_beyond_its_points() -> None:
    """The facet x + y <= 1 + 32 * eps lies 32 * eps beyond its vertices (1, 0) and (0, 1).

    The vertex allowance is 64 * eps * max(|v| @ |n|, |n| @ ptp, |offset|) = 128 * eps. The
    queries have x + y = 1 + 16 * eps and 1 + 48 * eps. Every value is exact in binary.
    """
    eps = np.finfo(float).eps
    polytope = ConvexPolytope(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        [[0, 1], [1, 2], [2, 0]],
        [[0.0, -1.0, 0.0], [1.0, 1.0, -(1.0 + 32.0 * eps)], [-1.0, 0.0, 0.0]],
        0.5,
    )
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
def test_polytope_reports_facets_that_disagree_with_their_points(equations: object) -> None:
    """The triangle (0, 0), (1, 0), (0, 1) has the facets y >= 0, x + y <= 1, and x >= 0.

    The offset -2 gives the facet vertices (1, 0) and (0, 1) the residual -1 instead of 0.
    The extra point (2, 2) has x + y = 4, so it lies outside the facet x + y <= 1.
    """
    points = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]
    with pytest.raises(HullConsistencyError, match="equations"):
        ConvexPolytope(points, [[0, 1], [1, 2], [2, 0]], equations, 0.5)


def test_convex_hull_classification_is_translation_scale_and_rotation_invariant() -> None:
    """Scaling, rotation, and translation form an affine map, which preserves membership labels."""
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
    """Linear-programming (LP) membership scores -1 for a feasible and 1 for an infeasible point."""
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
    generators: object, queries: object, expected: list[bool]
) -> None:
    labels, scores = is_in_convex_hull_linear_programming(generators, queries)
    assert_array_equal(labels, expected)
    assert_allclose(scores, np.where(expected, -1, 1), rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="ambient dimension"):
        convex_hull(generators)


def test_facet_offsets_keep_every_hull_point_inside() -> None:
    """With the returned offsets, every input point classifies inside even with zero tolerance.

    The interval [0, 1] with the offset 0.5 on its upper facet accepts 1.25 with the score
    -0.25 and rejects 1.75 with the score 0.25.
    """
    points = np.array([[0.1, 0.2], [0.7, 0.3], [0.4, 0.9], [0.35, 0.45], [0.3, 0.6]])
    facet_points, normals, _, _, offsets = find_convex_hull_facet_normal_inside(points)
    assert offsets.shape == (facet_points.shape[0],)
    assert np.all(offsets >= 0.0)
    assert np.all(offsets < 1e-12)
    inside, _ = is_in_convex_hull_with_facet_normal(
        facet_points, normals, points, tolerance=0.0, facet_offset=offsets
    )
    assert np.all(inside)
    shifted, score = is_in_convex_hull_with_facet_normal(
        [[0.0], [1.0]], [[1.0], [-1.0]], [[1.25], [1.75]], tolerance=0.0, facet_offset=[0.0, 0.5]
    )
    assert_array_equal(shifted, [True, False])
    assert_allclose(score, [-0.25, 0.25], atol=1e-12)


def test_variant_score_policy_ranks_facet_deficits_without_changing_labels() -> None:
    """The interval [0, 1] gives 0.25 the facet margins 0.25 and 0.75, and 1.5 the violation 0.5.

    The default variant score is the negative geometric mean -sqrt(0.25 * 0.75) = -0.4330 and
    the violation norm 0.5. The worst-case scorer gives -0.25 and 0.5.
    """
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
    """The exterior offset 2**-11 is representable next to the origin 1e12."""
    for origin in (0.0, 1e12):
        labels, _ = is_in_convex_hull_with_facet_normal(
            [[origin], [origin + 1]],
            [[1], [-1]],
            [[origin], [origin + 0.5], [origin + 1 + 2**-11]],
        )
        assert_array_equal(labels, [True, True, False])


def test_explicit_facet_tolerance_does_not_need_the_automatic_allowance() -> None:
    """Facet references 2e308 apart give an infinite reference range.

    Both facets have the normal [0, 1], so the projections of [0, 1] and [0, -1] are 1 and -1.
    The tolerance 0.1 gives the deficits -1.1 and 0.9. The automatic allowance multiplies the
    zero normal component by the infinite range and gives NaN, so an omitted tolerance raises.
    """
    references = [[-1e308, 0.0], [1e308, 0.0]]
    normals = [[0.0, 1.0], [0.0, 1.0]]
    queries = [[0.0, 1.0], [0.0, -1.0]]
    inside, score = is_in_convex_hull_with_facet_normal(references, normals, queries, tolerance=0.1)
    assert_array_equal(inside, [True, False])
    assert_allclose(score, [-1.1, 0.9], atol=1e-12)
    with pytest.raises(ValueError, match="allowance"):
        is_in_convex_hull_with_facet_normal(references, normals, queries, tolerance=None)


def test_vertex_reference_points_and_unit_facet_normals() -> None:
    vertices = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    facets = np.array([[0, 1], [1, 2]])
    references, normals = find_facet_reference_point_normal(
        vertices, facets, face_point_preference="vertex"
    )
    assert_allclose(references, [[0.0, 0.0], [1.0, 0.0]], atol=1e-12)
    assert_allclose(np.linalg.norm(normals, axis=1), 1.0)


@pytest.mark.parametrize("invalid", [[[0.9, 1.9]], [[False, True]], [[0j, 1j]], [[0, np.inf]]])
def test_facet_indices_reject_raw_noninteger_data(invalid: object) -> None:
    with pytest.raises(ValueError, match="facet_indices"):
        find_facet_reference_point_normal([[0, 0], [2, 0], [0, 2]], invalid)


def test_geometry_value_records_compare_exact_array_values() -> None:
    assert Ellipsoid(np.zeros(2), np.ones(2), np.eye(2)) == Ellipsoid(
        np.zeros(2), np.ones(2), np.eye(2)
    )
    assert Ellipsoid(np.zeros(2), np.ones(2), np.eye(2)) != Ellipsoid(
        np.array([0.0, 1.0]), np.ones(2), np.eye(2)
    )
    assert convex_hull([[0.0], [1.0]]) == convex_hull([[0.0], [1.0]])


def test_ellipse_and_circle_radii_follow_their_semi_axes() -> None:
    """Squared normalized radii are (x/a)**2 + (y/b)**2 for an axis-aligned ellipse."""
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
    """A quarter turn maps the semi-axis 2 to the world y direction."""
    ellipse = ellipse_2d([1.0, 2.0], [2.0, 1.0], np.pi / 2)
    assert_allclose(ellipse.normalized_radius_squared([[1.0, 4.0], [2.0, 2.0]]), [1.0, 1.0])


def test_valid_rotation_matrix_keeps_boundary_and_interior_geometry() -> None:
    """The quarter-turn matrix maps the length-two local axis to the world y direction.

    The point (1, 4.2) has normalized radius 1.1, so its score is 1.1**2 - 1 = 0.21.
    """
    ellipsoid = Ellipsoid(np.array([1.0, 2.0]), np.array([2.0, 1.0]), [[0, -1], [1, 0]])
    inside, score = ellipsoid.classify([[1, 4], [1, 3.999998], [1, 4.2]])
    assert_array_equal(inside, [True, True, False])
    assert_allclose(score[[0, 2]], [0, 0.21], atol=1e-12)
    assert score[1] < 0


def test_rotated_ellipsoid_preserves_independent_world_boundaries() -> None:
    """A right-angle rotation swaps the unequal world axes 2 and 3."""
    geometry = ellipsoid_3d([1.0, 2.0, 3.0], [2.0, 3.0, 4.0], 0, 0, np.pi / 2)
    inside, score = geometry.classify([[1, 2, 3], [1, 4, 3], [1, 6, 3]])
    assert_array_equal(inside, [True, True, False])
    assert_allclose(score, [-1.0, 0.0, 3.0], atol=1e-12)
    assert geometry.dimension == 3
    assert_allclose(geometry.quadratic_form, np.diag([1 / 9, 1 / 4, 1 / 16]), atol=1e-12)


def test_ellipsoid_and_sphere_default_to_zero_rotation() -> None:
    """With omitted angles, the semi-axis endpoint (3, 2, 3) has normalized radius one."""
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
    shape = Ellipsoid(np.zeros(2), np.full(2, scale), np.eye(2))
    samples = np.array([[0, 0], [scale, 0], [2 * scale, 0]])
    assert_allclose(shape.normalized_radius_squared(samples), [0, 1, 4], atol=1e-14)
    labels, scores = shape.classify(samples)
    assert_array_equal(labels, [True, True, False])
    assert_allclose(scores, [-1, 0, 3], atol=1e-14)


def test_rotated_anisotropic_ellipsoid_uses_local_principal_axes() -> None:
    """The rotation maps (6e4, 8e4) to the local point (1e5, 0), on the 1e5 semi-axis."""
    rotation = np.array([[0.6, -0.8], [0.8, 0.6]])
    shape = Ellipsoid(np.zeros(2), np.array([1e5, 2e5]), rotation)
    assert_allclose(shape.normalized_radius_squared([[6e4, 8e4]]), [1], rtol=1e-14)


@pytest.mark.parametrize(
    "rotation",
    [np.ones((2, 2)), np.diag([1.000004, 1]), [[1, 1e-6], [0, 1]]],
    ids=["singular", "scaled", "sheared"],
)
def test_ellipsoid_rejects_a_rotation_that_is_not_orthonormal(rotation: object) -> None:
    with pytest.raises(ValueError, match="orthonormal"):
        Ellipsoid(np.zeros(2), np.ones(2), rotation)


def test_ellipsoid_validation_rejects_invalid_semi_axes_query_width_and_tolerance() -> None:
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
    with pytest.raises(ValueError, match=token):
        factory(center, size)


def test_ellipsoid_radius_outside_float64_range_raises_value_error() -> None:
    """The offset 1e308 - (-1e308) = 2e308 exceeds the float64 maximum of 1.8e308."""
    wide = Ellipsoid(np.array([-1e308, 0]), np.full(2, 1e308), np.eye(2))
    with pytest.raises(ValueError, match="radius squared of sample 1"):
        wide.normalized_radius_squared([[0, 0], [1e308, 0]])


def test_quadratic_form_outside_float64_range_raises_value_error() -> None:
    """The semi-axes 1e200 give inverse squares of 1e-400, which underflow to zero."""
    with pytest.raises(ValueError, match="quadratic_form"):
        _ = Ellipsoid(np.zeros(2), np.full(2, 1e200), np.eye(2)).quadratic_form
