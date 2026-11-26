# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check boxes, convex hulls, ellipsoids, and their membership classifications.

Classification returns a Boolean label and a signed score for each point. A nonpositive score
marks a point inside or on the boundary. Literal vertices and semi-axes give the expected
values.
"""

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
    """Check box scores zero width dimension.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A zero-width coordinate at two has zero deficit on-plane and deficit 0.25 at 2.25.

    Regression: Fixed box coordinates must classify off-plane points with their true violation.
    """
    box = Box(np.array([0.0, 2.0]), np.array([1.0, 2.0]))
    inside, score = box.classify([[0.5, 2.0], [0.5, 2.25]])
    assert_array_equal(inside, [True, False])
    assert_allclose(score, [0.0, 0.25])


def test_strict_and_projected_relaxed_boxes() -> None:
    """Check strict and projected relaxed boxes.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The accepted square gives strict bounds [0, 1]. Rejected samples restrict individual projected
    faces to the literal relaxed bounds.

    Regression: Relaxed bounding boxes must use coordinate projections of rejected samples.
    """
    points = np.array([[0, 0], [1, 1], [-2, 0.5], [3, 0.5], [-5, 5], [8, -2]], dtype=float)
    strict, relaxed = bounding_boxes(points, np.array([True, True, False, False, False, False]))
    assert_allclose(strict.as_array(), [[0, 0], [1, 1]])
    assert_allclose(relaxed.as_array(), [[-2, -2], [3, 5]])


def test_box_fixed_volume_zero_growth_and_clipped_growth() -> None:
    """Check box fixed volume zero growth and clipped growth.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Side lengths 4 and 0.5 give volume 2; a fixed side gives zero.

    Growth 0.1 of the width 20 moves each face of [-1, 1] by 2. Growth 0.6 moves each face by 12, so
    clipping returns the containing interval [-10, 10].

    Regression: Box volume and growth must keep fixed sides and containing limits.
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
    """Check box with an overflowing side length maps and grows but its measure raises.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The side length 1e308 - (-1e308) = 2e308 exceeds the float64 maximum of 1.8e308.

    Division by the largest bound magnitude 1e308 gives the unit coordinate (0 - (-1)) / (1 - (-1))
    = 0.5 for the point 0. The box [-1, 1] also has the unit bounds 0.5 at this scale. Growth 0.25
    moves them to 0.25 and 0.75, which interpolate to -5e307 and 5e307.

    Regression: Overflowing box widths must not prevent stable coordinate mapping and growth.
    """
    wide = Box([-1e308], [1e308])
    assert_array_equal(wide.unit_coordinates([[0.0]]), [[0.5]])
    assert_allclose(
        grow_box(Box([-1.0], [1.0]), wide, 0.25).as_array(), [[-5e307], [5e307]], rtol=1e-15
    )
    with pytest.raises(ValueError, match="not finite"):
        _ = wide.measure


def test_box_measure_compensates_extreme_widths_and_scales_by_a_reference() -> None:
    """Check box measure compensates extreme widths and scales by a reference.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Side lengths 1e-200 and 1e200 have the product 1, although 1e-200 * 1e-200 underflows.

    Relative to the reference widths 2 and 4, the box [0, 1] x [0, 2] has the measure (1 / 2) * (2 /
    4) = 0.25. The weight two on the first side gives (1 / 2)**2 * (2 / 4) = 0.125. A zero factor
    gives zero.

    Regression: Box measure must retain compensating widths and reference-weighted scaling.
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


@pytest.mark.parametrize("rows", [slice(None), [0, 2]], ids=["range-limits", "ordinary"])
def test_box_volumes_equal_box_measure_row_by_row(rows: slice | list[int]) -> None:
    """Check box volumes equal box measure row by row.

    Parameters
    ----------
    rows : slice or list of int
        Selected rows of the fixture. All rows include range limits. Rows 0 and 2 form an
        ordinary batch, which takes the plain-product path of ``box_volumes``.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Many boxes at once give the single-box measures bit for bit, also at range limits.

    The rows cover an ordinary box, compensating widths 1e-200 and 1e200, a zero width,
    opposite-sign bounds whose width overflows, and a product below the normal range.

    Regression: Batched box volumes must match individual measures at numerical range limits,
    and the plain-product path of an ordinary batch must match them too.
    """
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
    """Reject invalid scalar factors before broadcasting them to zero box rows."""
    with pytest.raises(ValueError, match="factors"):
        box_volumes(np.empty((0, 1)), np.empty((0, 1)), factors=factor)


@pytest.mark.parametrize("factor", [1.0 + 2.0j, 1.0 + 0.0j])
def test_box_batch_rejects_complex_array_factors(factor: complex) -> None:
    """Reject a complex factor for one unit interval, including a zero imaginary part."""
    with pytest.raises(ValueError, match=r"factors.*real"):
        box_volumes([[0.0]], [[1.0]], factors=np.array([factor]))


def test_box_contains_is_the_membership_of_classify_without_scores() -> None:
    """Check box contains is the membership of classify without scores.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A far point whose unit coordinate overflows is outside; classify raises for it.

    Regression: Membership-only checks must not require representable classification scores.
    """
    box = Box([0.0, 0.0], [1e-300, 1.0])
    points = np.array([[0.0, 0.5], [1e-300, 1.0], [0.5e-300, -0.1]])
    assert_array_equal(box.contains(points), box.classify(points)[0])
    assert_array_equal(box.contains([[1e10, 0.5]]), [False])
    with pytest.raises(ValueError, match="not finite"):
        box.classify([[1e10, 0.5]])


def test_box_snapshot_survives_source_mutation_and_pickle() -> None:
    """Check box snapshot survives source mutation and pickle.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Changing the source lower bound cannot alter the box. Restored upper bounds must reject writes
    and preserve value equality.

    Regression: Box records must own bounds and remain immutable after serialization.
    """
    lower = np.array([0.0, 1.0])
    box = Box(lower, [2.0, 3.0])
    lower[0] = -10.0
    assert_allclose(box.lower, [0.0, 1.0], atol=1e-12)
    restored = pickle.loads(pickle.dumps(box))
    assert restored == box
    with pytest.raises(ValueError):
        restored.upper[0] = 4.0


def test_convex_hull_measure_and_membership() -> None:
    """Check convex hull measure and membership.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The unit square has area one. Its center and corner are inside, while x=1.1 lies beyond its
    right facet.

    Regression: Square hulls must retain unit area, boundary membership, and score signs.
    """
    hull = convex_hull([[0, 0], [1, 0], [1, 1], [0, 1]])
    assert hull.measure == pytest.approx(1.0, abs=1e-12)
    inside, score = hull.classify([[0.5, 0.5], [1.1, 0.5], [1.0, 1.0]])
    assert_array_equal(inside, [True, False, True])
    assert score[0] <= 0.0
    assert score[1] > 0.0


def test_convex_hull_with_a_vertex_at_the_coordinate_origin() -> None:
    """Check convex hull with a vertex at the coordinate origin.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The shoelace area is |0.1 * 1.0 - 0.1 * 0.2| / 2 = 0.04.

    Every generator lies in its hull.

    Regression: A hull vertex at the origin must not corrupt facet construction or area.
    """
    points = [[0.0, 0.0], [0.1, 0.1], [0.2, 1.0]]
    hull = convex_hull(points)
    assert hull.measure == pytest.approx(0.04, abs=1e-14)
    assert_array_equal(hull.classify(points)[0], [True, True, True])


def test_convex_hull_of_rounded_four_dimensional_points_contains_every_point() -> None:
    """Check convex hull of rounded four dimensional points contains every point.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    One-decimal coordinates make several points coplanar on a facet.

    Qhull rounds each facet normal, so a coplanar point can lie a few machine epsilons outside the
    plane through the facet vertices. Each offset is -max(points @ normal), so every point satisfies
    every stored inequality exactly and classifies inside, also with zero tolerance.

    Regression: Rounded high-dimensional hull generators must not classify outside their own hull.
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


def test_four_dimensional_cube_hull_has_no_zero_volume_facet() -> None:
    """Check that the hull of the corners of a four-dimensional cube keeps only valid facets.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Each of the 8 cubic faces of ``[0, 1]^4`` has 8 corners, more than the 4 vertices of one
    facet simplex. Qhull therefore splits each face into simplices, and some of these simplices
    have zero volume: their unit edges span fewer than 3 directions. Every kept facet must pass
    the edge and rank checks of the normal search, and the kept equations must still hold one
    plane per face. With the offsets of the inward-normal hull, every corner lies inside with
    zero tolerance. The center lies inside, and a point beyond the face ``x1 = 1`` lies outside.

    Regression: A zero-volume simplex of a flat face returned as a facet (the inward-normal
    search then raises "facet 1 is degenerate"), or a removal that deletes the plane of a face.
    """
    corners = np.array(list(itertools.product([0.0, 1.0], repeat=4)))
    facet_indices, measure = compute_convex_hull(corners)
    assert_allclose(measure, 1.0, rtol=1e-12)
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
    """Check polytope classification honors a stored offset beyond its points.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The facet x + y <= 1 + 32 * eps lies 32 * eps beyond its vertices (1, 0) and (0, 1).

    The vertex allowance is 64 * eps * max(|v| @ |n|, |n| @ ptp, |offset|) = 128 * eps. The queries
    have x + y = 1 + 16 * eps and 1 + 48 * eps. Every value is exact in binary.

    Regression: Classification must use stored facet offsets beyond vertex planes.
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
def test_polytope_reports_facets_that_disagree_with_their_points(
    equations: list[list[float]],
) -> None:
    """Check polytope reports facets that disagree with their points.

    Parameters
    ----------
    equations : list[list[float]]
        Controlled facet equations, including the stated inconsistent cases.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The triangle (0, 0), (1, 0), (0, 1) has the facets y >= 0, x + y <= 1, and x >= 0.

    The offset -2 gives the facet vertices (1, 0) and (0, 1) the residual -1 instead of 0. The extra
    point (2, 2) has x + y = 4, so it lies outside the facet x + y <= 1.

    Regression: Inconsistent facet equations must fail rather than define misleading membership.
    """
    points = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]
    with pytest.raises(HullConsistencyError, match="equations"):
        ConvexPolytope(points, [[0, 1], [1, 2], [2, 0]], equations, 0.5)


def test_convex_hull_classification_is_translation_scale_and_rotation_invariant() -> None:
    """Check convex hull classification is translation scale and rotation invariant.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Scaling, rotation, and translation form an affine map, which preserves membership labels.

    Regression: Representable geometric transformations must preserve hull membership.
    """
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
    """Check facet and linear programming membership agree for a square.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Linear-programming (LP) membership scores -1 for a feasible and 1 for an infeasible point.

    Regression: Facet and linear-programming membership must agree on analytic square cases.
    """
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
    generators: list[list[int]], queries: list[list[float]], expected: list[bool]
) -> None:
    """Check linear-programming membership supports lower dimensional convex sets.

    Parameters
    ----------
    generators : list[list[int]]
        Vertices of a segment, point, or triangle in a larger ambient space.
    queries : list[list[float]]
        Inside and outside query points for the selected lower-dimensional convex set.
    expected : list[bool]
        Literal expected values calculated independently for this parameterized case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Convex combinations define segments, points, and planar triangles in their ambient spaces. Facet
    hull construction requires full ambient dimension.

    Regression: Linear-programming membership must support degenerate convex sets.
    """
    labels, scores = is_in_convex_hull_linear_programming(generators, queries)
    assert_array_equal(labels, expected)
    assert_allclose(scores, np.where(expected, -1, 1), rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="ambient dimension"):
        convex_hull(generators)


def test_lp_membership_with_hull_vertices_only_keeps_clear_labels() -> None:
    """Check that the hull-vertex generators classify clear queries as all generators do.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The unit square is the convex hull of its four corners. The interior generators add no new
    convex combination, so the queries at least 0.25 from the boundary keep their labels and
    scores. A segment does not span the plane, so it has no full-dimensional hull to reduce.

    Regression: The hull-vertex option must solve for the same convex set, and the polytope
    method must accept it.
    """
    corners = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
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
    """Check facet offsets keep every hull point inside.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    With the returned offsets, every input point classifies inside even with zero tolerance.

    The interval [0, 1] with the offset 0.5 on its upper facet accepts 1.25 with the score -0.25 and
    rejects 1.75 with the score 0.25.

    Regression: Facet offsets must retain generators and shift scores correctly.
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
    """Check that vertex reference points change only the facet points of the inward hull.

    Parameters
    ----------
    points : list of list of float
        Hull generators: a triangle with two interior points, or a tetrahedron with one.
    queries : list of list of float
        One query inside and one query outside the hull.
    measure : float
        Hull area (``0.195``) or volume (``1/6``).

    Returns
    -------
    None
        No value.

    Notes
    -----
    Both choices name a point on the same facet plane. The normals come from the facet edges,
    so they are bitwise equal, and the indices and the measure come from the same hull. A
    vertex reference is the first indexed vertex of its facet. The offsets place each plane at
    the outermost input point, so they stay at the rounding level and keep every input point
    inside with zero tolerance. Some offsets are negative zero, so the test compares
    ``>= 0.0``.

    Regression: the keyword is ignored, the normals are reoriented, or the offsets refer to
    another point than the reference point.
    """
    samples = np.asarray(points)
    center_points, center_normals, center_indices, center_measure, _ = (
        find_convex_hull_facet_normal_inside(samples)
    )
    vertex_points, vertex_normals, vertex_indices, vertex_measure, offsets = (
        find_convex_hull_facet_normal_inside(samples, face_point_preference="vertex")
    )
    assert_array_equal(vertex_points, samples[vertex_indices[:, 0]])
    assert_array_equal(vertex_normals, center_normals)
    assert_array_equal(vertex_indices, center_indices)
    assert vertex_measure == center_measure
    assert_allclose(vertex_measure, measure, rtol=1e-12)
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
    """Check that an unknown reference-point choice raises before the hull is built.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The three points lie on one line, so the hull construction would raise because their
    affine rank is 1. The reported error names ``face_point_preference`` instead, so the
    choice is checked first.

    Regression: an invalid choice reaches the hull construction.
    """
    collinear = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
    with pytest.raises(ValueError, match="face_point_preference"):
        find_convex_hull_facet_normal_inside(collinear, face_point_preference="edge")  # type: ignore[arg-type]


def test_variant_score_policy_ranks_facet_deficits_without_changing_labels() -> None:
    """Check variant score policy ranks facet deficits without changing labels.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The interval [0, 1] gives 0.25 the facet margins 0.25 and 0.75, and 1.5 the violation 0.5.

    The default variant score is the negative geometric mean -sqrt(0.25 * 0.75) = -0.4330 and the
    violation norm 0.5. The worst-case scorer gives -0.25 and 0.5.

    Regression: Variant score policies must change ranking without changing facet labels.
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
    """Check facet membership is translation invariant in local units.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The exterior offset 2**-11 is representable next to the origin 1e12.

    Regression: Large coordinate origins must not hide a representable exterior offset.
    """
    for origin in (0.0, 1e12):
        labels, _ = is_in_convex_hull_with_facet_normal(
            [[origin], [origin + 1]],
            [[1], [-1]],
            [[origin], [origin + 0.5], [origin + 1 + 2**-11]],
        )
        assert_array_equal(labels, [True, True, False])


def test_facet_membership_does_not_depend_on_array_memory_layout() -> None:
    """Check row-major and column-major copies of the same data give the same facet results.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The query lies within rounding distance of 17 facets in 16 coordinates. Its automatic
    allowance sums 16 products. A NumPy sum adds contiguous values pairwise but strided values
    one after another, and here the two sums give allowances that differ by a factor of two.
    The facet code must fix one summation order, so the label and the score are properties of
    the values, not of the memory layout.

    Regression: A column-major input layout must not move a boundary query outside the hull.
    """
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
    """Check explicit facet tolerance does not need the automatic allowance.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Facet references 2e308 apart give an infinite reference range.

    Both facets have the normal [0, 1], so the projections of [0, 1] and [0, -1] are 1 and -1. The
    tolerance 0.1 gives the deficits -1.1 and 0.9. The automatic allowance multiplies the zero
    normal component by the infinite range and gives NaN, so an omitted tolerance raises.

    Regression: An explicit facet tolerance must avoid unnecessary automatic-allowance failure.
    """
    references = [[-1e308, 0.0], [1e308, 0.0]]
    normals = [[0.0, 1.0], [0.0, 1.0]]
    queries = [[0.0, 1.0], [0.0, -1.0]]
    inside, score = is_in_convex_hull_with_facet_normal(references, normals, queries, tolerance=0.1)
    assert_array_equal(inside, [True, False])
    assert_allclose(score, [-1.1, 0.9], atol=1e-12)
    with pytest.raises(ValueError, match="allowance"):
        is_in_convex_hull_with_facet_normal(references, normals, queries, tolerance=None)


# Square [0, 1]^2: facet reference points and inward normals of its four edges.
_SQUARE_FACET_POINTS = [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]
_SQUARE_INWARD_NORMALS = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]


def test_coordinate_range_sets_the_automatic_facet_tolerance() -> None:
    """Check that a supplied coordinate range replaces the facet range in the automatic tolerance.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The interval facets ``[0]`` and ``[1e-3]`` have the reference range ``1e-3``. The query
    ``-1e-15`` lies ``1e-15`` outside the lower facet. With the range ``1`` the allowance is
    ``10 * spacing(1)``, about ``2.2e-15``, so the query is inside. With the range ``1e-3``, or
    without a range, the allowance is ``10 * spacing(1e-3)``, about ``2e-18``, so the query is
    outside with the deficit ``1e-15 - 10 * spacing(1e-3)``. A distant query in the same call
    does not enlarge the tolerance of the query ``2`` against the interval ``[0, 1]``.

    Regression: The allowance ignores the supplied hull range.
    """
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
    """Check that labels and scores of facet membership are the same for every batch size.

    Parameters
    ----------
    variant_score_policy : DeficitScoringPolicy | None
        ``None`` for the largest-deficit score, or the worst-case variant score.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Each deficit is the fixed-order projection of its own query row and facet, and both scores
    use only the deficits of their own row. Batches of one row, of two rows, and of all rows must
    therefore give equal labels and bitwise equal scores.

    Regression: Batching changes labels or scores.
    """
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
    """Check that a custom variant scorer receives row batches no larger than the batch size.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The five queries lie inside the unit square, so every row reaches the custom scorer of the
    inside rows. Batches of two rows give the scorer 2, 2, and 1 rows. The scorer returns the
    largest deficit of each row, so the scores equal those of one unbatched call.

    Regression: Callbacks receive more rows than the bound, or scores depend on the batch.
    """
    calls: list[int] = []

    def largest_deficit(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Record the row count of one call and return the largest deficit of each row.

        Parameters
        ----------
        deficits : numpy.ndarray
            Deficits of the inside rows of one batch, one column per facet.
        weights : numpy.ndarray
            One weight per facet; unused.

        Returns
        -------
        numpy.ndarray
            Largest deficit of each row.
        """
        del weights
        calls.append(deficits.shape[0])
        return np.asarray(np.max(deficits, axis=1))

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
    """Check that facet membership rejects inputs that define no half-space or ignore an option.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A zero normal row defines no half-space, and an empty facet list defines no hull. A
    coordinate range applies only to the automatic tolerance, so it cannot be combined with an
    explicit tolerance. A batch size is a positive integer count.

    Regression: Inputs without a half-space accepted, or an option silently ignored.
    """
    with pytest.raises(ValueError, match="nonzero entry"):
        is_in_convex_hull_with_facet_normal([[0.0, 0.0]], [[0.0, 0.0]], [[1.0, 1.0]])
    with pytest.raises(ValueError, match="at least one facet"):
        is_in_convex_hull_with_facet_normal(np.empty((0, 2)), np.empty((0, 2)), [[1.0, 1.0]])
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
    """Check vertex reference points and unit facet normals.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Vertex preference chooses the first vertex of each facet. Normal normalization must give
    Euclidean length one.

    Regression: Facet reference selection must retain the requested vertex and unit normals.
    """
    vertices = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    facets = np.array([[0, 1], [1, 2]])
    references, normals = find_facet_reference_point_normal(
        vertices, facets, face_point_preference="vertex"
    )
    assert_allclose(references, [[0.0, 0.0], [1.0, 0.0]], atol=1e-12)
    assert_allclose(np.linalg.norm(normals, axis=1), 1.0)


@pytest.mark.parametrize("invalid", [[[0.9, 1.9]], [[False, True]], [[0j, 1j]], [[0, np.inf]]])
def test_facet_indices_reject_raw_noninteger_data(invalid: ArrayLike) -> None:
    """Check facet indices reject raw noninteger data.

    Parameters
    ----------
    invalid : ArrayLike
        Controlled invalid raw data passed to the validator named by the test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Casting these values to integers could select different vertices and silently change the
    geometry.

    Regression: Facet indices must reject fractional, Boolean, complex, and infinite raw values.
    """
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
    """Check that the affine rank counts the independent offsets or reports them unavailable.

    Parameters
    ----------
    points : ArrayLike
        Point matrix with one point per row.
    expected : int | None
        Number of independent directions that the points span, or ``None`` when the offsets
        or the singular values exceed the float64 range.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The offsets from the first point span the affine subspace of the points: a line through
    collinear points, a plane through four coplanar corners, and the whole space for a
    tetrahedron. The length ``2e308`` of ``[-1e308, 1e308]`` overflows. The ten rows
    ``(8e307, 0)`` have finite offsets, but the first singular value ``sqrt(10) * 8e307`` exceeds
    the float64 range, so a computed rank would be too low.

    Regression: A rank that ignores overflow, or that counts rounding-level directions.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert compute_affine_rank(points) == expected


def test_convex_hull_reports_overflowing_offsets_as_a_range_error() -> None:
    """Check that a hull of points with overflowing offsets raises a range error.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The offset ``1e308 - (-1e308)`` exceeds the float64 range, so the affine rank of these
    points is unavailable. They span the plane, so a rank error would misstate the cause.

    Regression: An overflow reported as a rank deficiency.
    """
    with pytest.raises(ValueError, match="float64 range"):
        convex_hull([[-1e308, 0.0], [1e308, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="affine rank is 1"):
        convex_hull([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])


def test_geometry_value_records_compare_exact_array_values() -> None:
    """Check geometry value records compare exact array values.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Independent ellipsoids with the same fields and independent line hulls compare equal. A changed
    center makes ellipsoids unequal.

    Regression: Geometry records must compare numerical values rather than array identity.
    """
    assert Ellipsoid(np.zeros(2), np.ones(2), np.eye(2)) == Ellipsoid(
        np.zeros(2), np.ones(2), np.eye(2)
    )
    assert Ellipsoid(np.zeros(2), np.ones(2), np.eye(2)) != Ellipsoid(
        np.array([0.0, 1.0]), np.ones(2), np.eye(2)
    )
    assert convex_hull([[0.0], [1.0]]) == convex_hull([[0.0], [1.0]])


def test_ellipse_and_circle_radii_follow_their_semi_axes() -> None:
    """Check ellipse and circle radii follow their semi axes.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Squared normalized radii are (x/a)**2 + (y/b)**2 for an axis-aligned ellipse.

    Regression: Ellipse and circle queries must normalize offsets by their respective semi-axes.
    """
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
    """Check rotated ellipse swaps its world axes.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A quarter turn maps the semi-axis 2 to the world y direction.

    Regression: Ellipse rotation must move the long axis into the correct world direction.
    """
    ellipse = ellipse_2d([1.0, 2.0], [2.0, 1.0], np.pi / 2)
    assert_allclose(ellipse.normalized_radius_squared([[1.0, 4.0], [2.0, 2.0]]), [1.0, 1.0])


def test_valid_rotation_matrix_keeps_boundary_and_interior_geometry() -> None:
    """Check valid rotation matrix keeps boundary and interior geometry.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The quarter-turn matrix maps the length-two local axis to the world y direction.

    The point (1, 4.2) has normalized radius 1.1, so its score is 1.1**2 - 1 = 0.21.

    Regression: Orthonormal rotations must preserve signed boundary and interior classification.
    """
    ellipsoid = Ellipsoid(np.array([1.0, 2.0]), np.array([2.0, 1.0]), [[0, -1], [1, 0]])
    inside, score = ellipsoid.classify([[1, 4], [1, 3.999998], [1, 4.2]])
    assert_array_equal(inside, [True, True, False])
    assert_allclose(score[[0, 2]], [0, 0.21], atol=1e-12)
    assert score[1] < 0


def test_rotated_ellipsoid_preserves_independent_world_boundaries() -> None:
    """Check rotated ellipsoid preserves independent world boundaries.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A right-angle rotation swaps the unequal world axes 2 and 3.

    Regression: Rotated ellipsoids must retain world boundaries and quadratic forms.
    """
    geometry = ellipsoid_3d([1.0, 2.0, 3.0], [2.0, 3.0, 4.0], 0, 0, np.pi / 2)
    inside, score = geometry.classify([[1, 2, 3], [1, 4, 3], [1, 6, 3]])
    assert_array_equal(inside, [True, True, False])
    assert_allclose(score, [-1.0, 0.0, 3.0], atol=1e-12)
    assert geometry.dimension == 3
    assert_allclose(geometry.quadratic_form, np.diag([1 / 9, 1 / 4, 1 / 16]), atol=1e-12)


def test_ellipsoid_and_sphere_default_to_zero_rotation() -> None:
    """Check ellipsoid and sphere default to zero rotation.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    With omitted angles, the semi-axis endpoint (3, 2, 3) has normalized radius one.

    Regression: Omitted rotation angles must leave sphere and ellipsoid axes unchanged.
    """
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
    """Check ellipsoid radius is invariant under uniform scale.

    Parameters
    ----------
    scale : float
        Positive geometric or numerical scale for the stated invariance case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Coordinates scaled with their semi-axes retain radii squared [0, 1, 4] and scores [-1, 0, 3].

    Regression: Uniform geometric scaling must not change normalized radii or classification.
    """
    shape = Ellipsoid(np.zeros(2), np.full(2, scale), np.eye(2))
    samples = np.array([[0, 0], [scale, 0], [2 * scale, 0]])
    assert_allclose(shape.normalized_radius_squared(samples), [0, 1, 4], atol=1e-14)
    labels, scores = shape.classify(samples)
    assert_array_equal(labels, [True, True, False])
    assert_allclose(scores, [-1, 0, 3], atol=1e-14)


def test_rotated_anisotropic_ellipsoid_uses_local_principal_axes() -> None:
    """Check rotated anisotropic ellipsoid uses local principal axes.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The rotation maps (6e4, 8e4) to the local point (1e5, 0), on the 1e5 semi-axis.

    Regression: Anisotropic ellipsoid radii must use inverse-rotated local principal axes.
    """
    rotation = np.array([[0.6, -0.8], [0.8, 0.6]])
    shape = Ellipsoid(np.zeros(2), np.array([1e5, 2e5]), rotation)
    assert_allclose(shape.normalized_radius_squared([[6e4, 8e4]]), [1], rtol=1e-14)


@pytest.mark.parametrize(
    "rotation",
    [np.ones((2, 2)), np.diag([1.000004, 1]), [[1, 1e-6], [0, 1]]],
    ids=["singular", "scaled", "sheared"],
)
def test_ellipsoid_rejects_a_rotation_that_is_not_orthonormal(
    rotation: np.ndarray | list[list[float]],
) -> None:
    """Check ellipsoid rejects a rotation that is not orthonormal.

    Parameters
    ----------
    rotation : numpy.ndarray | list[list[float]]
        Controlled singular, scaled, or sheared matrix that is not orthonormal.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Singular, scaled, and sheared matrices do not satisfy rotation orthonormality and cannot
    preserve normalized distances.

    Regression: Nonorthonormal rotation inputs must fail before distorting ellipsoid geometry.
    """
    with pytest.raises(ValueError, match="orthonormal"):
        Ellipsoid(np.zeros(2), np.ones(2), rotation)


def test_ellipsoid_validation_rejects_invalid_semi_axes_query_width_and_tolerance() -> None:
    """Check ellipsoid validation rejects invalid semi axes query width and tolerance.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Valid semi-axes are positive, sample width equals geometric dimension, and tolerance is
    nonnegative.

    Regression: Ellipsoid validation must keep axis, query-width, and tolerance checks.
    """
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
    """Check geometry factories reject a sample matrix and parameter vector.

    Parameters
    ----------
    factory : Callable[..., Ellipsoid]
        Ellipse, circle, ellipsoid, or sphere construction function under test.
    center : numpy.ndarray
        Invalid sample matrix passed where a single center vector is required.
    size : list[float]
        Malformed radius or semi-axis vector for the selected geometry factory.
    token : str
        Expected regular-expression fragment in the parameter's error message.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A center is one point, not a batch. Each factory requires its own scalar radius or fixed-length
    semi-axis vector.

    Regression: Geometry factories must reject sample matrices and malformed size vectors.
    """
    with pytest.raises(ValueError, match=token):
        factory(center, size)


def test_ellipsoid_radius_outside_float64_range_raises_value_error() -> None:
    """Check ellipsoid radius outside float64 range raises value error.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The offset 1e308 - (-1e308) = 2e308 exceeds the float64 maximum of 1.8e308.

    Regression: Unrepresentable ellipsoid radii must identify the failing sample.
    """
    wide = Ellipsoid(np.array([-1e308, 0]), np.full(2, 1e308), np.eye(2))
    with pytest.raises(ValueError, match="radius squared of sample 1"):
        wide.normalized_radius_squared([[0, 0], [1e308, 0]])


def test_quadratic_form_outside_float64_range_raises_value_error() -> None:
    """Check quadratic form outside float64 range raises value error.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The semi-axes 1e200 give inverse squares of 1e-400, which underflow to zero.

    Regression: Quadratic-form underflow must raise rather than return a singular zero matrix.
    """
    with pytest.raises(ValueError, match="quadratic_form"):
        _ = Ellipsoid(np.zeros(2), np.full(2, 1e200), np.eye(2)).quadratic_form


@pytest.mark.parametrize("dimension", [3, 40])
def test_hull_labels_follow_the_exact_facet_side(dimension: int) -> None:
    """Queries on the inward side of a facet in exact arithmetic are inside, in every batch.

    Parameters
    ----------
    dimension : int
        Number of coordinates: 3, or 40 for a projection with many roundings.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Each query is moved onto the plane of the first facet by solving for its coordinate with
    the largest normal entry. Exact rational arithmetic gives the true projection
    ``(q - p) @ n``. A query whose true projection is at least zero lies on the inward side of
    that facet, so the automatic tolerance of ``max(10, d + 2)`` spacings must keep it inside.
    The scores of three facets must also be equal for a query alone, in a strided subset, and in
    the full batch.

    Regression: Prevent a facet tolerance that is too small for many coordinates, and a
    summation order that depends on the other queries of a call.
    """
    from fractions import Fraction

    rng = np.random.default_rng(100 + dimension)
    references = rng.uniform(-0.5, 0.5, (3, dimension))
    normals = rng.normal(size=(3, dimension))
    queries = rng.uniform(-1.0, 1.0, (300, dimension))
    pivot = int(np.argmax(np.abs(normals[0])))
    others = np.arange(dimension) != pivot
    queries[:, pivot] = (
        references[0, pivot]
        - ((queries[:, others] - references[0, others]) @ normals[0, others]) / normals[0, pivot]
    )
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
    assert np.all(inside[inward])
    _, full = is_in_convex_hull_with_facet_normal(references, normals, queries)
    _, subset = is_in_convex_hull_with_facet_normal(references, normals, queries[1::3])
    assert_array_equal(subset, full[1::3])
    for index in (0, 7, 151, 299):
        _, alone = is_in_convex_hull_with_facet_normal(
            references, normals, queries[index : index + 1]
        )
        assert alone[0] == full[index]
