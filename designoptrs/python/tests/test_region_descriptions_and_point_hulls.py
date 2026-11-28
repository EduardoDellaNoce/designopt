"""Protect region geometry descriptions, planar slice hulls, and the convex hulls of plain point matrices."""

from __future__ import annotations

import unittest

import numpy as np

from designoptrs import (
    CandidateRegion, DesignBox, compute_convex_hull, describe_geometry, find_convex_hull_facet_normal_inside,
    find_facet_reference_point_normal, is_in_convex_hull_linear_programming, is_in_convex_hull_with_facet_normal,
)
from designoptrs.contracts import FloatArray


def lower_left_triangle() -> CandidateRegion:
    """Return the planar region x + y <= 1 of the unit square, with the square as its explicit envelope."""
    domain = DesignBox([0.0, 0.0], [1.0, 1.0])
    return CandidateRegion.planar(domain, [([1.0, 0.0], [-1.0, -1.0], [1.0, 1.0])], candidate=domain)


class RegionDescriptionBehavior(unittest.TestCase):
    """Check the normalized descriptions and the slice evidence of native regions."""

    def test_descriptions_and_slice_hulls_report_geometry_or_an_explicit_status(self) -> None:
        """Protect describe_geometry and CandidateRegion.convex_hull_evidence.

        A box describes its normalized endpoints, and the triangle its sorted vertices. The triangle has area
        0.5, and its slice at x = 0.5 is a segment of length 0.5 in the free coordinate. A cap on the plane
        choices gives work-limit without arrays, and a box has no slice evidence. Regression: the records lose a
        field, a limit becomes an exception, or a status reads as complete.
        """
        domain = DesignBox([0.0, 0.0], [2.0, 4.0])
        box = CandidateRegion.box_region(domain, DesignBox([0.5, 1.0], [1.5, 3.0]))
        described = describe_geometry(box)
        self.assertEqual(described["kind"], "box")
        self.assertTrue(described["complete"])
        self.assertIsNone(described["status"])
        np.testing.assert_allclose(described["boundary"], [[0.25, 0.25], [0.75, 0.75]])
        np.testing.assert_allclose(described["bounds"], described["boundary"])
        triangle = lower_left_triangle()
        convex = describe_geometry(triangle)
        self.assertEqual(convex["kind"], "convex")
        np.testing.assert_allclose(convex["boundary"], [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]], atol=1e-12)
        limited = describe_geometry(triangle, geometry={"maximum_combinations": 1})
        self.assertFalse(limited["complete"])
        self.assertEqual(limited["status"], "work-limit")
        self.assertIsNone(limited["boundary"])
        evidence = triangle.convex_hull_evidence()
        self.assertTrue(evidence["complete"])
        self.assertEqual(evidence["status"], "complete")
        self.assertAlmostEqual(evidence["measure"] or 0.0, 0.5, places=12)
        vertices = evidence["vertices"]
        assert vertices is not None
        self.assertEqual(vertices.shape, (3, 2))
        segment = triangle.convex_hull_evidence(1e-9, [0.5, np.nan])
        self.assertAlmostEqual(segment["measure"] or 0.0, 0.5, places=12)
        assert segment["vertices"] is not None
        self.assertEqual(segment["vertices"].shape, (2, 1))
        capped = triangle.convex_hull_evidence(maximum_candidates=1)
        self.assertEqual(capped["status"], "work-limit")
        self.assertIsNone(capped["vertices"])
        self.assertIsNone(capped["measure"])
        with self.assertRaisesRegex(ValueError, "planar"):
            box.convex_hull_evidence()


class PointHullBehavior(unittest.TestCase):
    """Check the facets, normals, and both membership tests of a plain point hull."""

    def test_point_hulls_give_facets_normals_and_two_membership_tests(self) -> None:
        """Protect the point-hull functions and the custom variant scorer of the facet test.

        The unit square with its center has four facets and area 1, and the center is no vertex. The inward
        normals point to the center and the offsets are nonnegative. Both membership tests label the center inside
        and an outside point outside; the program test also decides a segment of lower dimension. A custom good
        scorer replaces the inside scores without changing labels, and collinear points are degenerate.
        Regression: a record field is lost, the normals point outward, or a scorer changes a label.
        """
        points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]])
        hull = compute_convex_hull(points)
        self.assertEqual(hull["facet_indices"].shape, (4, 2))
        self.assertNotIn(4, hull["facet_indices"])
        self.assertAlmostEqual(hull["measure"], 1.0, places=12)
        inward = find_convex_hull_facet_normal_inside(points)
        offsets = inward["facet_offsets"]
        self.assertTrue(np.all(offsets >= 0.0))
        to_center = np.array([0.5, 0.5]) - inward["facet_points"]
        self.assertTrue(np.all(np.sum(to_center * inward["inward_normals"], axis=1) > 0.0))
        references = find_facet_reference_point_normal(points, hull["facet_indices"], face_point_preference="vertex")
        np.testing.assert_array_equal(references["reference_points"], points[hull["facet_indices"][:, 0]])
        queries = np.array([[0.5, 0.5], [2.0, 2.0]])
        plain = is_in_convex_hull_with_facet_normal(inward["facet_points"], inward["inward_normals"], queries)
        np.testing.assert_array_equal(plain["is_inside"], [True, False])

        def constant(deficits: FloatArray, weights: FloatArray) -> FloatArray:
            """Score every inside row with the constant -7."""
            del weights
            return np.full(len(deficits), -7.0)

        scored = is_in_convex_hull_with_facet_normal(
            inward["facet_points"], inward["inward_normals"], queries,
            options={"scoring": {"enabled": True}}, variant_good=constant)
        np.testing.assert_array_equal(scored["is_inside"], plain["is_inside"])
        self.assertEqual(scored["score"][0], -7.0)
        program = is_in_convex_hull_linear_programming([[0.0, 0.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.0]])
        np.testing.assert_array_equal(program["is_inside"], [True, False])
        np.testing.assert_array_equal(program["score"], [-1.0, 1.0])
        self.assertEqual(program["linear_programs"], 2)
        with self.assertRaises(RuntimeError) as caught:
            compute_convex_hull([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        self.assertEqual(getattr(caught.exception, "geometry_status", None), "degenerate")

    def test_inward_hull_vertex_references_keep_the_normals_and_the_measure(self) -> None:
        """Protect the face_point_preference keyword of find_convex_hull_facet_normal_inside.

        With "vertex", each facet point is the first indexed vertex of its facet, and the normals, the facet
        indices, and the measure equal those of the default "center". An unknown name raises before any hull
        work, so collinear points (a degenerate hull) still give the name error. Names follow the choice-name
        rule, so "vertices" is unknown while "Vertex" would name "vertex".
        Regression: the keyword is missing or ignored (the binding passes a fixed center), the vertex choice
        changes the normals, or an invalid name reaches the hull construction.
        """
        points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]])
        center = find_convex_hull_facet_normal_inside(points)
        vertex = find_convex_hull_facet_normal_inside(points, face_point_preference="vertex")
        np.testing.assert_array_equal(vertex["facet_points"], points[vertex["facet_indices"][:, 0]])
        self.assertFalse(np.array_equal(vertex["facet_points"], center["facet_points"]))
        np.testing.assert_array_equal(vertex["facet_indices"], center["facet_indices"])
        np.testing.assert_array_equal(vertex["inward_normals"], center["inward_normals"])
        self.assertEqual(vertex["measure"], center["measure"])
        self.assertTrue(np.all(vertex["facet_offsets"] >= 0.0))
        with self.assertRaisesRegex(ValueError, "^face_point_preference must be center or vertex$"):
            find_convex_hull_facet_normal_inside(
                [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], face_point_preference="vertices")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
