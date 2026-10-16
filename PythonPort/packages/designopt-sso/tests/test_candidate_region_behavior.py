"""Test candidate-region geometry, membership, growth, and sampling behavior.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from collections.abc import Mapping

import numpy as np

from designopt.sso import (
    AnalyticalRegion,
    BoundingBoxRegion,
    Box,
    CandidateRegion,
    ComponentLayout,
    ConvexHullRegion,
    CornerCut,
    CornerRemovalRegion,
    PlanarCut,
    PlanarRegion,
    RegionDefinition,
    SamplingControls,
    prune_corner_cuts,
    sample_all_feasible,
    sample_individual_feasible,
    sample_set_hit_and_run,
)


class CandidateRegionGeometryBehaviorTests(unittest.TestCase):
    """Check candidate geometry against analytic membership and measure expectations."""

    def test_ungenerated_regions_enforce_outer_bounds_and_unavailable_measure(self) -> None:
        """Preserve outer-domain membership and unavailable measure signals."""

        bounds = Box(np.zeros(2), np.ones(2))
        points = np.array([[-1.0, -1.0], [0.5, 0.5], [2.0, 2.0]])
        box = BoundingBoxRegion(bounds)
        planar = PlanarRegion(bounds)
        corner = CornerRemovalRegion(bounds)
        hull = ConvexHullRegion(bounds)
        for region in (box, planar, corner, hull):
            classification = region.classify(points)
            np.testing.assert_array_equal(classification.is_inside, np.array([False, True, False]))
            self.assertLessEqual(classification.score[1], 0.0)
            self.assertTrue(np.all(classification.score[[0, 2]] > 0.0))
            self.assertEqual(region.active_design.shape, (0, 2))
        self.assertIsNone(planar.measure)
        self.assertIsNone(corner.measure)

    def test_candidate_bounds_require_positive_width(self) -> None:
        """Reject malformed candidate domains and zero-width intervals."""

        invalid = Box(np.array([0.0, 1.0]), np.array([1.0, 1.0]))
        constructors = (
            BoundingBoxRegion,
            ConvexHullRegion,
            PlanarRegion,
            CornerRemovalRegion,
        )
        for constructor in constructors:
            with (
                self.subTest(constructor=constructor.__name__),
                self.assertRaisesRegex(ValueError, "positive width"),
            ):
                constructor(invalid)

    def test_bounding_box_generation_slack_update_and_growth(self) -> None:
        """Generation encloses the two kept points; slack expands only the sampling proposal.

        The kept corners [0, 0] and [2, 1] define area two. Unit slack permits the full supplied
        proposal domain. Replacement evidence moves the retained upper endpoint to two.
        Growth by one quarter of the five-unit domain adds 1.25 on each side, clipped at minus one.
        """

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
        assert strict.box is not None
        np.testing.assert_allclose(strict.box.as_array(), [[0, 0], [2, 1]])
        np.testing.assert_allclose(strict.sampling_box.as_array(), [[0, 0], [2, 1]])
        np.testing.assert_allclose(relaxed.sampling_box.as_array(), [[-0.5, -1], [2.5, 3]])
        self.assertAlmostEqual(strict.measure, 2.0, delta=1e-12)
        self.assertEqual(strict.definition.is_shape.shape, (6,))  # type: ignore[union-attr]
        replacement = BoundingBoxRegion(Box(np.array([-1.0]), np.array([4.0]))).generated(
            [[0.0], [1.0]]
        )
        replacement = replacement.update_candidate_space([[2.0]], [True])
        replacement = replacement.expanded(0.25)
        assert replacement.box is not None
        np.testing.assert_allclose(replacement.box.as_array(), [[-1.0], [3.25]])

    def test_convex_hull_shape_marks_only_vertices_and_uses_physical_units(self) -> None:
        """Retain interior active designs without calling them shape vertices."""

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
        self.assertAlmostEqual(hull.measure or 0.0, 500.0)
        assert hull.definition is not None
        np.testing.assert_array_equal(hull.definition.is_shape, [True, True, True, False])
        np.testing.assert_array_equal(
            hull.classify([[12, 120], [18, 180], [20, 100]]).is_inside,
            [True, False, True],
        )

    def test_convex_hull_classification_is_translation_and_scale_invariant(self) -> None:
        """Use local facet projections for every public hull configuration."""

        vertices = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        queries = np.array([[0.5, 0.5], [1.5, 0.5], [1.0, 1.0], [-0.25, 0.5]])
        expected = np.array([True, False, True, False])
        angle = 0.37
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        transformations = (
            (1.0, np.eye(2), np.zeros(2)),
            (3.0, rotation, np.array([1e12, -1e12])),
            (8.0, np.eye(2), np.array([1e15, -1e15])),
            (1e-15, np.eye(2), np.zeros(2)),
        )

        for scale, transform, translation in transformations:
            transformed_vertices = scale * (vertices @ transform.T) + translation
            transformed_queries = scale * (queries @ transform.T) + translation
            bounds = Box(
                np.min(transformed_vertices, axis=0) - scale,
                np.max(transformed_vertices, axis=0) + scale,
            )
            for normalize_variables in (False, True):
                for ordered_vertices in (transformed_vertices, transformed_vertices[::-1]):
                    with self.subTest(
                        scale=scale,
                        normalize_variables=normalize_variables,
                        reversed_vertices=ordered_vertices is not transformed_vertices,
                    ):
                        region = ConvexHullRegion.fit(
                            bounds,
                            ordered_vertices,
                            np.ones(ordered_vertices.shape[0], dtype=bool),
                            normalize_variables=normalize_variables,
                        )
                        classification = region.classify(transformed_queries)
                        np.testing.assert_array_equal(classification.is_inside, expected)
                        self.assertLess(classification.score[0], 0.0)
                        self.assertGreater(classification.score[1], 0.0)

    def test_planar_generation_growth_update_measure_and_shape(self) -> None:
        """Track a planar half-interval through growth and an added lower cut.

        The first cut retains [-2, 0], with length two. Ten-percent domain growth moves its boundary
        by 0.4, giving length 2.4. Adding the opposite cut retains [0, 0.4], with length 0.4.
        Membership, proposal bounds, and refreshed shape evidence must describe that same region.
        """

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
        self.assertAlmostEqual(region.measure, 2.0, delta=1e-12)
        region = region.expanded(0.1)
        np.testing.assert_allclose(region.cuts[0].anchor, [0.4])
        np.testing.assert_allclose(region.sampling_box.as_array(), [[-2.0], [0.4]])
        self.assertAlmostEqual(region.measure, 2.4, delta=1e-12)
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
        self.assertAlmostEqual(region.measure, 0.4, delta=1e-12)
        assert region.definition is not None
        self.assertEqual(region.definition.is_shape.shape, region.definition.is_inside.shape)

    def test_planar_controls_normalize_validate_and_prune(self) -> None:
        """Exercise logical coercion, negative rounding digits, and update cadence."""

        region = PlanarRegion(
            Box(np.zeros(2), np.ones(2)),
            normalize_growth_direction=0,  # type: ignore[arg-type]
            check_redundant_trimming_growth=1,  # type: ignore[arg-type]
            check_redundant_trimming_update=1,  # type: ignore[arg-type]
            check_duplicate_points_growth=0,  # type: ignore[arg-type]
            check_duplicate_points_update=1,  # type: ignore[arg-type]
            perform_detailed_redundancy_check=0,  # type: ignore[arg-type]
            compute_variant_score=1,  # type: ignore[arg-type]
            redundancy_digit_rounding_tolerance=-2,
        )
        self.assertFalse(region.normalize_growth_direction)
        self.assertTrue(region.check_redundant_trimming_growth)
        self.assertEqual(region.redundancy_digit_rounding_tolerance, -2)
        samples = np.array([[0, 0], [0, 1], [0.5, 0], [0.5, 1], [1, 1]], dtype=float)
        weak = PlanarCut(np.array([0.8, 0.5]), np.array([-1.0, 0.0]), np.ones(2))
        strong = PlanarCut(np.array([0.6, 0.5]), np.array([-1.0, 0.0]), np.ones(2))
        region = region.generated(samples, (weak,)).updated(
            (strong,),
            RegionDefinition(samples, np.ones(samples.shape[0], dtype=bool)),
        )
        self.assertEqual(len(region.cuts), 1)
        np.testing.assert_allclose(region.cuts[0].anchor, [0.6, 0.5])
        for name, value in (
            ("check_redundancy_cadence", 0),
            ("measure_estimation_factor", -1),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                PlanarRegion(Box(np.zeros(1), np.ones(1)), **{name: value})

    def test_planar_variant_score_and_convex_hull_slice(self) -> None:
        """Match multi-plane scoring and full/fixed-variable hull reconstruction."""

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
        self.assertFalse(result.is_inside[0])
        self.assertAlmostEqual(result.score[0], np.sqrt(0.08))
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
        self.assertGreater(index.size, 0)
        self.assertAlmostEqual(measure or 0.0, 0.75)
        slice_points, slice_index, slice_measure = clipped.convex_hull(
            fixed_variables=[np.nan, 0.5]
        )
        np.testing.assert_allclose(slice_points.ravel(), [0.0, 0.75])
        self.assertGreater(slice_index.size, 0)
        self.assertAlmostEqual(slice_measure or 0.0, 0.75)
        with self.assertRaisesRegex(ValueError, "one value per design variable"):
            clipped.convex_hull(fixed_variables=[np.nan, 0.5, 0.75])

    def test_planar_convex_hull_with_many_cuts_matches_cut_cube_corner(self) -> None:
        """Reconstruct the cube corner x + y + z >= 2 among many weaker parallel cuts."""

        bounds = Box(np.zeros(3), np.ones(3))
        corner = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0], [1, 1, 1]], dtype=float)
        cuts = tuple(
            PlanarCut(np.full(3, level / 3), np.ones(3), np.ones(3))
            for level in np.linspace(1.0, 2.0, 40)
        )
        region = PlanarRegion(bounds).generated(corner, cuts)
        points, _, measure = region.convex_hull()
        # The tetrahedron with these four vertices has volume 1/6.
        np.testing.assert_allclose(points[np.lexsort(points.T[::-1])], corner, atol=1e-12)
        self.assertAlmostEqual(measure or 0.0, 1.0 / 6.0, places=12)

    def test_corner_generation_vectorization_variant_update_and_growth(self) -> None:
        """Scalar and vectorized calculations remove the same lower-left corner geometry.

        Both false direction flags remove points below the anchor on every coordinate.
        A larger lower-left removal makes the earlier smaller corner redundant after update.
        Diagonal growth moves the anchor toward the removed corner.
        Its displacement on each axis is 0.1 divided by square root two.
        """

        bounds = Box(np.zeros(2), np.ones(2))
        samples = np.array(
            [[0, 0], [0, 1], [1, 0], [1, 1], [0.4, 0.4], [0.6, 0.2]],
            dtype=float,
        )
        cuts = (
            CornerCut(np.array([0.4, 0.4]), np.array([False, False])),
            CornerCut(np.array([0.6, 0.2]), np.array([False, False])),
        )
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
        self.assertFalse(result.is_inside[0])
        self.assertAlmostEqual(result.score[0], np.sqrt(0.1))
        region = CornerRemovalRegion(
            bounds,
            perform_detailed_redundancy_check=False,
        ).generated(samples, (cuts[0],))
        region = region.updated(
            (CornerCut(np.array([0.6, 0.6]), np.array([False, False])),),
            RegionDefinition(samples, np.ones(samples.shape[0], dtype=bool)),
        )
        self.assertEqual(len(region.cuts), 1)
        np.testing.assert_allclose(region.cuts[0].anchor, [0.6, 0.6])
        diagonal = CornerRemovalRegion(
            bounds,
            growth_direction_type="diagonal",
        ).generated(samples, (CornerCut(np.array([0.4, 0.4]), np.array([False, False])),))
        grown = diagonal.expanded(0.1)
        np.testing.assert_allclose(
            grown.cuts[0].anchor,
            np.array([0.4, 0.4]) - 0.1 / np.sqrt(2),
        )

    def test_region_updates_keep_prior_coordinate_extrema_and_all_new_evidence(self) -> None:
        """Without cuts, every row is inside, so all-row and inside-row extrema coincide.

        The first four earlier rows hold the coordinate minima and maxima 0.1 and 0.9.
        The rows (0.4, 0.5) and (0.6, 0.5) bound no coordinate, so an update drops them.
        """

        bounds = Box(np.zeros(2), np.ones(2))
        earlier = np.array([[0.1, 0.5], [0.9, 0.5], [0.5, 0.1], [0.5, 0.9], [0.4, 0.5], [0.6, 0.5]])
        new = np.array([[0.3, 0.3], [0.7, 0.7]])
        for region in (CornerRemovalRegion(bounds), PlanarRegion(bounds)):
            updated = region.generated(earlier).update_candidate_space(new)
            assert updated.definition is not None
            retained = {tuple(row) for row in updated.definition.samples}
            self.assertLessEqual({tuple(row) for row in earlier[:4]}, retained)
            self.assertLessEqual({tuple(row) for row in new}, retained)
            self.assertFalse({tuple(row) for row in earlier[4:]} & retained)

    def test_corner_growth_keeps_prior_coordinate_extrema_and_moved_copies(self) -> None:
        """Growth by 0.1 moves each row 0.1 away from and toward the centroid (0.5, 0.5).

        The interior rows (0.4, 0.5) and (0.6, 0.5) are replaced by their moved copies
        (0.3, 0.5), (0.5, 0.5), and (0.7, 0.5). The four extreme rows stay.
        """

        bounds = Box(np.zeros(2), np.ones(2))
        earlier = np.array([[0.1, 0.5], [0.9, 0.5], [0.5, 0.1], [0.5, 0.9], [0.4, 0.5], [0.6, 0.5]])
        grown = CornerRemovalRegion(bounds).generated(earlier).expanded(0.1)
        assert grown.definition is not None
        samples = grown.definition.samples
        for row in earlier[:4]:
            self.assertTrue(np.any(np.all(samples == row, axis=1)))
        for row in ([0.3, 0.5], [0.5, 0.5], [0.7, 0.5]):
            self.assertTrue(np.any(np.all(np.isclose(samples, row, atol=1e-12), axis=1)))
        for row in earlier[4:]:
            self.assertFalse(np.any(np.all(np.isclose(samples, row, atol=1e-12), axis=1)))

    def test_corner_shape_flag_and_measure_do_not_touch_global_rng(self) -> None:
        """Honor anchor-shape policy and isolate stochastic measure estimation."""

        samples = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [0.4, 0.4]], dtype=float)
        cut = CornerCut(np.array([0.4, 0.4]), np.array([False, False]))
        included = CornerRemovalRegion(
            Box(np.zeros(2), np.ones(2)),
            include_anchors_in_shape_definition=True,
            measure_estimation_factor=2,
        ).generated(samples, (cut,))
        excluded = CornerRemovalRegion(
            Box(np.zeros(2), np.ones(2)),
            include_anchors_in_shape_definition=False,
        ).generated(samples, (cut,))
        assert included.definition is not None and excluded.definition is not None
        anchor_index = 4
        self.assertTrue(included.definition.is_shape[anchor_index])
        self.assertFalse(excluded.definition.is_shape[anchor_index])
        state_before = np.random.get_state()
        self.addCleanup(np.random.set_state, state_before)
        self.assertGreater(included.measure or 0.0, 0.0)
        state_after = np.random.get_state()
        self.assertEqual(state_before[0], state_after[0])
        np.testing.assert_array_equal(state_before[1], state_after[1])
        self.assertEqual(state_before[2:], state_after[2:])

    def test_analytical_region_supports_queries_but_rejects_mutation(self) -> None:
        """Expose the minimal required interface while keeping test-only limits explicit."""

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
        self.assertIsInstance(region, CandidateRegion)
        assert region.definition is not None
        np.testing.assert_allclose(
            region.definition.samples, [[0.25], [0.75]], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_array_equal(region.definition.is_inside, [True, False])
        np.testing.assert_array_equal(region.definition.is_shape, [True, True])
        for values in (
            region.definition.samples,
            region.definition.is_inside,
            region.definition.is_shape,
        ):
            self.assertFalse(values.flags.writeable)
            with self.assertRaises(ValueError):
                values.flat[0] = 0
        np.testing.assert_array_equal(
            region.classify([[0.25], [0.75], [1.25]]).is_inside,
            [True, False, False],
        )
        self.assertIsNone(region.measure)
        with self.assertRaisesRegex(NotImplementedError, "does not support updates"):
            region.update_candidate_space([[0.5]], [True])
        with self.assertRaisesRegex(NotImplementedError, "does not support expansion"):
            region.expanded(0.1)


class CandidateSamplingBehaviorTests(unittest.TestCase):
    """Check candidate sampling input and result rules, including scoped method options."""

    def test_all_and_individual_sampler_options_are_forwarded(self) -> None:
        """Forward one read-only-style option mapping at every sampling call."""

        calls: list[tuple[int, int, float]] = []

        def fixed_sampler(
            box: Box,
            number_samples: int,
            rng: np.random.Generator,
            **options: object,
        ) -> np.ndarray:
            del rng
            value = float(options["value"])
            calls.append((box.dimension, number_samples, value))
            return np.full((number_samples, box.dimension), value)

        regions = (
            BoundingBoxRegion(Box(np.zeros(1), np.ones(1))),
            BoundingBoxRegion(Box(np.zeros(1), np.ones(1))),
        )
        layout = ComponentLayout((np.array([0]), np.array([1])), 2)
        options: Mapping[str, object] = {"value": 0.25}
        all_result = sample_all_feasible(
            regions,
            layout,
            3,
            np.random.default_rng(1),
            sampler=fixed_sampler,
            sampling_method_options=options,
        )
        individual = sample_individual_feasible(
            regions,
            layout,
            3,
            np.random.default_rng(2),
            sampler=fixed_sampler,
            sampling_method_options=options,
        )
        np.testing.assert_allclose(all_result.samples, 0.25)
        np.testing.assert_allclose(individual.samples, 0.25)
        self.assertTrue(calls)
        np.testing.assert_allclose([value for _, _, value in calls], 0.25, atol=1e-12)

    def test_hit_and_run_direction_options_are_forwarded_and_reproducible(self) -> None:
        """Pass scoped options to the direction sampler; a repeated seed repeats the walk."""

        option_values: list[float] = []

        def directions(
            box: Box,
            number_samples: int,
            rng: np.random.Generator,
            **options: object,
        ) -> np.ndarray:
            del box, rng
            value = float(options["direction"])
            option_values.append(value)
            return np.full((number_samples, 1), value)

        region = BoundingBoxRegion(Box(np.zeros(1), np.ones(1))).generated([[0.2], [0.8]])
        layout = ComponentLayout((np.array([0]),), 1)
        first = sample_set_hit_and_run(
            (region,),
            layout,
            3,
            np.random.default_rng(17),
            number_candidate_samples=6,
            sampler=directions,
            sampling_method_options={"direction": 1.0},
        )
        second = sample_set_hit_and_run(
            (region,),
            layout,
            3,
            np.random.default_rng(17),
            number_candidate_samples=6,
            sampler=directions,
            sampling_method_options={"direction": 1.0},
        )
        np.testing.assert_allclose(first.samples, second.samples, rtol=0.0, atol=1e-15)
        self.assertTrue(option_values)
        np.testing.assert_allclose(option_values, 1.0, atol=1e-12)

    def test_hit_and_run_honors_padding_caps_and_rejects_a_proposal_cap(self) -> None:
        """Hit-and-run returns no padding, and its walk budgets replace a proposal cap."""

        region = BoundingBoxRegion(Box(np.zeros(1), np.ones(1))).generated([[0.2], [0.8]])
        layout = ComponentLayout((np.array([0]),), 1)
        sampled = sample_set_hit_and_run(
            (region,),
            layout,
            2,
            np.random.default_rng(3),
            controls=SamplingControls(maximum_padding=0),
            number_candidate_samples=4,
        )
        self.assertEqual(sampled.samples.shape, (2, 1))
        self.assertEqual(sampled.padding_samples.shape, (0, 1))
        with self.assertRaisesRegex(ValueError, "maximum_evaluations"):
            sample_set_hit_and_run(
                (region,),
                layout,
                2,
                np.random.default_rng(3),
                controls=SamplingControls(maximum_evaluations=100),
            )


class RemovedSpellingTests(unittest.TestCase):
    """Check that each region and sampler concept accepts one spelling."""

    def test_removed_region_methods_raise_attribute_error(self) -> None:
        """``generated`` and ``convex_hull`` are the only names for regeneration and hulls."""

        bounds = Box(np.zeros(1), np.ones(1))
        for region in (
            BoundingBoxRegion(bounds),
            ConvexHullRegion(bounds),
            CornerRemovalRegion(bounds),
            PlanarRegion(bounds),
        ):
            with (
                self.subTest(region=type(region).__name__),
                self.assertRaisesRegex(AttributeError, "generate_candidate_space"),
            ):
                region.generate_candidate_space([[0.5]])  # type: ignore[attr-defined]
        with self.assertRaisesRegex(AttributeError, "get_convex_hull"):
            PlanarRegion(bounds).get_convex_hull()  # type: ignore[attr-defined]

    def test_removed_and_inactive_parameters_raise_type_error(self) -> None:
        """Inactive redundancy controls and duplicate hit-and-run names are not parameters."""

        bounds = Box(np.zeros(1), np.ones(1))
        region = BoundingBoxRegion(bounds).generated([[0.2], [0.8]])
        layout = ComponentLayout((np.array([0]),), 1)

        def walk(**options: object) -> object:
            """Run a one-sample walk with one extra keyword."""
            return sample_set_hit_and_run(
                (region,),
                layout,
                1,
                np.random.default_rng(1),
                **options,  # type: ignore[arg-type]
            )

        calls = (
            ("redundancy_batch_size", lambda: PlanarRegion(bounds, redundancy_batch_size=8)),  # type: ignore[call-arg]
            (
                "use_only_other_anchors_in_redundancy_check",
                lambda: PlanarRegion(bounds, use_only_other_anchors_in_redundancy_check=True),  # type: ignore[call-arg]
            ),
            (
                "use_only_other_anchors_in_redundancy_check",
                lambda: CornerRemovalRegion(
                    bounds, use_only_other_anchors_in_redundancy_check=True
                ),  # type: ignore[call-arg]
            ),
            (
                "redundancy_tolerance",
                lambda: CornerRemovalRegion(bounds).updated((), redundancy_tolerance=1e-10),  # type: ignore[call-arg]
            ),
            ("tolerance", lambda: prune_corner_cuts((), tolerance=1e-10)),  # type: ignore[call-arg]
            ("number_chains", lambda: walk(number_chains=2)),
            ("direction_sampler", lambda: walk(direction_sampler=None)),
            ("direction_sampler_options", lambda: walk(direction_sampler_options={})),
            ("region_limit_line_search_options", lambda: walk(region_limit_line_search_options=4)),
        )
        for name, call in calls:
            with self.subTest(name=name), self.assertRaisesRegex(TypeError, name):
                call()


if __name__ == "__main__":
    unittest.main()
