"""Check requirement evaluation, mapping composition, geometry, and sampling.

Small controlled test data and mathematical invariants verify output values, labels, and
distance selection.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from designopt.core import (
    CallableMapping,
    FixedVariableMapping,
    RequirementSpace,
    deficit_to_label_score,
    evaluate_samples,
    measure_normalization_factor,
    measure_to_deficit,
    requirement_space_labels,
)
from designopt.core.geometry import (
    Box,
    bounding_boxes,
    convex_hull,
    ellipse_2d,
    find_convex_hull_facet_normal_inside,
    is_in_convex_hull_with_facet_normal,
)
from designopt.core.regions import (
    boundary_samples,
    closest_points_with_different_labels,
    grow_positive_label_region,
    region_limit_line_search,
    select_max_distance,
)
from designopt.core.sampling import (
    HitAndRunOptions,
    full_factorial_sample,
    latin_hypercube_sample,
    point_hit_and_run_sample,
    random_sample,
)


class EvaluationTests(unittest.TestCase):
    """Check requirement deficits, scores, and requirement-space labels."""

    def test_normalization_fallback_sequence(self) -> None:
        """Use limit magnitude, observed range, then absolute mean for a positive scale."""

        measure = np.array([[2.0, 4.0, 2.0], [4.0, 8.0, 2.0]])
        factor = measure_normalization_factor(
            measure,
            [-np.inf, -np.inf, -np.inf],
            [10.0, 0.0, np.inf],
            normalize_with_measure=True,
        )
        # The first upper limit gives 10. The zero second limit falls back to range 8 - 4.
        # The third column has no finite limit or positive range, so its mean gives 2.
        assert_allclose(factor, [10.0, 4.0, 2.0])

    def test_measure_to_deficit_applies_asymmetric_weights(self) -> None:
        deficit, factor = measure_to_deficit(
            [[-1.0, 3.0], [2.0, 1.0]],
            [0.0, 0.0],
            [1.0, 2.0],
            [1.0, 2.0],
            weight_lower_limit=[2.0, 3.0],
            weight_upper_limit=[4.0, 5.0],
        )
        assert_allclose(factor, [1.0, 2.0])
        # The second row uses the upper-limit weight because -0.1 is its largest
        # weighted deficit and therefore its less-satisfied limit.
        assert_allclose(deficit, [[2.0, 2.5], [4.0, -0.1]])

    def test_empty_measure_batches_preserve_width_and_validate_metadata(self) -> None:
        """Empty batches return column metadata only after full validation."""

        measure = np.empty((0, 3))
        deficit, factor = measure_to_deficit(
            measure,
            [-np.inf, -2.0, 0.0],
            [2.0, np.inf, 0.0],
            normalize_with_measure=True,
        )
        self.assertEqual(deficit.shape, (0, 3))
        assert_allclose(factor, [2.0, 2.0, 1.0])
        assert_allclose(
            measure_normalization_factor(
                measure,
                [-np.inf, -np.inf, -np.inf],
                [np.inf, np.inf, np.inf],
                normalize_with_measure=True,
            ),
            np.ones(3),
        )
        with self.assertRaisesRegex(ValueError, "must not exceed"):
            measure_to_deficit(measure, [0.0, 2.0, 0.0], [1.0, 1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "weights"):
            measure_to_deficit(measure, weight=[1.0, 0.0, 1.0])

    def test_deficit_scores_and_unbounded_entries(self) -> None:
        """Check satisfaction labels and scores for finite margins and inactive requirements.

        Nonpositive deficits satisfy each requirement. Equal weights give the negative geometric
        mean of margins. For two margins, this mean is the square root of their product:
        -sqrt(0.5 * 0.25). The Euclidean violation norm is the square root of summed squared
        positive deficits, here sqrt(3**2) = 3.
        Negative infinity marks an inactive requirement. A zero margin gives a zero good score.
        """
        label, score = deficit_to_label_score(
            [[-0.5, -0.25], [3.0, -np.inf], [0.0, -1.0]], [1.0, 1.0]
        )
        assert_array_equal(label, [True, False, True])
        assert_allclose(score, [-np.sqrt(0.125), 3.0, 0.0])

    def test_requirement_spaces(self) -> None:
        good = np.array([True, True, False, False])
        feasible = np.array([True, False, True, False])
        acceptable, useful = requirement_space_labels(RequirementSpace.OMEGA_3, good, feasible)
        assert_array_equal(acceptable, [True, True, False, True])
        assert_array_equal(useful, feasible)


class MappingTests(unittest.TestCase):
    """Check callable mappings and restoration of fixed variables."""

    def test_callable_multiple_result_contract(self) -> None:
        mapping = CallableMapping(
            lambda sample: (np.sum(sample, axis=1), np.prod(sample, axis=1), {"ok": True}),
            parameter_mode="omit",
        )
        result = mapping.response(np.array([[1.0, 2.0], [3.0, 4.0]]))
        assert_allclose(result.performance, [[3.0], [7.0]])
        assert_allclose(result.physical_feasibility, [[2.0], [12.0]])
        self.assertEqual(result.metadata, {"ok": True})

    def test_fixed_mapping_reconstructs_columns(self) -> None:
        mapping = CallableMapping(lambda sample: sample, parameter_mode="omit")
        fixed = FixedVariableMapping(mapping, 4, [1, 3], [10.0, 20.0])
        result = fixed.response(np.array([[1.0, 2.0], [3.0, 4.0]]))
        assert_allclose(result.performance, [[1.0, 10.0, 2.0, 20.0], [3.0, 10.0, 4.0, 20.0]])


class GeometryTests(unittest.TestCase):
    """Check boxes, convex hulls, ellipses, and region line searches."""

    def test_box_scores_zero_width_dimension(self) -> None:
        box = Box(np.array([0.0, 2.0]), np.array([1.0, 2.0]))
        inside, score = box.classify([[0.5, 2.0], [0.5, 2.25]])
        assert_array_equal(inside, [True, False])
        assert_allclose(score, [0.0, 0.25])

    def test_strict_and_projected_relaxed_boxes(self) -> None:
        points = np.array([[0, 0], [1, 1], [-2, 0.5], [3, 0.5], [-5, 5], [8, -2]], dtype=float)
        strict, relaxed = bounding_boxes(points, np.array([True, True, False, False, False, False]))
        assert_allclose(strict.as_array(), [[0, 0], [1, 1]])
        assert_allclose(relaxed.as_array(), [[-2, -2], [3, 5]])

    def test_convex_hull_measure_and_membership(self) -> None:
        hull = convex_hull([[0, 0], [1, 0], [1, 1], [0, 1]])
        self.assertAlmostEqual(hull.measure, 1.0)
        inside, score = hull.classify([[0.5, 0.5], [1.1, 0.5], [1.0, 1.0]])
        assert_array_equal(inside, [True, False, True])
        self.assertLessEqual(score[0], 0.0)
        self.assertGreater(score[1], 0.0)

    def test_convex_hull_with_a_vertex_at_the_coordinate_origin(self) -> None:
        """The shoelace area is |0.1 * 1.0 - 0.1 * 0.2| / 2 = 0.04.

        Every generator lies in its hull.
        """

        points = [[0.0, 0.0], [0.1, 0.1], [0.2, 1.0]]
        hull = convex_hull(points)
        self.assertAlmostEqual(hull.measure, 0.04, delta=1e-14)
        assert_array_equal(hull.classify(points)[0], [True, True, True])

    def test_convex_hull_classification_is_translation_scale_and_rotation_invariant(self) -> None:
        """Local facet projections preserve labels under translation, scaling, and rotation.

        Scaling and rotation are linear maps; adding translation makes their composition an
        affine transformation. These transformed samples and hulls must retain the same
        membership labels.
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
                self.assertLess(score[0], 0.0)
                self.assertGreater(score[1], 0.0)

        facet_points, inward_normals, _, _ = find_convex_hull_facet_normal_inside(vertices)
        inside, score = is_in_convex_hull_with_facet_normal(
            facet_points + np.array([1e15, -1e15]),
            inward_normals,
            queries + np.array([1e15, -1e15]),
        )
        assert_array_equal(inside, expected)
        self.assertGreater(score[1], 0.0)
        scaled_inside, _ = is_in_convex_hull_with_facet_normal(
            facet_points,
            inward_normals * 1e-9,
            queries,
        )
        assert_array_equal(scaled_inside, expected)

    def test_rotated_ellipse(self) -> None:
        ellipse = ellipse_2d([1.0, 2.0], [2.0, 1.0], np.pi / 2)
        assert_allclose(ellipse.normalized_radius_squared([[1.0, 4.0], [2.0, 2.0]]), [1.0, 1.0])

    def test_region_line_search_returns_transition_bracket(self) -> None:
        box = Box(np.array([0.0]), np.array([1.0]))

        def criterion(sample: np.ndarray) -> np.ndarray:
            return sample[:, 0] <= 0.6

        inside, outside = region_limit_line_search(
            criterion, [[0.2]], [[1.0]], box, max_iterations=25, tolerance=1e-9
        )
        self.assertIsNotNone(outside)
        assert outside is not None
        self.assertLessEqual(inside[0], 0.4)
        self.assertGreaterEqual(outside[0], 0.4)
        # Enforce the iteration limit even if the requested tolerance
        # cannot be reached within that limit.
        self.assertLessEqual(outside[0] - inside[0], 1e-8)

    def test_positive_region_growth_uses_normalized_nearest_distance(self) -> None:
        expanded, labels = grow_positive_label_region(
            [[0.5, 0.5], [0.8, 0.5]],
            np.array([True, False]),
            Box(np.zeros(2), np.ones(2)),
            0.1,
        )
        assert_allclose(expanded, [[0.5, 0.5], [0.7, 0.5], [0.8, 0.5], [0.9, 0.5]])
        assert_array_equal(labels, [True, False, False, False])

    def test_boundary_discovery_selects_calculated_opposite_neighbors(self) -> None:
        """Select the five nearest opposite-label witnesses with one distance per block.

        Increasing gaps leave the last point unselected.
        Its opposite neighbors have closer witnesses.
        """

        actual = closest_points_with_different_labels(
            np.array([[0.0], [1.0], [4.0], [9.0], [16.0], [25.0]]),
            np.array([False, True, False, True, False, True]),
            metric="euclidean",
            maximum_pairwise_distances=1,
        )

        assert_array_equal(actual, [True, True, True, True, True, False])

    def test_boundary_discovery_chunking_is_exact_for_every_default_metric(self) -> None:
        """Minimum distances updated block by block select the same opposite-class neighbors as a
        complete distance matrix.
        """

        samples = np.random.default_rng(20260823).normal(size=(23, 4))
        labels = np.array([False, True] * 11 + [False])
        metrics = ("euclidean", "seuclidean", "cityblock", "chebyshev", "mahalanobis")
        for metric in metrics:
            dense = closest_points_with_different_labels(
                samples,
                labels,
                metric=metric,
                maximum_pairwise_distances=None,
            )
            for maximum in (1, 7, 31):
                chunked = closest_points_with_different_labels(
                    samples,
                    labels,
                    metric=metric,
                    maximum_pairwise_distances=maximum,
                )
                assert_array_equal(chunked, dense)
        assert_array_equal(
            boundary_samples(
                samples,
                labels,
                metrics,
                maximum_pairwise_distances=7,
            ),
            boundary_samples(
                samples,
                labels,
                metrics,
                maximum_pairwise_distances=None,
            ),
        )

        samples = np.random.default_rng(17).normal(size=(41, 3))
        labels = np.array([False] * 19 + [True] * 22)
        with self.assertRaisesRegex(ValueError, "maximum_pairwise_distances"):
            closest_points_with_different_labels(
                samples,
                labels,
                maximum_pairwise_distances=0,
            )


class SamplingTests(unittest.TestCase):
    """Check explicit random-generator use and geometric sampling invariants."""

    def test_full_factorial_first_dimension_changes_fastest(self) -> None:
        sample = full_factorial_sample(Box(np.zeros(2), np.ones(2)), 4)
        assert_allclose(sample, [[0, 0], [1, 0], [0, 1], [1, 1]])

    def test_seeded_random_and_latin_hypercube(self) -> None:
        """Check reproducible in-box draws and equal-interval coverage by Latin samples.

        Strata are equal coordinate intervals after scaling each box dimension to [0, 1].
        Ten Latin samples occupy each of ten strata once in every dimension. Strength two
        also covers each pair of coarse strata once. Nine samples use three strata per axis,
        so the two-dimensional coarse grid contains 3 * 3 = 9 pairs.
        """
        box = Box(np.array([-1.0, 2.0]), np.array([1.0, 4.0]))
        first = random_sample(box, 10, rng=np.random.default_rng(123))
        second = random_sample(box, 10, rng=np.random.default_rng(123))
        self.assertEqual(first.shape, (10, 2))
        self.assertTrue(np.all(box.classify(first)[0]))
        assert_allclose(first, second)
        latin = latin_hypercube_sample(box, 10, rng=np.random.default_rng(321))
        self.assertTrue(np.all(box.classify(latin)[0]))
        # Multiplication by ten converts each normalized coordinate to its fine stratum index.
        normalized = (latin - box.lower) / box.lengths
        for dimension in range(2):
            assert_array_equal(np.sort((normalized[:, dimension] * 10).astype(int)), np.arange(10))
        orthogonal = latin_hypercube_sample(
            box,
            9,
            rng=np.random.default_rng(322),
            strength=2,
            scramble=False,
        )
        self.assertEqual(orthogonal.shape, (9, 2))
        self.assertTrue(np.all(box.classify(orthogonal)[0]))
        # Every coordinate pair must cover a different cell of the three-by-three coarse grid.
        coarse_strata = np.floor(3 * (orthogonal - box.lower) / box.lengths).astype(int)
        self.assertEqual(
            set(map(tuple, coarse_strata)),
            {(first, second) for first in range(3) for second in range(3)},
        )

    def test_random_rejection_and_max_distance(self) -> None:
        box = Box(np.zeros(2), np.ones(2))
        sample = random_sample(
            box,
            20,
            rng=np.random.default_rng(4),
            region_criterion=lambda points: np.sum(points, axis=1) <= 1.0,
        )
        self.assertEqual(sample.shape, (20, 2))
        self.assertTrue(np.all(box.classify(sample)[0]))
        self.assertTrue(np.all(np.sum(sample, axis=1) <= 1.0))
        selection = select_max_distance(
            np.array([[0.0]]),
            np.array([[0.1], [0.9], [0.5]]),
            2,
            normalize_dimensions=False,
        )
        assert_array_equal(selection, [1, 2])

    def test_scaled_max_distance_uses_one_fixed_reference_population(self) -> None:
        """Greedy scaled metrics retain their initial standardization parameters."""

        reference = np.array(
            [
                [-0.5762584752544087, 0.42468119523264947, 0.795246905827343],
                [-1.1405324759339759, -1.5294776768231393, 0.6461033359002301],
            ]
        )
        query = np.array(
            [
                [0.5568911881106291, 4.083468421018759, -0.20243025563915135],
                [-0.08665673205129665, -2.1799982425591726, -0.30142982329985796],
                [-0.2801391698090735, 2.7315074794437892, 0.1018648994039858],
                [0.6730641584696171, 3.835862687872905, 0.3225982931084506],
                [-0.8257144332105302, 4.2666124462232595, 0.02366272371876829],
                [1.0316388475594127, -0.6931483493818547, 0.040590897346737306],
            ]
        )

        mahalanobis = select_max_distance(
            reference,
            query,
            3,
            normalize_dimensions=False,
            metric="mahalanobis",
        )
        assert_array_equal(mahalanobis, [0, 1, 5])
        assert_array_equal(
            select_max_distance(
                reference + 1e9,
                query + 1e9,
                3,
                normalize_dimensions=False,
                metric="mahalanobis",
            ),
            mahalanobis,
        )
        assert_array_equal(
            select_max_distance(
                reference,
                query,
                3,
                normalize_dimensions=False,
                metric="seuclidean",
            ),
            [0, 1, 4],
        )

    def test_max_distance_handles_singular_fixed_covariance(self) -> None:
        """A singular pooled covariance has a repeatable result using the pseudoinverse, which
        inverts only nonzero covariance directions.
        """

        selection = select_max_distance(
            [[0.0, 0.0]],
            [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]],
            4,
            normalize_dimensions=False,
            metric="mahalanobis",
            degenerate_distance_policy="pseudoinverse",
        )
        assert_array_equal(selection[:2], [3, 1])
        assert_array_equal(np.sort(selection), [0, 1, 2, 3])

    def test_hit_and_run_is_reproducible_and_feasible(self) -> None:
        box = Box(np.zeros(2), np.ones(2))
        options = HitAndRunOptions(
            burn_in_steps=5,
            thinning_steps=3,
            thinning_criterion="last",
            ball_walk_probability=0.3,
            line_search_first_search="linear",
            line_search_tolerance=1e-8,
            thinning_distance_metric="cityblock",
        )

        def criterion(points: np.ndarray) -> np.ndarray:
            return np.sum(points**2, axis=1) <= 1.0

        first = point_hit_and_run_sample(
            box, 8, rng=np.random.default_rng(8), region_criterion=criterion, options=options
        )
        second = point_hit_and_run_sample(
            box, 8, rng=np.random.default_rng(8), region_criterion=criterion, options=options
        )
        self.assertEqual(first.shape, (8, 2))
        self.assertTrue(np.all(box.classify(first)[0]))
        self.assertGreater(np.ptp(first, axis=0).max(), 1e-3)
        assert_allclose(first, second)
        self.assertTrue(np.all(criterion(first)))


if __name__ == "__main__":
    unittest.main()


def test_sample_evaluation_normalizes_vectorized_and_scalar_callables() -> None:
    """The shared function evaluator preserves one output row per sample."""

    samples = np.array([[1.0, 2.0], [3.0, 4.0]])
    vectorized = evaluate_samples(lambda value: np.sum(value, axis=1), samples)
    scalar = evaluate_samples(lambda value: np.sum(value), samples, vectorized=False)
    assert_allclose(vectorized, [[3.0], [7.0]])
    assert_allclose(scalar, vectorized)
