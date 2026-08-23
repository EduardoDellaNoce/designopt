"""Tests for core evaluation, mappings, geometry, and sampling foundations.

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
    """Exercise the deficit and requirement-space contracts."""

    def test_normalization_fallback_sequence(self) -> None:
        measure = np.array([[2.0, 4.0, 2.0], [4.0, 8.0, 2.0]])
        factor = measure_normalization_factor(
            measure,
            [-np.inf, -np.inf, -np.inf],
            [10.0, 0.0, np.inf],
            normalize_with_measure=True,
        )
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
        # The upper-limit weight governs the second row because -0.1 is the
        # less-satisfied (maximum) of its two negative weighted deficits.
        assert_allclose(deficit, [[2.0, 2.5], [4.0, -0.1]])

    def test_deficit_scores_and_unbounded_entries(self) -> None:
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
    """Exercise callable and fixed-variable composition."""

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
    """Exercise boxes, hulls, ellipses, and line searches."""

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
        # Max iterations remains a hard bound when the requested tolerance
        # cannot be reached within it.
        self.assertLessEqual(outside[0] - inside[0], 1e-8)

    def test_positive_region_growth_uses_normalized_nearest_distance(self) -> None:
        expanded, labels = grow_positive_label_region(
            [[0.5, 0.5], [0.8, 0.5]],
            np.array([True, False]),
            Box(np.zeros(2), np.ones(2)),
            0.1,
        )
        self.assertEqual(expanded.shape[1], 2)
        self.assertTrue(np.any(labels))
        self.assertTrue(np.all(expanded >= 0.0) and np.all(expanded <= 1.0))


class SamplingTests(unittest.TestCase):
    """Exercise deterministic generator use and sampling invariants."""

    def test_full_factorial_first_dimension_changes_fastest(self) -> None:
        sample = full_factorial_sample(Box(np.zeros(2), np.ones(2)), 4)
        assert_allclose(sample, [[0, 0], [1, 0], [0, 1], [1, 1]])

    def test_seeded_random_and_latin_hypercube(self) -> None:
        box = Box(np.array([-1.0, 2.0]), np.array([1.0, 4.0]))
        first = random_sample(box, 10, rng=np.random.default_rng(123))
        second = random_sample(box, 10, rng=np.random.default_rng(123))
        assert_allclose(first, second)
        latin = latin_hypercube_sample(box, 10, rng=np.random.default_rng(321))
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

    def test_random_rejection_and_max_distance(self) -> None:
        box = Box(np.zeros(2), np.ones(2))
        sample = random_sample(
            box,
            20,
            rng=np.random.default_rng(4),
            region_criterion=lambda points: np.sum(points, axis=1) <= 1.0,
        )
        self.assertTrue(np.all(np.sum(sample, axis=1) <= 1.0))
        selection = select_max_distance(
            np.array([[0.0]]),
            np.array([[0.1], [0.9], [0.5]]),
            2,
            normalize_dimensions=False,
        )
        assert_array_equal(selection, [1, 2])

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
        assert_allclose(first, second)
        self.assertTrue(np.all(criterion(first)))


if __name__ == "__main__":
    unittest.main()


def test_sample_evaluation_normalizes_vectorized_and_scalar_callables() -> None:
    """The shared callable dispatcher preserves sample-major output shape."""

    samples = np.array([[1.0, 2.0], [3.0, 4.0]])
    vectorized = evaluate_samples(lambda value: np.sum(value, axis=1), samples)
    scalar = evaluate_samples(lambda value: np.sum(value), samples, vectorized=False)
    assert_allclose(vectorized, [[3.0], [7.0]])
    assert_allclose(scalar, vectorized)
