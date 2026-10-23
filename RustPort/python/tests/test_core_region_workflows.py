"""Protect native fixed-metric region helpers and truthful observed ray evidence."""

from __future__ import annotations

import unittest
from typing import TYPE_CHECKING

import numpy as np

from designopt_rust import CandidateRegion, DesignBox
from designopt_rust.contracts import BoolArray, FloatArray

if TYPE_CHECKING:
    from designopt_rust.contracts import RegionDistanceOptions


class CoreRegionBehavior(unittest.TestCase):
    """Use small deterministic point sets to inspect native work and copied evidence."""

    def test_boundary_blocks_keep_one_fixed_statistical_geometry(self) -> None:
        """Block limits change stored work blocks while preserving native selected rows."""
        from designopt_rust import closest_points_with_different_labels, prepare_distance_metric

        points = np.array([[0.0], [0.25], [0.75], [1.0]])
        labels = np.array([False, False, True, True])
        distance: RegionDistanceOptions = {
            "metric": {"source": "pooled", "metric": "standardized_euclidean"}}
        complete = closest_points_with_different_labels(points, labels, distance=distance,
            maximum_pairwise_distances=None)
        blocked = closest_points_with_different_labels(points, labels, distance=distance,
            maximum_pairwise_distances=1)
        np.testing.assert_array_equal(complete["selected"], [False, True, True, False])
        np.testing.assert_array_equal(complete["selected"], blocked["selected"])
        self.assertEqual(complete["pairwise_evaluations"], 4)
        self.assertEqual(blocked["pairwise_evaluations"], 4)
        self.assertEqual(blocked["distance_blocks"], 4)
        metric = prepare_distance_metric(points, options=distance)
        parameters = metric.metric
        assert parameters["metric"] == "standardized_euclidean"
        variance = parameters["variance"]
        assert variance is not None
        np.testing.assert_allclose(np.asarray(variance, dtype=float), np.var(points, axis=0, ddof=1))
        with self.assertRaises(TypeError):
            closest_points_with_different_labels(points, labels, maximum_pairwise_distances=True)
        with self.assertRaises(ValueError):
            prepare_distance_metric(points, options={"metric": {"source": "pooled",
                "metric": "mahalanobis", "inverse_covariance": [[1.0]]}})

    def test_selection_and_signed_path_controls_preserve_native_work(self) -> None:
        """Farthest-first selection and one-start ordering retain deterministic physical indices."""
        from designopt_rust import select_max_distance, sort_min_distance

        selected = select_max_distance([[0.0]], [[0.2], [0.9], [0.4]], 2,
            options={"normalize_dimensions": False})
        np.testing.assert_array_equal(selected["indices"], [1, 2])
        np.testing.assert_allclose(selected["nearest_distances"], [0.9, 0.4])
        self.assertEqual(selected["distance_evaluations"], 6)
        self.assertIsNone(selected["normalization"])
        path = sort_min_distance([[0.0], [2.0], [1.0]], -3,
            options={"normalize_dimensions": False})
        np.testing.assert_array_equal(path["order"], [0, 2, 1])
        np.testing.assert_array_equal(path["path_distance"], [0.0, 1.0, 1.0])
        self.assertEqual(path["starts_tested"], 1)
        self.assertEqual(path["distance_evaluations"], 9)
        empty = select_max_distance(np.empty((0, 1)), [[1.0]], 0)
        self.assertIsNone(empty["effective_metric"])
        self.assertEqual(empty["indices"].dtype, np.dtype(np.uintp))
        with self.assertRaises(TypeError):
            sort_min_distance([[0.0], [1.0]], False)

    def test_ray_observations_keep_owned_inputs_original_errors_and_optional_states(self) -> None:
        """Ray brackets describe observed states; absent predicates do not fabricate membership work."""
        from designopt_rust import region_limit_line_search

        bounds = DesignBox([0.0], [1.0])

        def criterion(points: FloatArray) -> BoolArray:
            """Return actual Boolean states before mutating only the owned callback copy."""
            labels = points[:, 0] <= 0.5
            points[:] = 99.0
            return labels

        result = region_limit_line_search([[0.25]], [[1.0]], bounds, criterion=criterion,
            options={"first_search": "none", "max_iterations": 30,
                "tolerance": 1e-8, "retain_history": True})
        assert result["outside_step"] is not None
        assert result["history"] is not None
        self.assertLessEqual(result["inside_step"][0], 0.25)
        self.assertGreater(result["outside_step"][0], 0.25)
        self.assertLessEqual(result["outside_step"][0] - result["inside_step"][0], 1e-8)
        self.assertEqual(result["termination"], ["tolerance_reached"])
        self.assertEqual(len(result["history"]["points"]), result["criterion_rows"])
        self.assertTrue(np.all(result["history"]["points"] <= 1.0))
        no_predicate = region_limit_line_search([[0.25]], [[1.0]], bounds)
        self.assertIsNone(no_predicate["outside_step"])
        self.assertIsNone(no_predicate["initial_state"])
        self.assertEqual(no_predicate["criterion_calls"], 0)
        region = CandidateRegion.box_region(bounds, DesignBox([0.0], [0.5]))
        region_result = region_limit_line_search([[0.25]], [[1.0]], bounds, criterion=region)
        assert region_result["initial_state"] is not None
        self.assertTrue(region_result["initial_state"][0])
        original = LookupError("region ray callback")

        def failing(points: FloatArray) -> BoolArray:
            """Raise the same exception object from the copied Boolean predicate path."""
            raise original

        with self.assertRaises(LookupError) as caught:
            region_limit_line_search([[0.25]], [[1.0]], bounds, criterion=failing)
        self.assertIs(caught.exception, original)

    def test_positive_mean_rows_remain_stationary_in_native_growth(self) -> None:
        """An exact positive centroid row has zero radial motion without an epsilon cutoff."""
        from designopt_rust import grow_positive_label_region

        points = np.array([[0.0], [0.0], [1.0 / 16], [11.0 / 16], [3.0 / 16]])
        result = grow_positive_label_region(points, np.ones(5, dtype=bool),
            DesignBox([0.0], [1.0]), 1.0 / 8)
        np.testing.assert_array_equal(result["positive_centroid"], [3.0 / 16])
        self.assertEqual(result["outward_steps"][4], 0.0)
        self.assertEqual(result["inward_steps"][4], 0.0)
        self.assertTrue(np.any(result["samples"][:, 0] == 3.0 / 16))
        self.assertTrue(np.all(points == np.array([[0.0], [0.0], [1.0 / 16],
            [11.0 / 16], [3.0 / 16]])))


if __name__ == "__main__":
    unittest.main()
