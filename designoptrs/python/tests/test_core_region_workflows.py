"""Protect native fixed-metric region helpers and truthful observed ray evidence."""

from __future__ import annotations

import unittest
from typing import TYPE_CHECKING

import numpy as np

from designoptrs import CandidateRegion, DesignBox
from designoptrs.contracts import BoolArray, FloatArray

if TYPE_CHECKING:
    from designoptrs.contracts import RegionDistanceOptions, RegionMetricSource


class CoreRegionBehavior(unittest.TestCase):
    """Use small deterministic point sets to inspect native work and copied evidence."""

    def test_boundary_blocks_keep_one_fixed_statistical_geometry(self) -> None:
        """Block limits change stored work blocks while preserving native selected rows."""
        from designoptrs import closest_points_with_different_labels, prepare_distance_metric

        points = np.array([[0.0], [0.25], [0.75], [1.0]])
        labels = np.array([False, False, True, True])
        distance: RegionDistanceOptions = {
            "metric": {"source": "pooled", "metric": "seuclidean"}}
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
        assert parameters["metric"] == "seuclidean"
        variance = parameters["variance"]
        assert variance is not None
        np.testing.assert_allclose(np.asarray(variance, dtype=float), np.var(points, axis=0, ddof=1))
        with self.assertRaises(TypeError):
            closest_points_with_different_labels(points, labels, maximum_pairwise_distances=True)
        with self.assertRaises(ValueError):
            prepare_distance_metric(points, options={"metric": {"source": "pooled",
                "metric": "mahalanobis", "inverse_covariance": [[1.0]]}})

    def test_boundary_statistics_follow_single_class_return_and_control_errors(self) -> None:
        """Unused complex statistics stay unread; finite input and block errors precede required statistic conversion."""
        from designoptrs import boundary_samples, closest_points_with_different_labels

        sources: tuple[RegionMetricSource, RegionMetricSource] = (
            {"metric": "mahalanobis", "inverse_covariance": [[1.0 + 1.0j]]},
            {"metric": "seuclidean", "variance": [1.0 + 1.0j]},
        )
        points = [[0.0], [1.0]]
        for source in sources:
            with self.subTest(metric=source["metric"]):
                single = closest_points_with_different_labels(
                    points, [True, True], distance={"metric": source})
                combined = boundary_samples(
                    points, [True, True], options={"metrics": [source]})
                for result in (single, combined):
                    np.testing.assert_array_equal(result["selected"], [False, False])
                    self.assertEqual(result["pairwise_evaluations"], 0)
                    self.assertEqual(result["distance_blocks"], 0)
                    self.assertEqual(result["effective_metrics"], [])
                for labels in ([True, True], [False, True]):
                    with self.assertRaisesRegex(ValueError, "block limit"):
                        closest_points_with_different_labels(points, labels,
                            distance={"metric": source}, maximum_pairwise_distances=0)
                    with self.assertRaisesRegex(ValueError, "block limit"):
                        boundary_samples(points, labels,
                            options={"metrics": [source], "maximum_pairwise_distances": 0})
                with self.assertRaisesRegex(ValueError, "finite"):
                    closest_points_with_different_labels([[float("nan")], [1.0]],
                        [False, True], distance={"metric": source}, maximum_pairwise_distances=0)
                with self.assertRaisesRegex(ValueError, "finite"):
                    boundary_samples([[float("nan")], [1.0]], [False, True],
                        options={"metrics": [source], "maximum_pairwise_distances": 0})
                with self.assertRaisesRegex(ValueError, "one Boolean"):
                    closest_points_with_different_labels(points, [True],
                        distance={"metric": source}, maximum_pairwise_distances=0)
                with self.assertRaisesRegex(ValueError, "one Boolean"):
                    boundary_samples(points, [True],
                        options={"metrics": [source], "maximum_pairwise_distances": 0})
                with self.assertRaisesRegex(TypeError, "real numeric array"):
                    closest_points_with_different_labels(points, [False, True],
                        distance={"metric": source})
                with self.assertRaisesRegex(TypeError, "real numeric array"):
                    boundary_samples(points, [False, True], options={"metrics": [source]})

    def test_selection_and_signed_path_controls_preserve_native_work(self) -> None:
        """Farthest-first selection and one-start ordering retain deterministic physical indices."""
        from designoptrs import select_max_distance, sort_min_distance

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
        from designoptrs import region_limit_line_search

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
        self.assertEqual(result["termination"], ["tolerance-reached"])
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

    def test_planar_evidence_growth_keeps_owned_rows_and_clipped_envelope(self) -> None:
        """Public planar growth retains central evidence and clips its grown envelope to the domain."""
        points = np.array([[0.0], [0.0], [1.0 / 16], [11.0 / 16], [3.0 / 16]])
        original = points.copy()
        bounds = DesignBox([0.0], [1.0])
        region = CandidateRegion.planar(bounds, []).with_evidence(points)
        grown = region.expanded(1.0 / 8)
        definition = region.definition
        grown_definition = grown.definition
        assert definition is not None
        assert grown_definition is not None
        np.testing.assert_array_equal(points, original)
        np.testing.assert_array_equal(definition["samples"], original)
        np.testing.assert_array_equal(region.sampling_box.lower, [0.0])
        np.testing.assert_array_equal(region.sampling_box.upper, [11.0 / 16])
        np.testing.assert_array_equal(grown.sampling_box.lower, [0.0])
        np.testing.assert_array_equal(grown.sampling_box.upper, [13.0 / 16])
        self.assertTrue(np.any(grown_definition["samples"][:, 0] == 3.0 / 16))
        self.assertTrue(np.all(grown.contains(original)))
        self.assertTrue(np.all(np.isfinite(grown_definition["samples"])))
        self.assertTrue(np.all(bounds.contains(grown_definition["samples"])))
        np.testing.assert_array_equal(grown_definition["is_inside"],
            grown.contains(grown_definition["samples"]))

    def test_distance_function_changes_selections_like_a_named_metric(self) -> None:
        """Protect Python distance functions in the four selectors.

        The weighted city-block distance |x1 - y1| + 10 |x2 - y2| reorders the selections against Euclidean
        distance, and the work counts and the absent effective metric follow the native contract. Regression: a
        callable metric is rejected or ignored, or a selector passes the blocks in another orientation.
        """
        from designoptrs import boundary_samples, closest_points_with_different_labels, select_max_distance
        from designoptrs import sort_min_distance

        calls: list[tuple[int, int]] = []

        def weighted(first: FloatArray, second: FloatArray) -> FloatArray:
            """Return the weighted city-block distance of every row pair and record the block shape."""
            calls.append((len(first), len(second)))
            difference = np.abs(first[:, None, :] - second[None, :, :])
            return difference[:, :, 0] + 10.0 * difference[:, :, 1]

        selected = select_max_distance([[0.0, 0.0]], [[1.0, 0.0], [0.0, 0.5], [0.5, 0.2]], 3,
            options={"normalize_dimensions": False, "distance": {"metric": weighted}})
        np.testing.assert_array_equal(selected["indices"], [1, 2, 0])
        self.assertEqual(selected["distance_evaluations"], 9)
        self.assertIsNone(selected["effective_metric"])
        path = sort_min_distance([[0.0, 0.0], [0.0, 0.3], [1.0, 0.0]],
            options={"normalize_dimensions": False, "distance": {"metric": weighted}})
        np.testing.assert_array_equal(path["order"], [1, 0, 2])
        np.testing.assert_allclose(path["path_distance"], [0.0, 3.0, 1.0])
        self.assertEqual(path["distance_evaluations"], 9)
        samples = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.5]])
        labels = np.array([True, False, False])
        calls.clear()
        closest = closest_points_with_different_labels(samples, labels, distance={"metric": weighted})
        np.testing.assert_array_equal(closest["selected"], [True, True, False])
        self.assertEqual(calls, [(2, 1)])
        self.assertEqual(closest["effective_metrics"], [])
        union = boundary_samples(samples, labels, options={"metrics": [weighted]})
        np.testing.assert_array_equal(union["selected"], [True, True, False])
        both = boundary_samples(samples, labels, options={"metrics": [{"metric": "euclidean"}, weighted]})
        np.testing.assert_array_equal(both["selected"], [True, True, True])
        self.assertEqual(len(both["effective_metrics"]), 1)

    def test_distance_function_results_are_checked(self) -> None:
        """Protect the checks of distance-function results and the original exception.

        A wrong shape raises ValueError, a negative or NaN entry raises RuntimeError, and an exception of the
        function propagates unchanged. Regression: an unchecked matrix reaches the selection rule, or the binding
        replaces the caller's exception.
        """
        from designoptrs import select_max_distance
        from designoptrs.contracts import DistanceFunction, PointDistanceOptions

        reference = [[0.0, 0.0]]
        query = [[1.0, 0.0], [0.0, 0.5]]

        def options(function: DistanceFunction) -> PointDistanceOptions:
            """Return point-distance options that select the given distance function."""
            return {"normalize_dimensions": False, "distance": {"metric": function}}

        with self.assertRaisesRegex(ValueError, "shape"):
            select_max_distance(reference, query, 1, options=options(lambda first, second: np.zeros((1, 1))))
        with self.assertRaises(RuntimeError):
            select_max_distance(reference, query, 1, options=options(
                lambda first, second: -np.ones((len(first), len(second)))))
        with self.assertRaises(RuntimeError):
            select_max_distance(reference, query, 1, options=options(
                lambda first, second: np.full((len(first), len(second)), np.nan)))
        original = KeyError("original distance failure")

        def failing(first: FloatArray, second: FloatArray) -> FloatArray:
            """Raise one original exception."""
            raise original

        with self.assertRaises(KeyError) as caught:
            select_max_distance(reference, query, 1, options=options(failing))
        self.assertIs(caught.exception, original)


if __name__ == "__main__":
    unittest.main()
