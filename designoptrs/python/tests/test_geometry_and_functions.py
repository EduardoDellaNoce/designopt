"""Protect native coordinate, metric, and functional reconstruction contracts."""

import unittest

import numpy as np

from designoptrs import DesignBox, Ellipsoid, FunctionalVariable, InterpolationCurve, build_functional_samples, pairwise_distances


class NativeGeometryAndFunctionsBehavior(unittest.TestCase):
    """Check copied native geometry and explicitly selected mathematical policies."""

    def test_geometry_and_supplied_metric_scales_keep_physical_meaning(self) -> None:
        """Fixed box coordinates remain exact, and ellipsoid scores preserve their native squared-radius convention."""
        box = DesignBox([-1.0, 2.0], [1.0, 2.0])
        samples = box.interpolate([[0.0, 0.3], [1.0, 0.7], [0.5, 0.0]])
        np.testing.assert_array_equal(samples, [[-1.0, 2.0], [1.0, 2.0], [0.0, 2.0]])
        np.testing.assert_array_equal(box.unit_coordinates(samples), [[0.0, 0.0], [1.0, 0.0], [0.5, 0.0]])
        self.assertTrue(np.isposinf(box.unit_coordinates([[0.0, 3.0]])[0, 1]))
        labels, scores = box.classify(samples)
        self.assertTrue(np.all(labels))
        self.assertTrue(np.all(scores <= 0.0))
        np.testing.assert_array_equal(box.as_array(), [[-1.0, 2.0], [1.0, 2.0]])
        ellipsoid = Ellipsoid([0.0, 0.0], [2.0, 1.0])
        inside, radius_scores = ellipsoid.classify([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        np.testing.assert_array_equal(inside, [True, True, False])
        np.testing.assert_allclose(radius_scores, [-1.0, 0.0, 3.0])
        self.assertAlmostEqual(ellipsoid.volume, 2.0 * np.pi)
        np.testing.assert_allclose(pairwise_distances([[0.0, 0.0]], [[2.0, 3.0]], metric="seuclidean", variance=[4.0, 9.0]), [[np.sqrt(2.0)]])
        with self.assertRaises(ValueError):
            pairwise_distances([[0.0, 0.0]], [[1.0, 1.0]], metric="mahalanobis", inverse_covariance=[[1.0, 0.0], [0.0, 0.0]])

    def test_pairwise_distance_threads_keep_every_value(self) -> None:
        """Three native threads give the serial distances bit for bit; zero workers raise ValueError.

        Regression: a dropped workers keyword, or threaded row blocks written into the wrong rows.
        """
        generator = np.random.default_rng(3)
        first = generator.uniform(-1.0, 1.0, (600, 6))
        second = generator.uniform(-1.0, 1.0, (300, 6))
        for metric in ("euclidean", "cityblock", "cosine"):
            serial = pairwise_distances(first, second, metric=metric)
            np.testing.assert_array_equal(pairwise_distances(first, second, metric=metric, workers=3), serial)
        with self.assertRaises(ValueError):
            pairwise_distances(first, second, workers=0)

    def test_functional_nodes_use_native_interpolation_and_explicit_extrapolation(self) -> None:
        """Fixed support removes matching free coordinates and all-fixed variables consume no scalar input."""
        variable = FunctionalVariable([0.0, 0.5, 1.0], fixed_locations=[0.5], fixed_values=[2.0])
        np.testing.assert_array_equal(variable.free_locations, [0.0, 1.0])
        curves = build_functional_samples([[0.0, 4.0]], [variable], method="linear", extrapolate=False)
        np.testing.assert_allclose(curves[0][0]([0.0, 0.25, 0.5, 1.0]), [0.0, 1.0, 2.0, 4.0])
        with self.assertRaises(ValueError):
            curves[0][0]([-0.1])
        fixed = FunctionalVariable([], fixed_locations=[0.0], fixed_values=[3.0])
        constant = build_functional_samples(np.empty((1, 0)), [fixed], extrapolate=False)[0][0]
        np.testing.assert_array_equal(constant([-100.0, 100.0]), [3.0, 3.0])
        pchip = InterpolationCurve([0.0, 1.0, 2.0], [0.0, 0.5, 2.0])
        values = pchip(np.linspace(0.0, 2.0, 21))
        self.assertTrue(np.all(np.diff(values) >= 0.0))


if __name__ == "__main__":
    unittest.main()
