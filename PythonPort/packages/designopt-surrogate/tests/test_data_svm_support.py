"""Test classifier decision boundaries and labeled training-data plots.

Use public score and support-vector interfaces without requiring a fitted implementation for every
test.
Controlled planes, labels, and support vectors define the expected plot geometry.

Support vectors are selected training points that define the fitted support-vector
machine boundary.
Support vectors are selected training points that define the fitted classifier boundary.
unittest.TestCase groups tests with optional setUp preparation and tearDown cleanup
before and after each test.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import matplotlib.pyplot as plt
import numpy as np
from _surrogate_plot_assertions import assert_surface_projects_to_polygon
from matplotlib.collections import Collection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numpy.testing import assert_allclose

from designopt.surrogate import (
    plot_classifier_decision_boundary_2d,
    plot_classifier_decision_boundary_3d,
    plot_classifier_training_data_2d,
    plot_classifier_training_data_3d,
)


class _PlanarClassifier:
    def decision_function(self, design_samples: np.ndarray) -> np.ndarray:
        return np.sum(design_samples, axis=1) - design_samples.shape[1] / 2.0


class ClassifierPlotTests(unittest.TestCase):
    """Test two- and three-dimensional boundaries with a decision_function method.

    The supplied object provides decision values without fitting a classifier.
    """

    def test_two_dimensional_boundary_returns_configured_artists(self) -> None:
        """The supplied plotting style preserves the contour where coordinate sums equal one."""
        figure, axes = plt.subplots()
        self.addCleanup(plt.close, figure)
        artists = plot_classifier_decision_boundary_2d(
            axes,
            _PlanarClassifier(),
            [[0.0, 0.0], [1.0, 1.0]],
            resolution=31,
            colors=[(0.2, 0.4, 0.6)],
            linewidths=2.0,
        )
        self.assertGreaterEqual(len(artists), 1)
        self.assertTrue(all(isinstance(artist, Collection) for artist in artists))
        for artist in artists:
            vertices = np.concatenate([path.vertices for path in artist.get_paths()])
            self.assertGreater(np.ptp(vertices[:, 0]), 0.9)
            assert_allclose(vertices.sum(axis=1), 1.0, atol=1e-10)
            assert_allclose(artist.get_edgecolor(), [[0.2, 0.4, 0.6, 1.0]], atol=1e-12)
            assert_allclose(artist.get_linewidths(), 2.0, atol=1e-12)

    def test_three_dimensional_boundary_returns_surface_collection(self) -> None:
        """A styled surface retains its unit-cube sum plane on borrowed axes.

        The caller creates the supplied axes and remains responsible for closing their
        figure.
        The caller creates the supplied figure or axes and remains responsible for
        closing the figure.
        """
        figure = plt.figure()
        self.addCleanup(plt.close, figure)
        axes = figure.add_subplot(projection="3d")
        axes.view_init(elev=11.0, azim=23.0)
        surface = plot_classifier_decision_boundary_3d(
            axes,
            _PlanarClassifier(),
            [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            resolution=9,
            facecolor=(0.3, 0.5, 0.7),
            alpha=0.25,
            edgecolor="none",
        )
        self.assertIsInstance(surface, Poly3DCollection)
        self.assertIn(surface, axes.collections)
        figure.canvas.draw()
        self.assertGreater(len(surface.get_paths()), 0)
        assert_allclose(
            surface.get_facecolor(),
            np.broadcast_to([0.3, 0.5, 0.7, 0.25], surface.get_facecolor().shape),
            atol=1e-12,
        )
        assert_surface_projects_to_polygon(
            surface,
            np.array(
                [
                    [1, 0.5, 0],
                    [0.5, 1, 0],
                    [0, 1, 0.5],
                    [0, 0.5, 1],
                    [0.5, 0, 1],
                    [1, 0, 0.5],
                ]
            ),
        )

    def test_bad_score_shape_is_rejected(self) -> None:

        class BadClassifier:
            def decision_function(self, design_samples: np.ndarray) -> np.ndarray:
                return np.ones((design_samples.shape[0] - 1, 1))

        figure, axes = plt.subplots()
        self.addCleanup(plt.close, figure)
        with self.assertRaises(ValueError):
            plot_classifier_decision_boundary_2d(
                axes, BadClassifier(), [[0.0, 0.0], [1.0, 1.0]], resolution=5
            )

    def test_training_points_and_support_vectors_plot_in_two_and_three_dimensions(
        self,
    ) -> None:
        """The support-vector machine (SVM) training-data routes keep labels and support points
        distinct.

        Support vectors are selected training points that define the fitted support-
        vector machine boundary.
        """

        samples_2d = np.array([[0.0, 0.0], [1.0, 1.0], [0.4, 0.6]])
        labels = np.array([False, True, True])
        figure_2d, axes_2d = plt.subplots()
        self.addCleanup(plt.close, figure_2d)
        artists_2d = plot_classifier_training_data_2d(
            axes_2d,
            _PlanarClassifier(),
            samples_2d,
            labels,
            support_vectors=samples_2d[[2]],
        )
        for artist, expected in zip(
            artists_2d, ([[1.0, 1.0], [0.4, 0.6]], [[0.0, 0.0]], [[0.4, 0.6]]), strict=True
        ):
            assert_allclose(np.column_stack(artist.get_data()), expected, atol=1e-12)

        samples_3d = np.column_stack((samples_2d, [0.0, 1.0, 0.5]))
        figure = plt.figure()
        self.addCleanup(plt.close, figure)
        axes_3d = figure.add_subplot(projection="3d")
        artists_3d = plot_classifier_training_data_3d(
            axes_3d,
            _PlanarClassifier(),
            samples_3d,
            labels,
            support_vectors=samples_3d[[2]],
        )
        for artist, expected in zip(
            artists_3d,
            ([[1.0, 1.0, 1.0], [0.4, 0.6, 0.5]], [[0.0, 0.0, 0.0]], [[0.4, 0.6, 0.5]]),
            strict=True,
        ):
            assert_allclose(np.column_stack(artist.get_data_3d()), expected, atol=1e-12)

    def test_training_plot_option_precedence_and_support_coordinates(self) -> None:
        """Per-series styles override overall styles without moving support vectors.

        Support vectors are selected training points that define the fitted classifier
        boundary.
        """

        samples = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]])
        labels = np.array([False, True, True])
        support = np.array([[10.0, 20.0], [12.0, 23.0]])
        figure, axes = plt.subplots()
        self.addCleanup(plt.close, figure)
        true_artist, false_artist, support_artist = plot_classifier_training_data_2d(
            axes,
            _PlanarClassifier(),
            samples,
            labels,
            support_vectors=support,
            overall_options={"marker": "x"},
            true_options={"color": (0.25, 0.5, 0.75)},
            support_options={"markersize": 9},
        )
        assert_allclose(true_artist.get_xdata(), [1.0, 3.0])
        assert_allclose(false_artist.get_xdata(), [0.0])
        assert_allclose(support_artist.get_xdata(), [10.0, 12.0])
        assert_allclose(support_artist.get_ydata(), [20.0, 23.0])
        self.assertEqual(true_artist.get_marker(), "x")
        assert_allclose(true_artist.get_color(), [0.25, 0.5, 0.75])
        assert_allclose(support_artist.get_markersize(), 9, rtol=0.0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
