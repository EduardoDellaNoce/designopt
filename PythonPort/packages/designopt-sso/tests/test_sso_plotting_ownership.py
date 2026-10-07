"""Test plotting and figure exports without showing figures.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from designopt.core.plotting import (
    save_figure,
)
from designopt.sso import plot_box, plot_intervals


class PlottingTests(unittest.TestCase):
    """Check the public behavior provided by this package."""

    def setUp(self) -> None:
        """Retain figures owned by the caller or another controlled test example."""
        self.original_figures = set(plt.get_fignums())

    def tearDown(self) -> None:
        """Close only figures created by this test.

        Cleanup performed after a test is teardown. Preserve earlier caller figures so this test
        does not alter unrelated state.
        """
        for number in set(plt.get_fignums()) - self.original_figures:
            plt.close(number)

    def test_box_artist_and_save(self) -> None:
        """Saving a plotted box writes both requested image formats."""
        figure, axes = plt.subplots()
        plot_box(axes, np.array([[0.0, 0.0], [1.0, 2.0]]))
        with tempfile.TemporaryDirectory() as folder:
            created = save_figure(figure, Path(folder) / "box", formats=("png", "svg"))
            self.assertEqual({path.suffix for path in created}, {".png", ".svg"})
            self.assertTrue(all(path.stat().st_size > 0 for path in created))

    def test_box_dimension_renderers_preserve_geometry_and_options(self) -> None:
        """One-, two-, and three-dimensional boxes use line or patch geometry."""

        figure = plt.figure()
        axes_1d = figure.add_subplot(131)
        (line,) = plot_box(
            axes_1d,
            np.array([[2.0], [5.0]]),
            y_value=3.0,
            color="red",
        )
        np.testing.assert_allclose(line.get_xdata(), [2.0, 5.0])
        np.testing.assert_allclose(line.get_ydata(), [3.0, 3.0])

        axes_2d = figure.add_subplot(132)
        (rectangle,) = plot_box(axes_2d, np.array([[1.0, 2.0], [4.0, 7.0]]))
        np.testing.assert_allclose(rectangle.get_xy(), [1.0, 2.0])
        self.assertAlmostEqual(rectangle.get_width(), 3.0, delta=1e-12)
        self.assertAlmostEqual(rectangle.get_height(), 5.0, delta=1e-12)
        self.assertAlmostEqual(rectangle.get_facecolor()[-1], 0.0, delta=1e-12)

        axes_3d = figure.add_subplot(133, projection="3d")
        (collection,) = plot_box(
            axes_3d,
            np.array([[1.0, 2.0, 3.0], [4.0, 7.0, 9.0]]),
            alpha=0.25,
        )
        self.assertIsInstance(collection, Poly3DCollection)
        self.assertIn(collection, axes_3d.collections)
        self.assertLessEqual(axes_3d.get_xlim()[0], 1.0)
        self.assertGreaterEqual(axes_3d.get_xlim()[1], 4.0)
        self.assertLessEqual(axes_3d.get_ylim()[0], 2.0)
        self.assertGreaterEqual(axes_3d.get_ylim()[1], 7.0)
        self.assertLessEqual(axes_3d.get_zlim()[0], 3.0)
        self.assertGreaterEqual(axes_3d.get_zlim()[1], 9.0)
        figure.canvas.draw()
        # Public polygon paths retain the projections of all eight box corners.
        corners = np.array(
            [
                [1, 2, 3],
                [1, 2, 9],
                [1, 7, 3],
                [1, 7, 9],
                [4, 2, 3],
                [4, 2, 9],
                [4, 7, 3],
                [4, 7, 9],
            ]
        )
        x, y, _ = proj3d.proj_transform(*corners.T, axes_3d.get_proj())
        vertices = np.vstack([path.vertices for path in collection.get_paths()])
        for point in np.column_stack((x, y)):
            self.assertTrue(np.any(np.linalg.norm(vertices - point, axis=1) < 1e-10))

    def test_design_interval_plot_applies_supplied_options(self) -> None:
        """Intervals show design ranges, corridor lines, values, and variable labels."""

        _figure, axes = plt.subplots()
        artists = plot_intervals(
            axes,
            np.array([[2.0, 12.0], [8.0, 18.0]]),
            design_space_lower_bound=[0.0, 10.0],
            design_space_upper_bound=[10.0, 20.0],
            variable_labels=["length", "width"],
            corridor_options={"color": "purple"},
            design_intervals_options={"color": "cyan"},
            text_formatting="%.1f",
        )
        self.assertTrue(artists)
        purple_lines = [line for line in axes.lines if line.get_color() == "purple"]
        self.assertTrue(purple_lines)
        purple_y_data = [line.get_ydata() for line in purple_lines]
        self.assertTrue(any(np.allclose(values, [0.2, 0.2]) for values in purple_y_data))
        self.assertTrue(any(np.allclose(values, [0.8, 0.8]) for values in purple_y_data))
        self.assertEqual(
            [label.get_text() for label in axes.get_xticklabels()],
            ["length", "width"],
        )
        interval_lines = [line for line in axes.lines if line.get_color() == "cyan"]
        self.assertTrue(interval_lines)
        for position in axes.get_xticks():
            self.assertTrue(
                any(
                    np.allclose(line.get_xdata(), [position, position], rtol=0, atol=1e-12)
                    and np.allclose(line.get_ydata(), [0.2, 0.8], rtol=0, atol=1e-12)
                    for line in interval_lines
                )
            )

        with self.assertRaisesRegex(ValueError, "inside"):
            plot_intervals(
                axes,
                np.array([[0.0, 0.0], [2.0, 2.0]]),
                design_space_lower_bound=0.5,
                design_space_upper_bound=3.0,
            )
        with self.assertRaisesRegex(ValueError, "labels"):
            plot_intervals(
                axes,
                np.array([[0.0, 0.0], [1.0, 1.0]]),
                design_space_lower_bound=-1.0,
                design_space_upper_bound=2.0,
                variable_labels=["only one"],
            )
