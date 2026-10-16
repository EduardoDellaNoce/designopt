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
from matplotlib.collections import Collection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import proj3d

from designopt.core.plotting import (
    save_figure,
)
from designopt.sso import plot_box, plot_intervals


class PlottingTests(unittest.TestCase):
    """Preserve box and interval geometry, supplied display options, and caller figure ownership."""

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

    def test_one_dimensional_box_preserves_endpoints_and_supplied_height(self) -> None:
        """The visible interval runs from two to five at the supplied height three."""
        _figure, axes = plt.subplots()
        artists = plot_box(axes, [[2.0], [5.0]], y_value=3.0, color="red")
        self.assertTrue(artists)
        self.assertTrue(all(artist.axes is axes for artist in artists))
        paths = []
        for artist in artists:
            if isinstance(artist, Line2D):
                paths.append(artist.get_xydata())
            elif isinstance(artist, (Patch, Collection)):
                rendered_paths = (
                    (artist.get_path(),) if isinstance(artist, Patch) else artist.get_paths()
                )
                for path in rendered_paths:
                    display = artist.get_transform().transform(path.vertices)
                    paths.append(axes.transData.inverted().transform(display))
        vertices = np.vstack(paths)
        np.testing.assert_allclose(vertices[:, 0].min(), 2.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(vertices[:, 0].max(), 5.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(vertices[:, 1], 3.0, rtol=0, atol=1e-12)

    def test_two_dimensional_box_preserves_rectangle_bounds(self) -> None:
        """Returned public line or patch paths retain the four rectangle corners.

        Patch transforms map unit paths to physical data coordinates before comparing geometry.
        """
        _figure, axes = plt.subplots()
        artists = plot_box(axes, [[1.0, 2.0], [4.0, 7.0]])
        self.assertTrue(artists)
        self.assertTrue(all(artist.axes is axes for artist in artists))
        paths = []
        for artist in artists:
            if isinstance(artist, Line2D):
                paths.append(artist.get_xydata())
            elif isinstance(artist, Patch):
                display = artist.get_transform().transform(artist.get_path().vertices)
                paths.append(axes.transData.inverted().transform(display))
                self.assertAlmostEqual(artist.get_facecolor()[-1], 0.0, delta=1e-12)
            elif isinstance(artist, Collection):
                for path in artist.get_paths():
                    display = artist.get_transform().transform(path.vertices)
                    paths.append(axes.transData.inverted().transform(display))
        vertices = np.vstack(paths)
        np.testing.assert_allclose(vertices.min(axis=0), [1.0, 2.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(vertices.max(axis=0), [4.0, 7.0], rtol=0, atol=1e-12)
        for corner in ([1.0, 2.0], [1.0, 7.0], [4.0, 2.0], [4.0, 7.0]):
            self.assertTrue(np.any(np.linalg.norm(vertices - corner, axis=1) < 1e-12))

    def test_three_dimensional_box_preserves_projected_corners_and_axes_bounds(self) -> None:
        """The supplied three-dimensional axes show every projected box corner.

        Perspective projection changes displayed coordinates. Apply the public axes projection
        to the eight literal corners, then compare public rendered paths with a tolerance.
        """
        figure = plt.figure()
        axes = figure.add_subplot(projection="3d")
        artists = plot_box(axes, [[1.0, 2.0, 3.0], [4.0, 7.0, 9.0]], alpha=0.25)
        self.assertTrue(artists)
        self.assertTrue(all(artist.axes is axes for artist in artists))
        for limits, lower, upper in (
            (axes.get_xlim(), 1.0, 4.0),
            (axes.get_ylim(), 2.0, 7.0),
            (axes.get_zlim(), 3.0, 9.0),
        ):
            self.assertLessEqual(limits[0], lower)
            self.assertGreaterEqual(limits[1], upper)
        figure.canvas.draw()
        paths = []
        for artist in artists:
            if hasattr(artist, "get_data_3d"):
                x, y, _ = proj3d.proj_transform(*artist.get_data_3d(), axes.get_proj())
                paths.append(np.column_stack((x, y)))
            elif isinstance(artist, Collection):
                for path in artist.get_paths():
                    display = artist.get_transform().transform(path.vertices)
                    paths.append(axes.transData.inverted().transform(display))
            elif isinstance(artist, Patch):
                display = artist.get_transform().transform(artist.get_path().vertices)
                paths.append(axes.transData.inverted().transform(display))
        vertices = np.vstack(paths)
        corners = np.array(
            [[1, 2, 3], [1, 2, 9], [1, 7, 3], [1, 7, 9], [4, 2, 3], [4, 2, 9], [4, 7, 3], [4, 7, 9]]
        )
        x, y, _ = proj3d.proj_transform(*corners.T, axes.get_proj())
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

    def test_interval_plot_rejects_geometry_outside_the_domain(self) -> None:
        """Intervals outside the supplied design space cannot be normalized as valid geometry."""
        _figure, axes = plt.subplots()
        with self.assertRaisesRegex(ValueError, "inside"):
            plot_intervals(
                axes,
                np.array([[0.0, 0.0], [2.0, 2.0]]),
                design_space_lower_bound=0.5,
                design_space_upper_bound=3.0,
            )

    def test_single_interval_plot_has_one_name_for_each_option(self) -> None:
        """Variable labels use ``variable_labels``; ``normalize`` alone selects normalization.

        Unknown keywords reach Matplotlib as line properties, which rejects them by name.
        """
        _figure, axes = plt.subplots()
        box = np.array([[0.0, 0.0], [1.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "variable_labels"):
            plot_intervals(axes, box, domain=box, labels=["a", "b"])
        with self.assertRaisesRegex(AttributeError, "normalize_intervals"):
            plot_intervals(axes, box, domain=box, normalize_intervals=False)  # type: ignore[call-arg]

    def test_interval_plot_rejects_labels_that_do_not_cover_every_variable(self) -> None:
        """A two-variable interval plot requires one supplied label for each variable."""
        _figure, axes = plt.subplots()
        with self.assertRaisesRegex(ValueError, "labels"):
            plot_intervals(
                axes,
                np.array([[0.0, 0.0], [1.0, 1.0]]),
                design_space_lower_bound=-1.0,
                design_space_upper_bound=2.0,
                variable_labels=["only one"],
            )
