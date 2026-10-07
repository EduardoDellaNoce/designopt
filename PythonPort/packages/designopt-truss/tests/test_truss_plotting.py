"""Test two-dimensional and three-dimensional truss plots.

Inspect public coordinates, colors, line widths, and labels for controlled geometry. Projected
coordinates provide observable checks for three-dimensional line collections.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from typing import Any, cast

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D

from designopt.truss.plotting import plot_truss_deformation, plot_truss_element_response


class TrussPlottingTests(unittest.TestCase):
    """Verify geometry, scaling, styling, annotations, and validation."""

    def _assert_projected_geometry(
        self,
        figure: Figure,
        axes: Axes3D,
        collection: Line3DCollection,
        expected_segments: np.ndarray,
    ) -> None:
        """Check known three-dimensional endpoints through two independent public projections.

        A camera maps three-dimensional endpoints to the two-dimensional rendered view. This
        mapping is projection. Two views expose incorrect coordinates that one view could hide
        through overlapping endpoints.
        """
        endpoints = expected_segments.reshape(-1, 3)
        for elevation, azimuth in ((21.0, -37.0), (53.0, 47.0)):
            with self.subTest(elevation=elevation, azimuth=azimuth):
                axes.view_init(elev=elevation, azim=azimuth)
                FigureCanvasAgg(figure).draw()
                x, y, _ = proj3d.proj_transform(
                    endpoints[:, 0], endpoints[:, 1], endpoints[:, 2], axes.get_proj()
                )
                projected = np.column_stack((x, y)).reshape(-1, 2, 2)
                # get_segments exposes the drawn 2D projection, not original 3D
                # storage. Undirected endpoints may be returned in either order.
                observed = [sorted(map(tuple, segment)) for segment in collection.get_segments()]
                expected = [sorted(map(tuple, segment)) for segment in projected]
                np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=1e-12)

    def test_deformation_scales_width_geometry_options_and_bar_numbers(self) -> None:
        """Verify undeformed and deformed style options override shared styles for each element."""

        figure = Figure()
        self.addCleanup(figure.clear)
        axes = figure.subplots()
        positions = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
        connectivity = np.array([[0, 1], [1, 2]])
        displacements = np.array([[0.0, 0.0], [0.1, 0.2], [0.2, 0.3]])

        undeformed, deformed = plot_truss_deformation(
            axes,
            positions,
            connectivity,
            node_displacements=displacements,
            cross_section_areas=[1.0, 3.0],
            deformation_scale=2.0,
            minimum_linewidth=1.0,
            maximum_linewidth=3.0,
            truss_options={"marker": "s", "markersize": 4.0},
            undeformed_options={"color": "red"},
            deformed_options={"color": "green"},
            show_bar_numbers=True,
            bar_number_options={"color": "magenta"},
        )

        self.assertIsNotNone(deformed)
        assert deformed is not None
        np.testing.assert_allclose(undeformed.get_linewidths(), [1.0, 3.0])
        np.testing.assert_allclose(deformed.get_linewidths(), [1.0, 3.0])
        np.testing.assert_allclose(undeformed.get_segments()[1], [[1.0, 0.0], [1.0, 1.0]])
        np.testing.assert_allclose(deformed.get_segments()[1], [[1.2, 0.4], [1.4, 1.6]])
        np.testing.assert_allclose(undeformed.get_colors()[0], [1.0, 0.0, 0.0, 1.0])
        np.testing.assert_allclose(deformed.get_colors()[0], [0.0, 128.0 / 255.0, 0.0, 1.0])
        for midpoint in ([0.5, 0.0], [1.0, 0.5]):
            annotations = [
                text
                for text in axes.texts
                if np.allclose(text.get_position(), midpoint, rtol=1e-12, atol=1e-12)
            ]
            self.assertTrue(annotations)
            for text in annotations:
                self.assertTrue(text.get_text().strip())
                self.assertEqual(text.get_color(), "magenta")

    def test_deformation_supports_three_dimensional_segments_and_labels(self) -> None:
        """Verify three-dimensional axes receive matching element lines and midpoint labels."""

        figure = Figure()
        self.addCleanup(figure.clear)
        axes = figure.add_subplot(projection="3d")
        positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 2.0]])
        connectivity = np.array([[0, 1], [1, 2]])

        undeformed, deformed = plot_truss_deformation(
            axes,
            positions,
            connectivity,
            truss_options={"marker": "none"},
            show_bar_numbers=True,
        )

        self.assertIsInstance(undeformed, Line3DCollection)
        self.assertIsNone(deformed)
        self._assert_projected_geometry(
            figure,
            cast(Axes3D, axes),
            cast(Line3DCollection, undeformed),
            np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]], [[1.0, 0.0, 1.0], [1.0, 1.0, 2.0]]]),
        )
        for midpoint in ([0.5, 0.0, 0.5], [1.0, 0.5, 1.5]):
            annotations = [
                text
                for text in axes.texts
                if np.allclose(cast(Any, text).get_position_3d(), midpoint, rtol=1e-12, atol=1e-12)
            ]
            self.assertTrue(annotations)
            self.assertTrue(all(text.get_text().strip() for text in annotations))

    def test_element_response_maps_three_dimensional_colors_and_widths(self) -> None:
        """Verify response extrema map to color-scale extrema and the plot includes a colorbar."""

        figure = Figure()
        self.addCleanup(figure.clear)
        axes = figure.add_subplot(projection="3d")
        positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 2.0]])
        connectivity = np.array([[0, 1], [1, 2]])
        response = np.array([-1.0, 1.0])
        colors = ListedColormap([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])

        collection = plot_truss_element_response(
            axes,
            positions,
            connectivity,
            response,
            cross_section_areas=[1.0, 3.0],
            minimum_linewidth=1.0,
            maximum_linewidth=3.0,
            plot_options={"marker": "x", "cmap": colors},
        )

        self.assertIsInstance(collection, Line3DCollection)
        self._assert_projected_geometry(
            figure,
            cast(Axes3D, axes),
            cast(Line3DCollection, collection),
            np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]], [[1.0, 0.0, 1.0], [1.0, 1.0, 2.0]]]),
        )
        np.testing.assert_allclose(collection.get_linewidths(), [1.0, 3.0])
        np.testing.assert_allclose(collection.get_array(), [-1.0, 1.0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            collection.get_colors()[:, :3], [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
        )
        np.testing.assert_allclose(collection.get_clim(), [-1.0, 1.0])
        self.assertIsNotNone(collection.colorbar)
        self.assertIn(collection.colorbar.ax, figure.axes)

    def test_constant_scales_are_finite_and_direct_options_remain_supported(self) -> None:
        """Verify constant areas and responses use finite limits and accept direct style options."""

        figure = Figure()
        self.addCleanup(figure.clear)
        axes = figure.subplots()
        collection = plot_truss_element_response(
            axes,
            [[0.0, 0.0], [1.0, 0.0]],
            [[0, 1]],
            [7.0],
            cross_section_areas=1.0,
            minimum_linewidth=0.5,
            maximum_linewidth=2.0,
            show_colorbar=False,
            linewidth=4.0,
            marker="none",
        )

        np.testing.assert_allclose(collection.get_linewidths(), [4.0])
        lower, upper = collection.get_clim()
        self.assertLess(lower, 7.0)
        self.assertGreater(upper, 7.0)
        self.assertTrue(np.isfinite([lower, upper]).all())
        self.assertIsNone(collection.colorbar)

    def test_origin_based_width_scaling_is_proportional_to_cross_section_area(self) -> None:
        """Verify omitted minimum width maps area from a zero-area, zero-width origin."""

        figure = Figure()
        self.addCleanup(figure.clear)
        axes = figure.subplots()
        collection = plot_truss_element_response(
            axes,
            [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
            [[0, 1], [1, 2]],
            [0.0, 1.0],
            cross_section_areas=[1.0, 3.0],
            maximum_linewidth=3.0,
            show_colorbar=False,
            marker="none",
        )

        np.testing.assert_allclose(collection.get_linewidths(), [1.0, 3.0])

    def test_invalid_plot_inputs_raise_clear_errors(self) -> None:
        """Verify plot inputs reject invalid dimensions, axes, connectivity, areas, displacements,
        and responses.
        """

        figure = Figure()
        self.addCleanup(figure.clear)
        axes_2d = figure.add_subplot(121)
        axes_3d = figure.add_subplot(122, projection="3d")
        with self.assertRaisesRegex(ValueError, "dimensional"):
            plot_truss_deformation(axes_2d, [[0, 0, 0], [1, 0, 0]], [[0, 1]])
        with self.assertRaisesRegex(ValueError, "dimensional"):
            plot_truss_deformation(axes_3d, [[0, 0], [1, 0]], [[0, 1]])
        with self.assertRaisesRegex(ValueError, "node_positions"):
            plot_truss_deformation(axes_2d, [[0], [1]], [[0, 1]])
        with self.assertRaisesRegex(ValueError, "connectivity"):
            plot_truss_deformation(axes_2d, [[0, 0], [1, 0]], [[0, 0.5]])
        with self.assertRaisesRegex(ValueError, "cross_section_areas"):
            plot_truss_deformation(
                axes_2d,
                [[0, 0], [1, 0]],
                [[0, 1]],
                cross_section_areas=[1.0, 2.0],
            )
        with self.assertRaisesRegex(ValueError, "cross_section_areas"):
            plot_truss_deformation(
                axes_2d,
                [[0, 0], [1, 0]],
                [[0, 1]],
                cross_section_areas=-1.0,
            )
        with self.assertRaisesRegex(ValueError, "node_displacements"):
            plot_truss_deformation(
                axes_2d,
                [[0, 0], [1, 0]],
                [[0, 1]],
                node_displacements=[[0, 0]],
            )
        with self.assertRaisesRegex(ValueError, "element_response"):
            plot_truss_element_response(
                axes_2d,
                [[0, 0], [1, 0]],
                [[0, 1]],
                [1.0, 2.0],
                show_colorbar=False,
            )


if __name__ == "__main__":
    unittest.main()
