"""Behavioral tests for two- and three-dimensional truss plots.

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
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from designopt.truss.plotting import plot_truss_deformation, plot_truss_element_response


class TrussPlottingTests(unittest.TestCase):
    """Verify geometry, scaling, styling, annotations, and validation."""

    def test_deformation_scales_width_geometry_options_and_bar_numbers(self) -> None:
        """Shared styles yield to state-specific overrides on every element."""

        figure = Figure()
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
        self.assertEqual({text.get_text() for text in axes.texts}, {"1", "2"})
        self.assertTrue(all(text.get_color() == "magenta" for text in axes.texts))

    def test_deformation_supports_three_dimensional_segments_and_labels(self) -> None:
        """A three-dimensional axes receives native 3D line and text artists."""

        figure = Figure()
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
        FigureCanvasAgg(figure).draw()
        self.assertTrue(
            any(np.ptp(segment, axis=0).max() > 0 for segment in undeformed.get_segments())
        )
        annotations = {text.get_text(): text for text in axes.texts}
        self.assertEqual(set(annotations), {"1", "2"})
        np.testing.assert_allclose(cast(Any, annotations["2"]).get_position_3d(), [1.0, 0.5, 1.5])

    def test_element_response_maps_three_dimensional_colors_and_widths(self) -> None:
        """Response endpoints map to colormap endpoints and create a colorbar."""

        figure = Figure()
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
        FigureCanvasAgg(figure).draw()
        self.assertTrue(
            any(np.ptp(segment, axis=0).max() > 0 for segment in collection.get_segments())
        )
        np.testing.assert_allclose(collection.get_linewidths(), [1.0, 3.0])
        np.testing.assert_allclose(collection.to_rgba(response)[:, :3], colors.colors)
        np.testing.assert_allclose(collection.get_clim(), [-1.0, 1.0])
        self.assertIsNotNone(collection.colorbar)
        self.assertIn(collection.colorbar.ax, figure.axes)

    def test_constant_scales_are_finite_and_direct_options_remain_supported(self) -> None:
        """Constant areas/responses use finite limits and legacy keyword styles."""

        figure = Figure()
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
        """An omitted minimum maps areas relative to a zero-area origin."""

        figure = Figure()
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
        """Dimensions, axes, topology, areas, displacements, and responses validate."""

        figure = Figure()
        axes_2d = figure.add_subplot(121)
        axes_3d = figure.add_subplot(122, projection="3d")
        with self.assertRaisesRegex(ValueError, "three-dimensional axes"):
            plot_truss_deformation(axes_2d, [[0, 0, 0], [1, 0, 0]], [[0, 1]])
        with self.assertRaisesRegex(ValueError, "two-dimensional axes"):
            plot_truss_deformation(axes_3d, [[0, 0], [1, 0]], [[0, 1]])
        with self.assertRaisesRegex(ValueError, "two or three columns"):
            plot_truss_deformation(axes_2d, [[0], [1]], [[0, 1]])
        with self.assertRaisesRegex(ValueError, "zero-based node pairs"):
            plot_truss_deformation(axes_2d, [[0, 0], [1, 0]], [[0, 0.5]])
        with self.assertRaisesRegex(ValueError, "one value per element"):
            plot_truss_deformation(
                axes_2d,
                [[0, 0], [1, 0]],
                [[0, 1]],
                cross_section_areas=[1.0, 2.0],
            )
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            plot_truss_deformation(
                axes_2d,
                [[0, 0], [1, 0]],
                [[0, 1]],
                cross_section_areas=-1.0,
            )
        with self.assertRaisesRegex(ValueError, "match"):
            plot_truss_deformation(
                axes_2d,
                [[0, 0], [1, 0]],
                [[0, 1]],
                node_displacements=[[0, 0]],
            )
        with self.assertRaisesRegex(ValueError, "one value per element"):
            plot_truss_element_response(
                axes_2d,
                [[0, 0], [1, 0]],
                [[0, 1]],
                [1.0, 2.0],
                show_colorbar=False,
            )


if __name__ == "__main__":
    unittest.main()
