"""Compatibility tests for geometry and engineering plotting entry points.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import numpy as np
from designopt.core.geometry import (
    Box,
    Ellipsoid,
    boundary_samples,
    circle_2d,
    closest_points_with_different_labels,
    compute_convex_hull,
    compute_design_space_grid_value,
    ellipse_2d,
    ellipsoid_3d,
    find_convex_hull_facet_normal_inside,
    find_facet_reference_point_normal,
    find_triangulation_facets,
    is_in_convex_hull_linear_programming,
    is_in_convex_hull_with_facet_normal,
    region_limit_line_search,
    select_max_distance,
    sort_min_distance,
    sphere_3d,
)
from designopt.core.plotting import (
    activate_graphics_object,
    color_palette_ibm,
    color_palette_okabe_ito,
    color_palette_tol,
    color_palette_tum_lpl,
    colormap_viridis,
    convert_base10hexcode_to_rgb,
    convert_color_name_or_hexcode_to_rgb,
    convert_hexcode_to_rgb,
    format_figure_text,
    is_hex_color,
    legend_valid,
    plot_circle_2d,
    plot_convex_hull_1d,
    plot_convex_hull_2d,
    plot_convex_hull_3d,
    plot_ellipse_2d,
    plot_ellipsoid_3d,
    plot_line_with_shaded_region,
    plot_sphere_3d,
    set_figure_size,
)
from designopt.truss.plotting import plot_truss_deformation, plot_truss_element_response
from matplotlib.figure import Figure


class GeometryCompatibilityTests(unittest.TestCase):
    """Verify tuple facades and the construct-or-evaluate overloads of the geometry factories."""

    def test_convex_hull_facades_preserve_membership_semantics(self) -> None:
        """Facet and LP compatibility paths agree for a square."""

        points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        query = np.array([[0.5, 0.5], [2.0, 0.5]])
        indices, measure = compute_convex_hull(points)
        self.assertAlmostEqual(measure, 1.0)
        references, normals, found_indices, found_measure = (
            find_convex_hull_facet_normal_inside(points)
        )
        np.testing.assert_array_equal(found_indices, indices)
        self.assertAlmostEqual(found_measure, measure)
        inside, score = is_in_convex_hull_with_facet_normal(references, normals, query)
        np.testing.assert_array_equal(inside, [True, False])
        self.assertLessEqual(score[0], 0.0)
        self.assertGreater(score[1], 0.0)
        lp_inside, lp_score = is_in_convex_hull_linear_programming(points, query)
        np.testing.assert_array_equal(lp_inside, inside)
        np.testing.assert_array_equal(lp_score, [-1.0, 1.0])

    def test_facet_reference_preference_and_triangulation_boundary(self) -> None:
        """Reference points and free facets use stable zero-based indices."""

        vertices = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
        facets = np.array([[0, 1], [1, 2]])
        references, normals = find_facet_reference_point_normal(
            vertices, facets, face_point_preference="vertex"
        )
        np.testing.assert_array_equal(references, vertices[[0, 1]])
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
        unique, free, boundary = find_triangulation_facets(np.array([[0, 1, 2], [1, 2, 3]]))
        self.assertEqual(unique.shape, (5, 2))
        self.assertEqual(int(np.count_nonzero(free)), 4)
        np.testing.assert_array_equal(boundary, [0, 1, 2, 3])

    def test_ellipse_functions_construct_or_evaluate(self) -> None:
        """The ellipse and circle factories also evaluate samples with a system-parameter vector."""

        geometry = ellipse_2d([0.0, 0.0], [2.0, 1.0])
        self.assertIsInstance(geometry, Ellipsoid)
        response = ellipse_2d(
            np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]),
            [0.0, 0.0, 2.0, 1.0, 0.0],
        )
        np.testing.assert_allclose(response, [0.0, 1.0, 4.0])
        circle_response = circle_2d(np.array([[0.0, 0.0], [2.0, 0.0]]), [0.0, 0.0, 2.0])
        np.testing.assert_allclose(circle_response, [0.0, 1.0])

    def test_ellipsoid_geometry_covers_rotations_boundaries_and_validation(self) -> None:
        """Ellipsoid factories preserve omitted rotations and inclusive boundaries."""

        geometry = ellipsoid_3d([1.0, 2.0, 3.0], [2.0, 3.0, 4.0], 0.2, 0.3, 0.4)
        self.assertIsInstance(geometry, Ellipsoid)
        assert isinstance(geometry, Ellipsoid)
        boundary = geometry.center + geometry.rotation @ np.array([2.0, 0.0, 0.0])
        inside, score = geometry.classify([geometry.center, boundary])
        np.testing.assert_array_equal(inside, [True, True])
        np.testing.assert_allclose(score, [-1.0, 0.0], atol=1e-12)
        self.assertEqual(geometry.dimension, 3)
        np.testing.assert_allclose(
            geometry.quadratic_form,
            geometry.rotation
            @ np.diag(1.0 / geometry.semi_axes**2)
            @ geometry.rotation.T,
        )

        points = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 3.0]])
        for parameters in (
            [1.0, 2.0, 3.0, 2.0, 3.0, 4.0],
            [1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 0.0],
            [1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 0.0, 0.0],
            [1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0],
        ):
            np.testing.assert_allclose(ellipsoid_3d(points, parameters), [0.0, 1.0])
        np.testing.assert_allclose(
            sphere_3d(points, [1.0, 2.0, 3.0, 2.0]),
            [0.0, 1.0],
        )
        with self.assertRaisesRegex(ValueError, "positive"):
            ellipse_2d([0.0, 0.0], [1.0, 0.0])
        with self.assertRaisesRegex(ValueError, "orthonormal"):
            Ellipsoid(np.zeros(2), np.ones(2), np.ones((2, 2)))
        with self.assertRaisesRegex(ValueError, "sample width"):
            geometry.normalized_radius_squared([[0.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "tolerance"):
            geometry.classify([[1.0, 2.0, 3.0]], tolerance=-1.0)

    def test_design_space_grid_supports_fixed_variables_and_two_outputs(self) -> None:
        """Structured grid results retain complete designs and both outputs."""

        grid, data = compute_design_space_grid_value(
            lambda samples: (samples[:, 0] + samples[:, 2], samples[:, 0] - samples[:, 2]),
            Box(np.zeros(3), np.ones(3)),
            number_points=(3, 2),
            fixed_variables=[np.nan, 0.25, np.nan],
            is_constraint_function=True,
        )
        self.assertIsInstance(grid, tuple)
        assert isinstance(grid, tuple)
        self.assertEqual(grid[0].shape, (2, 3, 3))
        self.assertEqual(data.points_evaluated.shape, (6, 3))
        np.testing.assert_allclose(data.points_evaluated[:, 1], 0.25)

    def test_grid_single_output_constraint_has_empty_equality_channel(self) -> None:
        """A conventional inequality-only constraint remains plottable."""

        grid, data = compute_design_space_grid_value(
            lambda samples, *, limit: samples[:, 0] - limit,
            Box(np.array([0.0]), np.array([1.0])),
            number_points=3,
            is_constraint_function=True,
            constraint_options={"limit": 0.5},
        )
        self.assertIsInstance(grid, tuple)
        assert isinstance(grid, tuple)
        self.assertEqual(grid[0].shape, (3, 2))
        self.assertEqual(grid[1].shape, (3, 1))
        np.testing.assert_allclose(grid[0][:, 1], [-0.5, 0.0, 0.5])
        assert data.secondary_function_values is not None
        self.assertEqual(data.secondary_function_values.shape, (3, 0))

    def test_grid_objective_binds_options_and_preserves_metadata(self) -> None:
        """Objective callback options and evaluation metadata are retained."""

        marker = {"source": "objective"}

        def objective(samples: np.ndarray, *, scale: float) -> tuple[np.ndarray, object]:
            return scale * samples[:, 0] ** 2, marker

        grid, data = compute_design_space_grid_value(
            objective,
            Box(np.array([0.0]), np.array([2.0])),
            number_points=3,
            is_objective_function=True,
            objective_options={"scale": 2.0},
        )
        assert isinstance(grid, np.ndarray)
        np.testing.assert_allclose(grid[:, 1], [0.0, 2.0, 8.0])
        self.assertIs(data.evaluation_data, marker)

    def test_geometry_and_truss_plotters_return_owned_artists(self) -> None:
        """Plotting helpers add artists only to the supplied axes."""

        figure = Figure()
        axes = figure.subplots()
        points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        indices, _ = compute_convex_hull(points)
        self.assertIsNotNone(plot_convex_hull_2d(axes, points, indices))
        self.assertIsNotNone(plot_circle_2d(axes, [0.0, 0.0], 1.0, fill=False))
        self.assertIsNotNone(plot_ellipse_2d(axes, [0.0, 0.0], [2.0, 1.0], fill=False))
        line, region = plot_line_with_shaded_region(axes, [0, 1], [1, 2], [0.1, 0.2])
        self.assertIsNotNone(line)
        self.assertIsNotNone(region)
        positions = np.array([[0.0, 0.0], [1.0, 0.0]])
        connectivity = np.array([[0, 1]])
        undeformed, deformed = plot_truss_deformation(
            axes,
            positions,
            connectivity,
            node_displacements=np.array([[0.0, 0.0], [0.1, 0.0]]),
        )
        self.assertIsNotNone(undeformed)
        self.assertIsNotNone(deformed)
        self.assertIsNotNone(
            plot_truss_element_response(axes, positions, connectivity, np.array([3.0]))
        )

    def test_all_geometry_plot_dimensions_create_owned_native_artists(self) -> None:
        """One- and three-dimensional hull and ellipsoid plots retain their geometry."""

        figure = Figure()
        axes_1d = figure.add_subplot(131)
        line = plot_convex_hull_1d(axes_1d, [[0.0], [2.0]], [[0], [1]])
        np.testing.assert_allclose(line.get_xdata(), [0.0, 2.0])

        axes_3d = figure.add_subplot(132, projection="3d")
        points = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        hull = plot_convex_hull_3d(axes_3d, points, [[0, 1, 2], [0, 1, 3]])
        self.assertIn(hull, axes_3d.collections)
        surface = plot_ellipsoid_3d(
            axes_3d,
            [0.0, 0.0, 0.0],
            [2.0, 1.0, 0.5],
            resolution=8,
            alpha=0.2,
        )
        self.assertIn(surface, axes_3d.collections)
        sphere = plot_sphere_3d(axes_3d, [0.0, 0.0, 0.0], 1.0, resolution=8)
        self.assertIn(sphere, axes_3d.collections)
        with self.assertRaisesRegex(ValueError, "resolution"):
            plot_ellipsoid_3d(axes_3d, np.zeros(3), np.ones(3), resolution=3)

    def test_region_distance_selection_and_line_search_cover_boundary_cases(self) -> None:
        """Distance and boundary helpers retain metric, uniqueness, and stopping contracts."""

        samples = np.array([[0.0], [1.0], [3.0], [4.0]])
        labels = np.array([False, False, True, True])
        np.testing.assert_array_equal(
            closest_points_with_different_labels(samples, labels),
            [False, True, True, False],
        )
        self.assertTrue(np.all(boundary_samples(samples, labels)[[1, 2]]))
        self.assertFalse(np.any(boundary_samples(samples, np.ones(4, dtype=bool))))
        selected = select_max_distance(
            [[0.0, 0.0]],
            [[0.5, 0.0], [1.0, 0.0], [0.0, 2.0]],
            3,
        )
        self.assertEqual(len(np.unique(selected)), 3)
        self.assertEqual(select_max_distance([[0.0]], [[1.0]], 0).size, 0)
        order, path = sort_min_distance([[0.0], [4.0], [1.0]], n_initial_points=3)
        np.testing.assert_array_equal(np.sort(order), [0, 1, 2])
        self.assertEqual(path[0], 0.0)
        single_order, single_path = sort_min_distance([[2.0]])
        np.testing.assert_array_equal(single_order, [0])
        np.testing.assert_array_equal(single_path, [0.0])

        space = Box(np.array([0.0]), np.array([1.0]))
        inside, outside = region_limit_line_search(
            lambda points: points[:, 0] <= 0.6,
            [[0.2]],
            [[1.0]],
            space,
            max_iterations=12,
            first_search="linear",
            tolerance=1e-3,
        )
        self.assertLessEqual(inside[0], 0.4)
        assert outside is not None
        self.assertGreaterEqual(outside[0], 0.4)
        zero, absent = region_limit_line_search(None, [[0.2]], [[0.0]], space)
        np.testing.assert_array_equal(zero, [0.0])
        self.assertIsNone(absent)
        with self.assertRaisesRegex(ValueError, "positive and finite"):
            region_limit_line_search(None, [[0.2]], [[1.0]], space, tolerance=np.inf)

    def test_figure_helpers_are_local_and_validate_legend_entries(self) -> None:
        """Figure formatting and sizing do not mutate application-global defaults."""

        figure = Figure()
        axes = figure.subplots()
        (line,) = axes.plot([0, 1], [0, 1])
        self.assertIs(activate_graphics_object(axes), axes)
        self.assertIs(format_figure_text(figure, use_minimum_font_size=False), figure)
        legend = legend_valid(axes, [None, line], ["ignored", "line"])
        self.assertIsNotNone(legend)
        self.assertIs(set_figure_size(figure, [10, 5], units="centimeters"), figure)
        np.testing.assert_allclose(figure.get_size_inches(), np.array([10, 5]) / 2.54)

    def test_color_palettes_and_converters(self) -> None:
        """Named palettes, hexadecimal widths, and colormaps return normalized RGB."""

        np.testing.assert_allclose(
            color_palette_ibm("blue"), np.array([[100, 143, 255]]) / 255
        )
        np.testing.assert_allclose(
            color_palette_okabe_ito("orange"), np.array([[230, 159, 0]]) / 255
        )
        np.testing.assert_allclose(
            color_palette_tum_lpl("TUM-blue"), np.array([[0, 101, 189]]) / 255
        )
        np.testing.assert_allclose(
            color_palette_tol(["blue", "red"]),
            np.array([[68, 119, 170], [238, 102, 119]]) / 255,
        )
        np.testing.assert_allclose(
            color_palette_tol([0, 12], "sunset"),
            np.array([[54, 75, 154], [54, 75, 154]]) / 255,
        )
        self.assertEqual(color_palette_tol(palette_type="smooth-rainbow").shape, (35, 3))
        self.assertTrue(is_hex_color("#FF8000"))
        self.assertFalse(is_hex_color("#FFFF"))
        np.testing.assert_allclose(convert_hexcode_to_rgb("#FF8000"), [[1, 128 / 255, 0]])
        np.testing.assert_allclose(convert_base10hexcode_to_rgb(255), [1, 0, 0])
        np.testing.assert_allclose(
            convert_color_name_or_hexcode_to_rgb(["red", "00FF00"]),
            [[1, 0, 0], [0, 1, 0]],
        )
        self.assertEqual(colormap_viridis(number_levels=5).shape, (5, 3))
        self.assertEqual(colormap_viridis("rocket", 7).shape, (7, 3))
        self.assertEqual(colormap_viridis("mako", 9).shape, (9, 3))


if __name__ == "__main__":
    unittest.main()
