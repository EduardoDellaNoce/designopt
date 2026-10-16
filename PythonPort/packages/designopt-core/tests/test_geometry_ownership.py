"""Check geometric queries and plotting through the public entry points.

Literal boundary points and rendered anchors verify geometry without reading private Matplotlib
storage.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import numpy as np
from matplotlib import rcParams
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d

from designopt.core.geometry import (
    Box,
    Ellipsoid,
    circle_2d,
    compute_convex_hull,
    ellipse_2d,
    ellipsoid_3d,
    find_convex_hull_facet_normal_inside,
    find_facet_reference_point_normal,
    find_triangulation_facets,
    is_in_convex_hull_linear_programming,
    is_in_convex_hull_with_facet_normal,
    sphere_3d,
)
from designopt.core.grid import compute_design_space_grid_value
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
from designopt.core.regions import (
    boundary_samples,
    closest_points_with_different_labels,
    region_limit_line_search,
    select_max_distance,
    sort_min_distance,
)


def _assert_rendered_points(axes: object, artist: object, points: object) -> None:
    """Check known world-space anchors in the public, drawn 3-D polygon paths.

    Mapping world coordinates to the two-dimensional drawn view is projection. Projection through
    the owning axes makes an incorrect third coordinate observable without depending on
    Matplotlib's private 3-D storage.
    """
    FigureCanvasAgg(axes.figure).draw()
    vertices = np.vstack([path.vertices for path in artist.get_paths()])
    world = np.asarray(points, dtype=float)
    x, y, _ = proj3d.proj_transform(*world.T, axes.get_proj())
    for projected in np.column_stack((x, y)):
        assert np.any(np.linalg.norm(vertices - projected, axis=1) < 1e-10)


class GeometryCompatibilityTests(unittest.TestCase):
    """Check tuple-returning entry points and geometric response calls."""

    def test_convex_hull_facades_preserve_membership_semantics(self) -> None:
        """Check that facet and linear-programming (LP) membership agree for a square."""

        points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        query = np.array([[0.5, 0.5], [2.0, 0.5]])
        indices, measure = compute_convex_hull(points)
        self.assertAlmostEqual(measure, 1.0)
        references, normals, found_indices, found_measure = find_convex_hull_facet_normal_inside(
            points
        )
        expected_edges = {frozenset(edge) for edge in ((0, 1), (1, 2), (2, 3), (3, 0))}
        self.assertEqual({frozenset(edge) for edge in indices}, expected_edges)
        self.assertEqual({frozenset(edge) for edge in found_indices}, expected_edges)
        self.assertAlmostEqual(found_measure, measure)
        inside, score = is_in_convex_hull_with_facet_normal(references, normals, query)
        np.testing.assert_array_equal(inside, [True, False])
        self.assertLessEqual(score[0], 0.0)
        self.assertGreater(score[1], 0.0)
        lp_inside, lp_score = is_in_convex_hull_linear_programming(points, query)
        np.testing.assert_array_equal(lp_inside, inside)
        np.testing.assert_allclose(lp_score, [-1.0, 1.0], rtol=1e-12, atol=1e-12)

    def test_facet_reference_preference_and_triangulation_boundary(self) -> None:
        """Reference points and free facets use stable indices starting at zero for the first
        vertex.
        """

        vertices = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
        facets = np.array([[0, 1], [1, 2]])
        references, normals = find_facet_reference_point_normal(
            vertices, facets, face_point_preference="vertex"
        )
        np.testing.assert_allclose(references, [[0.0, 0.0], [1.0, 0.0]], atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
        unique, free, boundary = find_triangulation_facets(np.array([[0, 1, 2], [1, 2, 3]]))
        self.assertEqual(unique.shape, (5, 2))
        self.assertEqual(int(np.count_nonzero(free)), 4)
        np.testing.assert_array_equal(boundary, [0, 1, 2, 3])

    def test_ellipse_and_circle_radii_follow_their_semi_axes(self) -> None:
        """Squared normalized radii are (x/a)**2 + (y/b)**2 for an axis-aligned ellipse."""

        points = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        np.testing.assert_allclose(
            ellipse_2d([0.0, 0.0], [2.0, 1.0]).normalized_radius_squared(points),
            [0.0, 1.0, 4.0],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            circle_2d([0.0, 0.0], 2.0).normalized_radius_squared(points[:2]),
            [0.0, 1.0],
            atol=1e-12,
        )

    def test_factories_reject_a_packed_parameter_vector(self) -> None:
        """The packed call form (samples, parameter vector) is invalid geometry."""

        points = np.array([[0.0, 0.0], [2.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "center"):
            ellipse_2d(points, [0.0, 0.0, 2.0, 1.0, 0.0])
        with self.assertRaisesRegex(ValueError, "radius"):
            circle_2d(points, [0.0, 0.0, 2.0])
        with self.assertRaisesRegex(ValueError, "center"):
            ellipsoid_3d(np.zeros((2, 3)), [1.0, 2.0, 3.0, 2.0, 3.0, 4.0])
        with self.assertRaisesRegex(ValueError, "radius"):
            sphere_3d(np.zeros((2, 3)), [1.0, 2.0, 3.0, 2.0])

    def test_rotated_ellipsoid_preserves_independent_world_boundaries(self) -> None:
        """A right-angle rotation swaps the unequal world axes and preserves its boundary."""

        geometry = ellipsoid_3d([1.0, 2.0, 3.0], [2.0, 3.0, 4.0], 0, 0, np.pi / 2)
        inside, score = geometry.classify([[1, 2, 3], [1, 4, 3], [1, 6, 3]])
        np.testing.assert_array_equal(inside, [True, True, False])
        np.testing.assert_allclose(score, [-1.0, 0.0, 3.0], atol=1e-12)
        self.assertEqual(geometry.dimension, 3)
        np.testing.assert_allclose(
            geometry.quadratic_form,
            np.diag([1 / 9, 1 / 4, 1 / 16]),
            atol=1e-12,
        )

    def test_ellipsoid_and_sphere_default_to_zero_rotation(self) -> None:
        """Omitted angles give the axis-aligned surface: a semi-axis endpoint has radius one."""
        points = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 3.0]])
        np.testing.assert_allclose(
            ellipsoid_3d([1.0, 2.0, 3.0], [2.0, 3.0, 4.0]).normalized_radius_squared(points),
            [0.0, 1.0],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            sphere_3d([1.0, 2.0, 3.0], 2.0).normalized_radius_squared(points),
            [0.0, 1.0],
            atol=1e-12,
        )

    def test_ellipsoid_validation_rejects_invalid_geometry_and_query(self) -> None:
        """Invalid semi-axes, rotations, query widths and classification tolerances fail."""
        geometry = Ellipsoid(np.array([1, 2, 3]), np.ones(3), np.eye(3))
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
            role="constraint",
        )
        self.assertIsInstance(grid, tuple)
        assert isinstance(grid, tuple)
        self.assertEqual(grid[0].shape, (2, 3, 3))
        self.assertEqual(data.points_evaluated.shape, (6, 3))
        np.testing.assert_allclose(data.points_evaluated[:, 1], 0.25)
        rows = np.column_stack(
            (
                data.points_evaluated[:, [0, 2]],
                data.function_values,
                data.secondary_function_values,
            )
        )
        np.testing.assert_allclose(
            sorted(map(tuple, rows)),
            [
                (0, 0, 0, 0),
                (0, 1, 1, -1),
                (0.5, 0, 0.5, 0.5),
                (0.5, 1, 1.5, -0.5),
                (1, 0, 1, 1),
                (1, 1, 2, 0),
            ],
            atol=1e-12,
        )
        np.testing.assert_allclose(np.sort(grid[0][..., -1].ravel()), [0, 0.5, 1, 1, 1.5, 2])
        np.testing.assert_allclose(np.sort(grid[1][..., -1].ravel()), [-1, -0.5, 0, 0, 0.5, 1])

    def test_grid_single_output_constraint_has_empty_equality_channel(self) -> None:
        """A conventional inequality-only constraint remains plottable."""

        grid, data = compute_design_space_grid_value(
            lambda samples, *, limit: samples[:, 0] - limit,
            Box(np.array([0.0]), np.array([1.0])),
            number_points=3,
            role="constraint",
            callback_options={"limit": 0.5},
        )
        self.assertIsInstance(grid, tuple)
        assert isinstance(grid, tuple)
        self.assertEqual(grid[0].shape, (3, 2))
        self.assertEqual(grid[1].shape, (3, 1))
        np.testing.assert_allclose(grid[0][:, 1], [-0.5, 0.0, 0.5])
        assert data.secondary_function_values is not None
        self.assertEqual(data.secondary_function_values.shape, (3, 0))

    def test_grid_objective_binds_options_and_preserves_metadata(self) -> None:
        """Objective supplied function options and evaluation metadata are retained."""

        marker = {"source": "objective"}

        def objective(samples: np.ndarray, *, scale: float) -> tuple[np.ndarray, object]:
            return scale * samples[:, 0] ** 2, marker

        grid, data = compute_design_space_grid_value(
            objective,
            Box(np.array([0.0]), np.array([2.0])),
            number_points=3,
            role="objective",
            callback_options={"scale": 2.0},
        )
        assert isinstance(grid, np.ndarray)
        np.testing.assert_allclose(grid[:, 1], [0.0, 2.0, 8.0])
        self.assertIs(data.evaluation_data, marker)

    def test_geometry_plotters_return_owned_artists(self) -> None:
        """Plotting helpers add artists only to the supplied axes."""

        figure = Figure()
        self.addCleanup(figure.clear)
        axes = figure.subplots()
        points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        indices, _ = compute_convex_hull(points)
        hull = plot_convex_hull_2d(axes, points, indices)
        self.assertIs(hull.axes, axes)
        segments = np.asarray(hull.get_segments())
        np.testing.assert_allclose(
            np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1), 1.0, atol=1e-12
        )
        for edge in (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 0))):
            self.assertTrue(
                any(
                    np.allclose(segment, edge, rtol=1e-12, atol=1e-12)
                    or np.allclose(segment[::-1], edge, rtol=1e-12, atol=1e-12)
                    for segment in segments
                )
            )
        circle = plot_circle_2d(axes, [0.0, 0.0], 1.0, fill=False)
        ellipse = plot_ellipse_2d(axes, [0.0, 0.0], [2.0, 1.0], fill=False)
        self.assertIs(circle.axes, axes)
        self.assertIs(ellipse.axes, axes)
        np.testing.assert_allclose(np.sum(circle.get_xy() ** 2, axis=1), 1, atol=1e-12)
        np.testing.assert_allclose(np.sum((ellipse.get_xy() / [2, 1]) ** 2, axis=1), 1, atol=1e-12)
        line, region = plot_line_with_shaded_region(axes, [0, 1], [1, 2], [0.1, 0.2])
        self.assertIs(line.axes, axes)
        self.assertIs(region.axes, axes)
        np.testing.assert_allclose(line.get_xydata(), [[0, 1], [1, 2]], atol=1e-12)
        shaded = region.get_paths()[0].vertices
        for point in ([0, 0.9], [0, 1.1], [1, 1.8], [1, 2.2]):
            self.assertTrue(np.any(np.all(np.isclose(shaded, point, atol=1e-12), axis=1)))

    def test_all_geometry_plot_dimensions_create_owned_native_artists(self) -> None:
        """One- and three-dimensional hull and ellipsoid plots retain their geometry."""

        figure = Figure()
        self.addCleanup(figure.clear)
        axes_1d = figure.add_subplot(131)
        line = plot_convex_hull_1d(axes_1d, [[0.0], [2.0]], [[0], [1]])
        np.testing.assert_allclose(line.get_xdata(), [0.0, 2.0])

        axes_3d = figure.add_subplot(132, projection="3d")
        points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        hull = plot_convex_hull_3d(axes_3d, points, [[0, 1, 2], [0, 1, 3]])
        self.assertIn(hull, axes_3d.collections)
        _assert_rendered_points(axes_3d, hull, points)
        surface = plot_ellipsoid_3d(
            axes_3d,
            [0.0, 0.0, 0.0],
            [2.0, 1.0, 0.5],
            np.pi / 2,
            number_points=9,
            edgecolor="black",
        )
        self.assertIn(surface, axes_3d.collections)
        _assert_rendered_points(
            axes_3d, surface, [[2, 0, 0], [-2, 0, 0], [0, 0, 1], [0, -0.5, 0], [0, 0.5, 0]]
        )
        sphere = plot_sphere_3d(axes_3d, [0.0, 0.0, 0.0], 1.0, number_points=9)
        self.assertIn(sphere, axes_3d.collections)
        _assert_rendered_points(
            axes_3d, sphere, [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]]
        )
        with self.assertRaisesRegex(ValueError, "number_points"):
            plot_ellipsoid_3d(axes_3d, np.zeros(3), np.ones(3), number_points=1)

    def test_region_distance_selection_and_paths_have_literal_rankings(self) -> None:
        """Cross-label boundaries and greedy farthest/nearest choices retain geometric meaning."""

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
            2,
            normalize_dimensions=False,
        )
        np.testing.assert_array_equal(selected, [2, 1])
        self.assertEqual(select_max_distance([[0.0]], [[1.0]], 0).size, 0)
        order, path = sort_min_distance(
            [[0.0], [4.0], [1.0]], n_initial_points=1, normalize_dimensions=False
        )
        np.testing.assert_array_equal(order, [0, 2, 1])
        np.testing.assert_allclose(path, [0, 1, 3], atol=1e-12)
        single_order, single_path = sort_min_distance([[2.0]])
        np.testing.assert_array_equal(single_order, [0])
        np.testing.assert_allclose(single_path, [0.0], rtol=1e-12, atol=1e-12)

    def test_region_line_search_refines_the_analytic_boundary(self) -> None:
        """The inside/outside steps bracket x=0.6 within the requested tolerance."""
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
        self.assertLessEqual(outside[0] - inside[0], 1e-3 + 1e-12)
        zero, absent = region_limit_line_search(None, [[0.2]], [[0.0]], space)
        np.testing.assert_allclose(zero, [0.0], rtol=1e-12, atol=1e-12)
        self.assertIsNone(absent)
        with self.assertRaisesRegex(ValueError, "positive and finite"):
            region_limit_line_search(None, [[0.2]], [[1.0]], space, tolerance=np.inf)

    def test_figure_helpers_are_local_and_validate_legend_entries(self) -> None:
        """Figure formatting and sizing do not mutate application-global defaults."""

        figure = Figure()
        self.addCleanup(figure.clear)
        axes = figure.subplots()
        axes.set_xlabel("coordinate")
        other = Figure()
        self.addCleanup(other.clear)
        other_axes = other.subplots()
        other_axes.set_xlabel("unrelated")
        before = dict(rcParams)
        self.addCleanup(rcParams.update, before)
        unrelated_size = other_axes.xaxis.label.get_fontsize()
        (line,) = axes.plot([0, 1], [0, 1])
        self.assertIs(activate_graphics_object(axes), axes)
        self.assertIs(
            format_figure_text(figure, label_font_size=19, use_minimum_font_size=False), figure
        )
        np.testing.assert_allclose(axes.xaxis.label.get_fontsize(), 19, rtol=1e-12)
        np.testing.assert_allclose(
            other_axes.xaxis.label.get_fontsize(), unrelated_size, rtol=1e-12
        )
        self.assertEqual(dict(rcParams), before)
        legend = legend_valid(axes, [None, line], ["ignored", "line"])
        self.assertIsNotNone(legend)
        assert legend is not None
        self.assertTrue(legend.get_visible())
        self.assertIsNone(legend_valid(axes, [None], ["unused"]))
        self.assertIs(set_figure_size(figure, [10, 5], units="centimeters"), figure)
        np.testing.assert_allclose(figure.get_size_inches(), np.array([10, 5]) / 2.54)

    def test_ibm_named_palette_has_known_blue_channels(self) -> None:
        """The authored blue has known red, green, and blue (RGB) channels.

        Division by 255 normalizes their eight-bit values into the unit interval.
        """
        np.testing.assert_allclose(color_palette_ibm("blue"), np.array([[100, 143, 255]]) / 255)

    def test_okabe_ito_named_palette_has_known_orange_channels(self) -> None:
        """The authored orange has known red, green, and blue (RGB) channels.

        Division by 255 normalizes their eight-bit values into the unit interval.
        """
        np.testing.assert_allclose(
            color_palette_okabe_ito("orange"), np.array([[230, 159, 0]]) / 255
        )

    def test_tum_lpl_named_palette_has_known_blue_channels(self) -> None:
        """The authored TUM blue has known red, green, and blue (RGB) channels.

        Division by 255 normalizes their eight-bit values into the unit interval.
        """
        np.testing.assert_allclose(
            color_palette_tum_lpl("TUM-blue"), np.array([[0, 101, 189]]) / 255
        )

    def test_tol_palette_preserves_named_anchors_and_cyclic_indices(self) -> None:
        """Named colors retain their anchors, and cyclic sunset indices select the same anchor."""
        np.testing.assert_allclose(
            color_palette_tol(["blue", "red"]),
            np.array([[68, 119, 170], [238, 102, 119]]) / 255,
        )
        np.testing.assert_allclose(
            color_palette_tol([0, 12], "sunset"),
            np.array([[54, 75, 154], [54, 75, 154]]) / 255,
        )

    def test_tol_smooth_rainbow_contains_finite_unit_rgb_channels(self) -> None:
        """The smooth palette has one RGB triplet per color, with each channel in [0, 1]."""
        rainbow = color_palette_tol(palette_type="smooth-rainbow")
        self.assertEqual(rainbow.shape[1], 3)
        self.assertTrue(np.all(np.isfinite(rainbow)))
        self.assertTrue(np.all((rainbow >= 0.0) & (rainbow <= 1.0)))

    def test_hex_color_predicate_accepts_complete_rgb_triplets(self) -> None:
        """A six-digit triplet is valid, while an incomplete channel grouping is invalid."""
        self.assertTrue(is_hex_color("#FF8000"))
        self.assertFalse(is_hex_color("#FFFF"))

    def test_hex_converter_normalizes_each_eight_bit_channel(self) -> None:
        """Hexadecimal FF, 80, and 00 represent channels 255, 128, and zero."""
        np.testing.assert_allclose(convert_hexcode_to_rgb("#FF8000"), [[1, 128 / 255, 0]])

    def test_base10_converter_uses_the_low_byte_for_red(self) -> None:
        """Packed integer 255 sets the red byte and leaves green and blue zero."""
        np.testing.assert_allclose(convert_base10hexcode_to_rgb(255), [1, 0, 0])

    def test_color_converter_accepts_names_and_hex_codes_together(self) -> None:
        """A mixed request preserves input order and produces normalized RGB rows."""
        np.testing.assert_allclose(
            convert_color_name_or_hexcode_to_rgb(["red", "00FF00"]),
            [[1, 0, 0], [0, 1, 0]],
        )

    def test_default_colormap_loading_honors_requested_resolution(self) -> None:
        """The default map returns the requested number of red, green, and blue rows."""
        self.assertEqual(colormap_viridis(number_levels=5).shape, (5, 3))

    def test_named_colormap_loading_honors_each_requested_resolution(self) -> None:
        """Each named map returns the requested number of red, green, and blue rows."""
        for name, levels in (("rocket", 7), ("mako", 9)):
            with self.subTest(name=name):
                self.assertEqual(colormap_viridis(name, levels).shape, (levels, 3))


if __name__ == "__main__":
    unittest.main()
