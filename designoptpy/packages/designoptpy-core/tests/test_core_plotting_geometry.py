# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check plotted hulls, circles, ellipses, spheres, ellipsoids, and shaded regions.

Generated vertices must satisfy the equation of the plotted shape.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike

from designoptpy.core.geometry import compute_convex_hull
from designoptpy.core.plotting import (
    plot_circle_2d,
    plot_convex_hull_1d,
    plot_convex_hull_2d,
    plot_convex_hull_3d,
    plot_ellipse_2d,
    plot_ellipsoid_3d,
    plot_line_with_shaded_region,
    plot_sphere_3d,
)
from designoptpy.core.plotting.style import ITEM_COLORS


@pytest.fixture
def figure() -> Iterator[Figure]:
    """Supply a figure on a noninteractive Agg canvas and clear it afterward."""
    owned = Figure()
    FigureCanvasAgg(owned)
    try:
        yield owned
    finally:
        owned.clear()


@dataclass
class _SurfaceAxes:
    """Record the arguments of ``plot_surface`` without a graphics backend."""

    values: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    options: dict[str, object] = field(default_factory=dict)

    def plot_surface(
        self, x: np.ndarray, y: np.ndarray, z: np.ndarray, **options: object
    ) -> _SurfaceAxes:
        """Record the surface coordinates and drawing options and return this recorder."""
        self.values = (x, y, z)
        self.options = options
        return self


def _assert_rendered_points(axes: Axes3D, artist: Poly3DCollection, points: ArrayLike) -> None:
    """Assert that each world-space anchor projects onto a drawn path vertex of the artist."""
    FigureCanvasAgg(axes.figure).draw()
    vertices = np.vstack([path.vertices for path in artist.get_paths()])
    world = np.asarray(points, dtype=float)
    x, y, _ = proj3d.proj_transform(*world.T, axes.get_proj())
    for projected in np.column_stack((x, y)):
        assert np.any(np.linalg.norm(vertices - projected, axis=1) < 1e-10)


def test_unit_radius_ellipse_vertices_lie_on_unit_circle(figure: Figure) -> None:
    """A scalar ellipse radius of one gives vertices on the unit circle."""
    patch = plot_ellipse_2d(figure.subplots(), [0.0, 0.0], 1.0, number_points=9)
    assert_allclose(np.sum(patch.get_xy() ** 2, axis=1), 1.0, atol=1e-12)


def test_ellipse_plotting_honors_scalar_axes_rotation_and_exact_point_count(
    figure: Figure,
) -> None:
    """Ellipse plotting honors scalar radii, rotation, and the exact vertex count."""
    axes = figure.subplots()
    circle = plot_circle_2d(axes, [2.0, 3.0], 2.0, number_points=9, facecolor="none")
    ellipse = plot_ellipse_2d(
        axes, [0.0, 0.0], [2.0, 1.0], np.pi / 2, number_points=9, facecolor="none"
    )
    scalar = plot_ellipse_2d(axes, [0.0, 0.0], 2.0, number_points=9)
    assert circle.get_xy().shape == (9, 2)
    assert ellipse.get_xy().shape == (9, 2)
    assert scalar.get_xy().shape == (9, 2)
    # The circle of radius 2 at (2, 3) spans [0, 4] x [1, 5].
    assert_allclose(np.min(circle.get_xy(), axis=0), [0.0, 1.0], atol=1e-12)
    assert_allclose(np.max(circle.get_xy(), axis=0), [4.0, 5.0], atol=1e-12)
    # A quarter turn of the semi-axes (2, 1) spans [-1, 1] x [-2, 2].
    assert_allclose(np.min(ellipse.get_xy(), axis=0), [-1.0, -2.0], atol=1e-12)
    assert_allclose(np.max(ellipse.get_xy(), axis=0), [1.0, 2.0], atol=1e-12)


def test_ellipsoid_plotting_produces_n_by_n_surfaces_on_the_rotated_boundary() -> None:
    """Sphere and ellipsoid surfaces are n-by-n grids on the rotated boundary."""
    sphere_axes = _SurfaceAxes()
    plot_sphere_3d(
        sphere_axes,  # type: ignore[arg-type]
        [1.0, 2.0, 3.0],
        2.0,
        number_points=7,
        facecolor="none",
    )
    assert sphere_axes.values is not None
    x, y, z = sphere_axes.values
    assert x.shape == y.shape == z.shape == (7, 7)
    assert_allclose((x - 1) ** 2 + (y - 2) ** 2 + (z - 3) ** 2, 4.0, atol=1e-10)
    assert sphere_axes.options["facecolor"] == "none"

    rotated_axes = _SurfaceAxes()
    plot_ellipsoid_3d(
        rotated_axes,  # type: ignore[arg-type]
        np.zeros(3),
        [2.0, 3.0, 4.0],
        0.0,
        0.0,
        # A 3-4-5 planar rotation: cos = 0.6 and sin = 0.8.
        np.arctan2(0.8, 0.6),
        number_points=7,
    )
    assert rotated_axes.values is not None
    x, y, z = rotated_axes.values
    # Undo the rotation, then apply the axis equation of the ellipsoid.
    radius_squared = ((0.6 * x + 0.8 * y) / 2) ** 2 + ((-0.8 * x + 0.6 * y) / 3) ** 2
    radius_squared += (z / 4) ** 2
    assert_allclose(radius_squared, 1.0, rtol=1e-12, atol=1e-12)


def test_geometry_plotters_return_artists_on_the_supplied_axes(figure: Figure) -> None:
    """Geometry plotters attach artists with the correct geometry to the supplied axes."""
    axes = figure.subplots()
    points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    indices, _ = compute_convex_hull(points)
    hull = plot_convex_hull_2d(axes, points, indices)
    assert hull.axes is axes
    segments = np.asarray(hull.get_segments())
    assert_allclose(np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1), 1.0, atol=1e-12)
    for edge in (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 0))):
        assert any(
            np.allclose(segment, edge, rtol=1e-12, atol=1e-12)
            or np.allclose(segment[::-1], edge, rtol=1e-12, atol=1e-12)
            for segment in segments
        )
    circle = plot_circle_2d(axes, [0.0, 0.0], 1.0, fill=False)
    ellipse = plot_ellipse_2d(axes, [0.0, 0.0], [2.0, 1.0], fill=False)
    assert circle.axes is axes
    assert ellipse.axes is axes
    assert_allclose(np.sum(circle.get_xy() ** 2, axis=1), 1, atol=1e-12)
    assert_allclose(np.sum((ellipse.get_xy() / [2, 1]) ** 2, axis=1), 1, atol=1e-12)
    line, region = plot_line_with_shaded_region(axes, [0, 1], [1, 2], [0.1, 0.2])
    assert line.axes is axes
    assert region.axes is axes
    assert_allclose(line.get_xydata(), [[0, 1], [1, 2]], atol=1e-12)
    shaded = region.get_paths()[0].vertices
    # The band is the line plus and minus the widths 0.1 and 0.2.
    for point in ([0, 0.9], [0, 1.1], [1, 1.8], [1, 2.2]):
        assert np.any(np.all(np.isclose(shaded, point, atol=1e-12), axis=1))


def test_one_and_three_dimensional_plots_keep_their_geometry(figure: Figure) -> None:
    """One-dimensional and projected three-dimensional plots keep their anchors."""
    axes_1d = figure.add_subplot(131)
    line = plot_convex_hull_1d(axes_1d, [[0.0], [2.0]], [[0], [1]])
    assert_allclose(line.get_xdata(), [0.0, 2.0])

    axes_3d = figure.add_subplot(132, projection="3d")
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    hull = plot_convex_hull_3d(axes_3d, points, [[0, 1, 2], [0, 1, 3]])
    assert hull in axes_3d.collections
    _assert_rendered_points(axes_3d, hull, points)
    surface = plot_ellipsoid_3d(
        axes_3d, [0.0, 0.0, 0.0], [2.0, 1.0, 0.5], np.pi / 2, number_points=9, facecolor="none"
    )
    assert surface in axes_3d.collections
    # The quarter turn about x moves the semi-axis 1 to z and the semi-axis 0.5 to y.
    _assert_rendered_points(
        axes_3d, surface, [[2, 0, 0], [-2, 0, 0], [0, 0, 1], [0, -0.5, 0], [0, 0.5, 0]]
    )
    sphere = plot_sphere_3d(axes_3d, [0.0, 0.0, 0.0], 1.0, number_points=9)
    assert sphere in axes_3d.collections
    _assert_rendered_points(
        axes_3d, sphere, [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]]
    )
    with pytest.raises(ValueError, match="number_points"):
        plot_ellipsoid_3d(axes_3d, np.zeros(3), np.ones(3), number_points=1)


def test_hull_indices_reject_complex_object_values(figure: Figure) -> None:
    """Complex hull indices raise before plotting casts them to integers."""
    with pytest.raises(ValueError, match="hull_indices"):
        plot_convex_hull_2d(
            figure.subplots(), [[0.0, 0.0], [1.0, 1.0]], np.asarray([[0, 1 + 0j]], dtype=object)
        )


def test_shapes_in_successive_item_colors_differ_in_line_style(figure: Figure) -> None:
    """Shapes in successive item colors differ in line style, and a caller line style wins."""
    axes = figure.subplots()
    # In grayscale, darkened cyan and Tol blue look alike, so the line style must differ.
    axes.set_prop_cycle(color=list(ITEM_COLORS))
    square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]
    first = plot_convex_hull_2d(axes, square, [[0, 1], [1, 2], [2, 0]])
    second = plot_convex_hull_2d(axes, square, [[0, 1], [1, 2], [2, 0]])
    chosen = plot_ellipse_2d(axes, (0.5, 0.5), 0.2, linestyle=":")

    assert first.get_linestyle()[0][1] is None
    assert second.get_linestyle()[0][1] is not None
    assert chosen.get_linestyle() == ":"


def test_surface_opacity_option_does_not_rotate_the_sphere(figure: Figure) -> None:
    """``alpha`` sets the surface opacity of a sphere and does not rotate it."""
    axes_3d = figure.add_subplot(projection="3d")
    surface = plot_sphere_3d(axes_3d, [0.0, 0.0, 0.0], 1.0, number_points=9, alpha=0.2)

    assert surface.get_alpha() == pytest.approx(0.2)
    _assert_rendered_points(axes_3d, surface, [[0, 0, 1], [0, 0, -1], [1, 0, 0]])
