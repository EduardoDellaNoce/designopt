"""Test box, interval, region, metric, and component-evolution figures.

Plot functions draw on supplied axes or create figures that the caller owns. They save figures
only below a requested folder. A failure closes the figures that the call created and keeps the
caller's figures.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from xml.etree import ElementTree

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import Collection
from matplotlib.colors import to_rgba
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure
from matplotlib.image import imread
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull

from designopt.core import DesignEvaluation
from designopt.core.geometry import Box
from designopt.sso import (
    AnalyticalRegion,
    BoundingBoxRegion,
    BoxRunMetrics,
    ComponentLayout,
    ComponentOptimizationResult,
    ComponentRunMetrics,
    ComponentSsoOptions,
    OptimizationPhase,
    PlanarCut,
    PlanarRegion,
    RegionDefinition,
    SamplingResult,
    optimize_components,
)
from designopt.sso.models import ComponentIterationRecord
from designopt.sso.plotting import (
    plot_box,
    plot_box_metrics,
    plot_candidate_space_1d,
    plot_candidate_space_2d,
    plot_candidate_space_3d,
    plot_component_evolution,
    plot_component_metrics,
    plot_intervals,
    plot_region,
)


class BatchEvaluator:
    """Evaluate a unit-circle performance deficit."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return performance deficits and no physical requirements."""

        return DesignEvaluation(
            np.sum(samples**2, axis=1, keepdims=True) - 1.0,
            np.empty((samples.shape[0], 0)),
        )


def test_custom_linewidth_reaches_one_dimensional_box_artist() -> None:
    """User line style overrides replace the one-dimensional defaults."""
    _, axis = plt.subplots()
    artists = plot_box(axis, Box([0], [1]), linewidth=3)
    assert artists[0].get_linewidth() == pytest.approx(3)


def test_one_dimensional_box_preserves_endpoints_and_supplied_height() -> None:
    """The visible interval runs from two to five at the supplied height three."""
    _figure, axes = plt.subplots()
    artists = plot_box(axes, [[2.0], [5.0]], y_value=3.0, color="red")
    assert artists
    assert all(artist.axes is axes for artist in artists)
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


def test_two_dimensional_box_preserves_rectangle_bounds() -> None:
    """Returned public line or patch paths retain the four rectangle corners.

    Patch transforms map unit paths to physical data coordinates before comparing geometry.
    """
    _figure, axes = plt.subplots()
    artists = plot_box(axes, [[1.0, 2.0], [4.0, 7.0]])
    assert artists
    assert all(artist.axes is axes for artist in artists)
    paths = []
    for artist in artists:
        if isinstance(artist, Line2D):
            paths.append(artist.get_xydata())
        elif isinstance(artist, Patch):
            display = artist.get_transform().transform(artist.get_path().vertices)
            paths.append(axes.transData.inverted().transform(display))
            assert artist.get_facecolor()[-1] == pytest.approx(0.0, abs=1e-12)
        elif isinstance(artist, Collection):
            for path in artist.get_paths():
                display = artist.get_transform().transform(path.vertices)
                paths.append(axes.transData.inverted().transform(display))
    vertices = np.vstack(paths)
    np.testing.assert_allclose(vertices.min(axis=0), [1.0, 2.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(vertices.max(axis=0), [4.0, 7.0], rtol=0, atol=1e-12)
    for corner in ([1.0, 2.0], [1.0, 7.0], [4.0, 2.0], [4.0, 7.0]):
        assert np.any(np.linalg.norm(vertices - corner, axis=1) < 1e-12)


def test_three_dimensional_box_preserves_projected_corners_and_axes_bounds() -> None:
    """The supplied three-dimensional axes show every projected box corner.

    Perspective projection changes displayed coordinates. Apply the public axes projection
    to the eight literal corners, then compare public rendered paths with a tolerance.
    """
    figure = plt.figure()
    axes = figure.add_subplot(projection="3d")
    artists = plot_box(axes, [[1.0, 2.0, 3.0], [4.0, 7.0, 9.0]], alpha=0.25)
    assert artists
    assert all(artist.axes is axes for artist in artists)
    for limits, lower, upper in (
        (axes.get_xlim(), 1.0, 4.0),
        (axes.get_ylim(), 2.0, 7.0),
        (axes.get_zlim(), 3.0, 9.0),
    ):
        assert limits[0] <= lower
        assert limits[1] >= upper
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
        assert np.any(np.linalg.norm(vertices - point, axis=1) < 1e-10)


def test_design_interval_plot_applies_supplied_options() -> None:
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
    assert artists
    purple_lines = [line for line in axes.lines if line.get_color() == "purple"]
    assert purple_lines
    purple_y_data = [line.get_ydata() for line in purple_lines]
    assert any(np.allclose(values, [0.2, 0.2]) for values in purple_y_data)
    assert any(np.allclose(values, [0.8, 0.8]) for values in purple_y_data)
    assert [label.get_text() for label in axes.get_xticklabels()] == ["length", "width"]
    interval_lines = [line for line in axes.lines if line.get_color() == "cyan"]
    assert interval_lines
    for position in axes.get_xticks():
        assert any(
            np.allclose(line.get_xdata(), [position, position], rtol=0, atol=1e-12)
            and np.allclose(line.get_ydata(), [0.2, 0.8], rtol=0, atol=1e-12)
            for line in interval_lines
        )


def test_interval_plot_rejects_geometry_outside_the_domain() -> None:
    """Intervals outside the supplied design space cannot be normalized as valid geometry."""
    _figure, axes = plt.subplots()
    with pytest.raises(ValueError, match="inside"):
        plot_intervals(
            axes,
            np.array([[0.0, 0.0], [2.0, 2.0]]),
            design_space_lower_bound=0.5,
            design_space_upper_bound=3.0,
        )


def test_interval_plot_rejects_an_invalid_box_instead_of_drawing_nothing() -> None:
    """A box array whose lower bound 1 exceeds its upper bound 0 raises ValueError."""
    _figure, axes = plt.subplots()
    with pytest.raises(ValueError, match="ordered"):
        plot_intervals(axes, np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert not axes.lines


def test_interval_plot_rejects_labels_that_do_not_cover_every_variable() -> None:
    """A two-variable interval plot requires one supplied label for each variable."""
    _figure, axes = plt.subplots()
    with pytest.raises(ValueError, match="labels"):
        plot_intervals(
            axes,
            np.array([[0.0, 0.0], [1.0, 1.0]]),
            design_space_lower_bound=-1.0,
            design_space_upper_bound=2.0,
            variable_labels=["only one"],
        )


def test_region_dimension_order_controls_axis_orientation() -> None:
    """Reversing two coordinates also reverses their displayed spans.

    ``plot_region`` and a direct two-dimensional slice accept the same ``dimensions`` order.
    """
    region = PlanarRegion(Box([0, 0], [1, 10])).generated([[0, 0], [1, 10]])
    _, axis = plt.subplots()
    plot_region(axis, region, dimensions=(1, 0), step_size=0.25)
    assert axis.get_xlim()[1] > 9
    assert axis.get_ylim()[1] < 2
    _, direct = plt.subplots()
    plot_candidate_space_2d(direct, region, dimensions=(1, 0), step_size=0.25)
    assert direct.get_xlim()[1] > 9
    assert direct.get_ylim()[1] < 2


def _projected_vertices(axes: Axes, artist: Poly3DCollection) -> np.ndarray:
    """Draw the figure and return the displayed two-dimensional vertices of a 3-D collection."""
    axes.figure.canvas.draw()
    return np.concatenate([path.vertices for path in artist.get_paths()])


def _projected_points(axes: Axes, points: np.ndarray) -> np.ndarray:
    """Return the displayed two-dimensional position of each point of three-dimensional axes."""
    projection = cast(Any, axes).get_proj()
    x, y, _ = proj3d.proj_transform(*np.asarray(points, dtype=float).T, projection)
    return np.column_stack((x, y))


def test_candidate_plots_support_step_size_and_fixed_variables() -> None:
    """Render slices of the region x - z >= 0.1 in the unit cube over its plot envelope.

    The cut bounds the envelope ``sampling_box`` to x in [0.1, 1] and z in [0, 0.9]. At
    z = 0.5 the region is x >= 0.6; the slices locate that boundary within one grid step.
    The 3-D surface stays in the envelope, contains the face x = 1, and reaches within one
    grid step of the region edge x = 0.1, z = 0.
    """

    region = PlanarRegion(
        Box(np.zeros(3), np.ones(3)), cuts=(PlanarCut([0.1, 0, 0], [1, 0, -1], [1, 1, 1]),)
    )
    envelope = region.plot_envelope
    np.testing.assert_allclose(envelope.as_array(), [[0.1, 0, 0], [1, 1, 0.9]], atol=1e-12)
    _, axes_1d = plt.subplots()
    for step in (0.25, 0.1):
        one = plot_candidate_space_1d(
            axes_1d, region, step_size=step, fixed_variables=np.array([np.nan, 0.5, 0.5])
        )
        assert one
        displayed = np.concatenate([artist.get_xdata() for artist in one])
        assert abs(displayed.min() - 0.6) <= 0.9 * step + 1e-12
        np.testing.assert_allclose(displayed.max(), 1.0, atol=1e-12)
    _, axes_2d = plt.subplots()
    two = plot_candidate_space_2d(
        axes_2d,
        region,
        step_size=0.25,
        fixed_variables=np.array([np.nan, np.nan, 0.5]),
    )
    assert isinstance(two, QuadContourSet)
    filled = np.concatenate([path.vertices for path in two.get_paths()])
    assert abs(filled[:, 0].min() - 0.6) <= 0.9 * 0.25 + 1e-12
    np.testing.assert_allclose(filled[:, 0].max(), 1.0, atol=1e-12)
    np.testing.assert_allclose([filled[:, 1].min(), filled[:, 1].max()], [0, 1], atol=1e-12)
    figure = plt.figure()
    axes_3d = figure.add_subplot(projection="3d")
    three = plot_candidate_space_3d(axes_3d, region, step_size=0.5)
    assert isinstance(three, Poly3DCollection)
    assert three.axes is axes_3d
    projected = _projected_vertices(axes_3d, three)
    envelope_corners = np.array([[x, y, z] for x in (0.1, 1) for y in (0, 1) for z in (0, 0.9)])
    hull = ConvexHull(_projected_points(axes_3d, envelope_corners))
    assert np.all(projected @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-8)
    # The face x = 1 belongs to the region and lies on the envelope, so it closes the surface.
    face_corners = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 0.9], [1, 1, 0.9]])
    for corner in _projected_points(axes_3d, face_corners):
        assert np.min(np.linalg.norm(projected - corner, axis=1)) < 1e-8
    # The region edge x = 0.1, z = 0 lies on the envelope face x = 0.1. The plot envelope
    # widens this linear-program bound by ten float64 spacings of the unit interval, to
    # x = 0.1 - 2.2e-15, so the grid nodes on that face are outside the cut. The inside nodes
    # on the face z = 0 have score zero, the box score of a face point, so no score magnitude
    # locates the crossing there. The surface then crosses the grid edge from x = 0.1 to the
    # first inside node x = 0.55: within one x step of the region edge, as in the 1-D and 2-D
    # slices.
    x_step = 0.9 * 0.5
    for y in (0.0, 1.0):
        start, end = _projected_points(axes_3d, np.array([[0.1, y, 0], [0.1 + x_step, y, 0]]))
        along = end - start
        fraction = np.clip((projected - start) @ along / (along @ along), 0.0, 1.0)
        gap = np.linalg.norm(projected - start - fraction[:, None] * along, axis=1)
        assert np.min(gap) < 1e-8


@pytest.mark.parametrize(
    "dimension,plotter,projection",
    [
        (1, plot_candidate_space_1d, None),
        (2, plot_candidate_space_2d, None),
        (3, plot_candidate_space_3d, "3d"),
    ],
)
def test_membership_selection_cannot_redirect_candidate_graphics(
    dimension: int, plotter: Callable[..., object], projection: str | None
) -> None:
    """Draw on the supplied axes even when membership selects another figure.

    Explicit axes references preserve the target after callback side effects.
    The borrowed axes retain their data and display limits.
    """
    target = plt.figure()
    target_axes = target.add_subplot(projection=projection)
    borrowed, borrowed_axes = plt.subplots()
    borrowed_line = borrowed_axes.plot([0, 1], [2, 3])[0]
    borrowed_axes.set_xlim(-2, 2)
    borrowed_axes.set_ylim(-4, 4)

    class Region:
        """Supply spherical membership while selecting the borrowed axes."""

        bounds = Box(np.zeros(dimension), np.ones(dimension))
        plot_envelope = bounds

        def classify(self, samples: np.ndarray) -> SimpleNamespace:
            """Return spherical membership and score after changing the current axes."""
            plt.sca(borrowed_axes)
            score = np.sum((samples - 0.5) ** 2, axis=1) - 0.16
            return SimpleNamespace(is_inside=score <= 0, score=score)

    graphics = plotter(target_axes, Region(), step_size=0.2)
    artists = graphics if isinstance(graphics, tuple) else (graphics,)
    assert artists
    assert all(artist.axes is target_axes for artist in artists)
    assert target_axes.has_data()
    np.testing.assert_allclose(borrowed_axes.get_xlim(), [-2, 2], atol=1e-12)
    np.testing.assert_allclose(borrowed_axes.get_ylim(), [-4, 4], atol=1e-12)
    np.testing.assert_allclose(borrowed_line.get_ydata(), [2, 3], atol=1e-12)
    assert plt.fignum_exists(borrowed.number)


@pytest.mark.parametrize(
    "plot_dimension,plotter,projection",
    [
        (1, plot_candidate_space_1d, None),
        (2, plot_candidate_space_2d, None),
        (3, plot_candidate_space_3d, "3d"),
    ],
)
def test_all_inside_slice_renders_the_full_interval_square_or_cube(
    plot_dimension: int, plotter: Callable[..., object], projection: str | None
) -> None:
    """Render the full interval, square, or cube when every label is inside and every score NaN.

    The labels are authoritative. A NaN score gives no boundary location, so the node gets a
    tiny score of its label's sign, and the drawn region equals the membership at every node.

    Parameters
    ----------
    plot_dimension : int
        Number of displayed design coordinates.
    plotter : callable
        Public slice plotter for the displayed dimension.
    projection : str or None
        Use three-dimensional axes for the cube and ordinary axes otherwise.
    """
    classified_batches = []

    class Region:
        """Classify finite unit-domain rows and retain the actual requests."""

        bounds = Box(np.zeros(plot_dimension), np.ones(plot_dimension))
        plot_envelope = bounds

        def classify(self, samples: np.ndarray) -> object:
            """Check the requested rows and return inside labels with NaN scores."""
            assert len(samples) > 0
            assert samples.shape[1] == plot_dimension
            assert np.all(np.isfinite(samples))
            assert np.all(self.bounds.classify(samples)[0])
            classified_batches.append(samples.copy())
            return SimpleNamespace(
                is_inside=np.ones(len(samples), dtype=bool), score=np.full(len(samples), np.nan)
            )

    figure = plt.figure()
    axis = figure.add_subplot(projection=projection)
    graphics = plotter(
        axis,
        Region(),
        step_size=0.5,
    )
    artists = graphics if isinstance(graphics, tuple) else (graphics,)
    assert classified_batches
    assert artists
    assert all(artist.axes is axis for artist in artists)
    if plot_dimension == 1:
        horizontal = np.concatenate([artist.get_xdata() for artist in artists])
        vertical = np.concatenate([artist.get_ydata() for artist in artists])
        assert horizontal.size
        assert np.all((horizontal >= 0.0) & (horizontal <= 1.0))
        np.testing.assert_allclose([horizontal.min(), horizontal.max()], [0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(vertical, 0.0, atol=1e-12)
    elif plot_dimension == 2:
        assert all(isinstance(artist, QuadContourSet) for artist in artists)
        vertices = np.concatenate(
            [path.vertices for artist in artists for path in artist.get_paths()]
        )
        assert vertices.size
        assert np.all((vertices >= -1e-12) & (vertices <= 1.0 + 1e-12))
        np.testing.assert_allclose(vertices.min(axis=0), [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(vertices.max(axis=0), [1.0, 1.0], atol=1e-12)
    else:
        assert all(isinstance(artist, Poly3DCollection) for artist in artists)
        corners = np.array(
            [
                [0, 0, 0],
                [0, 0, 1],
                [0, 1, 0],
                [0, 1, 1],
                [1, 0, 0],
                [1, 0, 1],
                [1, 1, 0],
                [1, 1, 1],
            ],
            dtype=float,
        )
        for elevation, azimuth in ((20.0, 15.0), (40.0, 110.0)):
            axis.view_init(elev=elevation, azim=azimuth)
            figure.canvas.draw()
            vertices = np.concatenate(
                [path.vertices for artist in artists for path in artist.get_paths()]
            )
            assert vertices.size and np.all(np.isfinite(vertices))
            projected = np.column_stack(proj3d.proj_transform(*corners.T, axis.get_proj())[:2])
            hull = ConvexHull(projected)
            assert np.all(vertices @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-8)
            for corner in projected:
                assert np.min(np.linalg.norm(vertices - corner, axis=1)) < 1e-8
            np.testing.assert_allclose(vertices.min(axis=0), projected.min(axis=0), atol=1e-8)
            np.testing.assert_allclose(vertices.max(axis=0), projected.max(axis=0), atol=1e-8)


def test_affine_scores_place_the_interval_ends_exactly() -> None:
    """The score |x - 0.45| - 0.25 gives the interval [0.2, 0.7] at step 0.25, not [0.25, 0.5].

    The score is affine between neighboring grid nodes on each side, so the linear zero
    crossing between the outside and the inside node is the exact interval end.
    """
    region = AnalyticalRegion(
        Box([0.0], [1.0]),
        lambda points: np.abs(points[:, 0] - 0.45) - 0.25,
        consider_sampling_box=False,
    )
    _, axes = plt.subplots()
    (line,) = plot_candidate_space_1d(axes, region, step_size=0.25)
    np.testing.assert_allclose(line.get_xdata(), [0.2, 0.7], atol=1e-12)


def test_affine_scores_place_the_plane_exactly() -> None:
    """The score x - 0.2 gives the closed surface of [0, 0.2] x [0, 1] x [0, 1] at step 0.25.

    The plane x = 0.2 lies between the grid nodes 0 and 0.25. Two camera views separate the
    three coordinates of the projected vertices.
    """
    region = AnalyticalRegion(
        Box(np.zeros(3), np.ones(3)),
        lambda points: points[:, 0] - 0.2,
        consider_sampling_box=False,
    )
    figure = plt.figure()
    axes = figure.add_subplot(projection="3d")
    surface = plot_candidate_space_3d(axes, region, step_size=0.25)
    corners = np.array([[x, y, z] for x in (0, 0.2) for y in (0, 1) for z in (0, 1)])
    for elevation, azimuth in ((20.0, 15.0), (40.0, 110.0)):
        axes.view_init(elev=elevation, azim=azimuth)
        vertices = _projected_vertices(axes, surface)
        expected = _projected_points(axes, corners)
        hull = ConvexHull(expected)
        assert np.all(vertices @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-8)
        for corner in expected:
            assert np.min(np.linalg.norm(vertices - corner, axis=1)) < 1e-8


def test_analytical_region_plot_envelope_ignores_evidence() -> None:
    """An always-inside analytical region with evidence in [0.2, 0.8] is drawn over [0, 1]."""
    evidence = RegionDefinition(np.array([[0.2], [0.8]]), np.array([True, True]))
    region = AnalyticalRegion(Box([0.0], [1.0]), consider_sampling_box=False, definition=evidence)
    np.testing.assert_allclose(region.plot_envelope.as_array(), [[0.0], [1.0]], atol=1e-12)
    boxed = AnalyticalRegion(
        Box([0.0], [1.0]), sampling_bounds=Box([0.1], [0.6]), definition=evidence
    )
    np.testing.assert_allclose(boxed.plot_envelope.as_array(), [[0.1], [0.6]], atol=1e-12)
    _, axes = plt.subplots()
    (line,) = plot_candidate_space_1d(axes, region, step_size=0.25)
    np.testing.assert_allclose(line.get_xdata(), [0.0, 1.0], atol=1e-12)


def test_evidence_backed_box_plots_over_its_relaxed_evidence_box() -> None:
    """Inside rows span [0.2, 0.4] x [0.2, 0.4]; the outside row x = 0.9 relaxes the x face.

    The relaxed evidence box is [0.2, 0.9] x [0.2, 0.4]. The grid covers it instead of the
    unit domain, so the same step resolves the region more finely. At step 0.25 the nodes are
    0.2, 0.375, 0.55, 0.725, and 0.9. The box score is affine between 0.375 and 0.55, so the
    interpolated upper end is exactly 0.4; the lower end is the envelope end 0.2.
    """
    region = BoundingBoxRegion.fit(
        Box([0.0, 0.0], [1.0, 1.0]),
        np.array([[0.2, 0.2], [0.4, 0.4], [0.9, 0.3]]),
        np.array([True, True, False]),
    )
    np.testing.assert_allclose(
        region.plot_envelope.as_array(), [[0.2, 0.2], [0.9, 0.4]], atol=1e-12
    )
    _, axes = plt.subplots()
    (line,) = plot_candidate_space_1d(
        axes, region, step_size=0.25, fixed_variables=np.array([np.nan, 0.3])
    )
    np.testing.assert_allclose(line.get_xdata(), [0.2, 0.4], atol=1e-9)


def test_fractional_step_size_queries_equal_segments() -> None:
    """Step 0.3 gives ceil(1 / 0.3) = 4 equal segments: nodes 0, 0.25, 0.5, 0.75, and 1."""
    queried: list[np.ndarray] = []

    class Region:
        """Record the queried rows and accept every row."""

        bounds = Box([0.0], [1.0])
        plot_envelope = bounds

        def classify(self, samples: np.ndarray) -> SimpleNamespace:
            """Record the rows and return inside labels with the score -1."""
            queried.append(samples.copy())
            return SimpleNamespace(
                is_inside=np.ones(len(samples), dtype=bool), score=-np.ones(len(samples))
            )

    _, axes = plt.subplots()
    plot_candidate_space_1d(axes, Region(), step_size=0.3)
    np.testing.assert_allclose(np.vstack(queried)[:, 0], [0, 0.25, 0.5, 0.75, 1], atol=1e-12)


class _RecordingInsideRegion:
    """Accept every row of the unit domain and record the row count of each query."""

    def __init__(self, dimension: int) -> None:
        """Set the unit domain of ``dimension`` coordinates and an empty query record."""
        self.bounds = Box(np.zeros(dimension), np.ones(dimension))
        self.plot_envelope = self.bounds
        self.query_rows: list[int] = []

    def classify(self, samples: np.ndarray) -> SimpleNamespace:
        """Record the row count and return inside labels with the score -1."""
        self.query_rows.append(len(samples))
        return SimpleNamespace(
            is_inside=np.ones(len(samples), dtype=bool), score=-np.ones(len(samples))
        )


@pytest.mark.parametrize("step_size", [0.0, -0.1, np.nan, 2.0])
def test_candidate_plot_step_size_must_lie_in_the_unit_interval(step_size: float) -> None:
    """A step outside (0, 1] raises before any query; a step of 2 is not one segment."""
    region = _RecordingInsideRegion(1)
    _, axes = plt.subplots()
    with pytest.raises(ValueError, match="step_size"):
        plot_candidate_space_1d(axes, cast(Any, region), step_size=step_size)
    assert region.query_rows == []


@pytest.mark.parametrize(
    "dimension,plotter,projection",
    [
        (1, plot_candidate_space_1d, None),
        (2, plot_candidate_space_2d, None),
        (3, plot_candidate_space_3d, "3d"),
    ],
)
def test_grid_point_cap_counts_the_queried_nodes_in_every_dimension(
    dimension: int, plotter: Callable[..., object], projection: str | None
) -> None:
    """Step 0.5 queries 3 nodes per displayed coordinate: 3, 9, or 27 nodes in total.

    A cap equal to that count draws the plot. One node less raises before any query.
    ``test_grid_limit_counts_queried_nodes_in_every_dimension`` checks the same counts.
    """
    nodes = 3**dimension
    region = _RecordingInsideRegion(dimension)
    axes = plt.figure().add_subplot(projection=projection)
    with pytest.raises(ValueError, match="maximum_grid_points"):
        plotter(axes, region, step_size=0.5, maximum_grid_points=nodes - 1)
    assert region.query_rows == []
    plotter(axes, region, step_size=0.5, maximum_grid_points=nodes)
    assert sum(region.query_rows) == nodes


@pytest.mark.parametrize(("batch_size", "rows"), [(2, [2, 2, 1]), (None, [5])])
def test_membership_batch_size_splits_the_grid_queries(
    batch_size: int | None, rows: list[int]
) -> None:
    """Step 0.25 gives 5 nodes; batches of 2 query 2, 2, and 1 rows, and None one query."""
    region = _RecordingInsideRegion(1)
    _, axes = plt.subplots()
    (line,) = plot_candidate_space_1d(
        axes, cast(Any, region), step_size=0.25, membership_batch_size=batch_size
    )
    assert region.query_rows == rows
    np.testing.assert_allclose(line.get_xdata(), [0.0, 1.0], atol=1e-12)


def _assert_saved_figures(folder: Path, formats: tuple[str, ...] = ("png",)) -> None:
    """Decode saved raster images and parse vector images from the controlled output folder.

    The selected formats must appear. File names, layout, and total figure counts can change.
    PNG means Portable Network Graphics. SVG means Scalable Vector Graphics.
    """
    files = tuple(folder.iterdir())
    assert set(formats) <= {path.suffix.lstrip(".") for path in files}
    for path in files:
        if path.suffix == ".png":
            pixels = imread(path)
            assert pixels.shape[0] > 0 and pixels.shape[1] > 0
            assert np.all(np.isfinite(pixels))
            assert np.ptp(pixels) > 0.0
        elif path.suffix == ".svg":
            document = ElementTree.parse(path).getroot()
            assert document.tag.endswith("}svg")
            assert document.attrib.get("width") and document.attrib.get("height")


def _base_fields() -> dict[str, object]:
    """Build the constructor arguments shared by every box metric record."""
    return {
        "phase": (OptimizationPhase.EXPLORATION, OptimizationPhase.CONSOLIDATION),
        "evaluations": np.array([10, 10]),
        "cumulative_evaluations": np.array([10, 20]),
        "purity": np.array([0.5, 0.8]),
        "measure_before_trim": np.array([1.2, 1.7]),
        "measure_after_trim": np.array([1.0, 1.6]),
        "normalized_measure": np.array([0.5, 0.8]),
        "growth_rate": np.array([0.1, 0.05]),
        "cumulative_time": np.array([0.1, 0.2]),
    }


def _box_metrics() -> BoxRunMetrics:
    """Build a two-iteration box metric record with only the core series."""
    return BoxRunMetrics(**_base_fields())  # type: ignore[arg-type]


def _full_box_metrics() -> BoxRunMetrics:
    """Build a box metric record with interval, label, measure, and timing series."""
    return BoxRunMetrics(
        **_base_fields(),  # type: ignore[arg-type]
        index_exploration_start=0,
        index_exploration_end=0,
        index_consolidation_start=1,
        index_consolidation_end=1,
        is_using_requirement_spaces=True,
        number_acceptable_designs=np.array([6, 9]),
        number_useful_designs=np.array([7, 9]),
        number_acceptable_and_useful_designs=np.array([5, 8]),
        normalized_measure_before_trim=np.array([0.6, 0.85]),
        normalized_interval_size_before_trim=np.array([[0.4, 0.5], [0.6, 0.7]]),
        normalized_interval_size_after_trim=np.array([[0.3, 0.4], [0.5, 0.6]]),
        ratio_measure_change_before_trim=np.array([np.nan, 1.4]),
        time_elapsed_grow=np.array([0.01, 0.02]),
        time_elapsed_trim=np.array([0.03, 0.04]),
        time_elapsed_iteration=np.array([0.1, 0.1]),
    )


def _component_metrics() -> ComponentRunMetrics:
    """Build a two-iteration component metric record with only the core series."""
    return ComponentRunMetrics(
        **_base_fields(),  # type: ignore[arg-type]
        generated_padding=np.array([2, 2]),
        used_padding=np.array([1, 2]),
        padding_ratio=np.array([0.2, 2 / 7]),
        shape_samples=np.array([1, 0]),
        component_measure_before_trim=np.array([[0.6, 0.6], [0.8, 0.9]]),
        component_measure_after_trim=np.array([[0.5, 0.5], [0.75, 0.85]]),
    )


def _full_component_metrics() -> ComponentRunMetrics:
    """Build a component metric record with component, padding, label, and timing series."""
    return ComponentRunMetrics(
        **_base_fields(),  # type: ignore[arg-type]
        index_exploration_end=0,
        is_using_requirement_spaces=True,
        number_acceptable_designs=np.array([6, 9]),
        number_useful_designs=np.array([7, 9]),
        number_acceptable_and_useful_designs=np.array([5, 8]),
        normalized_measure_before_trim=np.array([0.6, 0.85]),
        ratio_measure_change_before_trim=np.array([np.nan, 1.4]),
        time_elapsed_grow=np.array([0.01, 0.02]),
        time_elapsed_shape=np.array([0.02, 0.03]),
        time_elapsed_iteration=np.array([0.1, 0.1]),
        generated_padding=np.array([2, 2]),
        used_padding=np.array([1, 2]),
        padding_ratio=np.array([0.2, 2 / 7]),
        shape_samples=np.array([1, 0]),
        component_measure_before_trim=np.array([[0.6, 0.6], [0.8, 0.9]]),
        component_measure_after_trim=np.array([[0.5, 0.5], [0.75, 0.85]]),
        normalized_component_measure_before_trim=np.array([[0.3, 0.3], [0.4, 0.45]]),
        normalized_component_measure_after_trim=np.array([[0.25, 0.25], [0.37, 0.42]]),
    )


def _assert_series(
    figures: tuple[Figure, ...], expected: list[float], *, linewidth: float | None = None
) -> None:
    """Require a literal metric series among publicly exposed plotted lines."""
    matches = [
        line
        for figure in figures
        for axis in figure.axes
        for line in axis.lines
        if np.shape(line.get_ydata()) == np.shape(expected)
        and np.allclose(line.get_ydata(), expected, atol=1e-12)
    ]
    assert matches
    if linewidth is not None:
        np.testing.assert_allclose(
            [line.get_linewidth() for line in matches], linewidth, atol=1e-12
        )


def test_box_metric_series_are_rendered() -> None:
    """Every view backed by the core box metric fields becomes its own figure."""
    figures = plot_box_metrics(_box_metrics())
    assert figures
    _assert_series(figures, [1.2, 1.7])
    _assert_series(figures, [1.0, 1.6])
    _assert_series(figures, [0.5, 0.8])
    for figure in figures:
        assert isinstance(figure, Figure)
        assert any(axis.lines for axis in figure.axes)


def test_sample_count_view_derives_no_missing_good_sample_series() -> None:
    """Metrics without the acceptable-and-useful counts draw no such count line.

    Purity 0.5 and 0.8 of 10 samples would give 5 and 8 acceptable samples. That is not the
    acceptable-and-useful count, so the view must not derive it from the purity.
    """
    figures = plot_box_metrics(_box_metrics())
    labels = {line.get_label() for figure in figures for axis in figure.axes for line in axis.lines}
    assert "sample size" in labels
    assert "number of good samples" not in labels
    assert "number of acceptable & useful samples" not in labels


def test_optional_box_metric_series_are_rendered(tmp_path: Path) -> None:
    """Populated optional interval, count, and timing fields appear in plotted data."""
    figures = plot_box_metrics(_full_box_metrics(), save_folder=tmp_path)
    _assert_saved_figures(tmp_path)
    assert figures
    _assert_series(figures, [0.4, 0.6])
    _assert_series(figures, [6.0, 9.0])
    _assert_series(figures, [0.01, 0.02])


def test_save_options_write_each_requested_image_format(tmp_path: Path) -> None:
    """The ``formats`` option writes readable raster and vector images."""
    plot_box_metrics(_box_metrics(), save_folder=tmp_path, save_options={"formats": ("png", "svg")})
    _assert_saved_figures(tmp_path, ("png", "svg"))


@pytest.mark.parametrize(
    ("plotter", "metrics"),
    [(plot_box_metrics, _box_metrics), (plot_component_metrics, _component_metrics)],
)
def test_close_after_saving_closes_only_the_created_figures(
    tmp_path: Path,
    plotter: Callable[..., tuple[Figure, ...]],
    metrics: Callable[[], BoxRunMetrics],
) -> None:
    """Save readable metric images and close only the created figures.

    Closing follows rendering. The decoded images and borrowed figure
    therefore remain valid after the owned figures close.
    """
    caller, axis = plt.subplots()
    axis.plot([0, 1], [2, 3])
    figures = plotter(
        metrics(), save_folder=tmp_path, close_after_saving=True, save_options={"dpi": 50}
    )
    _assert_saved_figures(tmp_path)
    assert figures
    assert all(not plt.fignum_exists(figure.number) for figure in figures)
    assert plt.fignum_exists(caller.number)
    np.testing.assert_allclose(axis.lines[0].get_ydata(), [2, 3], atol=1e-12)


def test_figure_formatter_is_applied_to_every_figure() -> None:
    """The formatter applies its supplied style to each returned figure."""

    def formatter(figure: Figure) -> None:
        """Apply an observable style to each figure at the hook boundary."""
        figure.set_facecolor("#13579b")

    figures = plot_box_metrics(_box_metrics(), figure_formatter=formatter)
    assert figures
    for figure in figures:
        np.testing.assert_allclose(
            figure.get_facecolor(), [19 / 255, 87 / 255, 155 / 255, 1], atol=1e-12
        )


def test_line_options_reach_the_plotted_series() -> None:
    """``line_options`` still styles every plotted metric series."""
    figures = plot_box_metrics(_box_metrics(), line_options={"linewidth": 3.0})
    _assert_series(figures, [1.2, 1.7], linewidth=3.0)
    _assert_series(figures, [1.0, 1.6], linewidth=3.0)
    _assert_series(figures, [0.5, 0.8], linewidth=3.0)


def test_total_measure_view_plots_before_and_after_trimming() -> None:
    """The measure plot shows before-trim and after-trim values with the phase boundary."""
    figures = plot_box_metrics(_box_metrics())
    plotted = [
        (np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float))
        for figure in figures
        for axis in figure.axes
        for line in axis.get_lines()
    ]
    for expected in ([1.2, 1.7], [1.0, 1.6]):
        assert any(
            x.shape == (2,)
            and y.shape == (2,)
            and np.allclose(x, [1.0, 2.0], atol=1e-12)
            and np.allclose(y, expected, atol=1e-12)
            for x, y in plotted
        )
    assert any(x.shape == (2,) and np.allclose(x, [1.0, 1.0], atol=1e-12) for x, _ in plotted)


def test_component_metric_series_are_rendered() -> None:
    """Every view backed by the core component metric fields becomes its own figure."""
    figures = plot_component_metrics(_component_metrics())
    assert figures
    _assert_series(figures, [0.6, 0.8])
    _assert_series(figures, [0.2, 2 / 7])
    for figure in figures:
        assert any(axis.lines for axis in figure.axes)


def test_optional_component_metric_series_are_rendered(tmp_path: Path) -> None:
    """Populated optional component, count, and timing fields appear in plotted data."""
    figures = plot_component_metrics(_full_component_metrics(), save_folder=tmp_path)
    _assert_saved_figures(tmp_path)
    assert figures
    _assert_series(figures, [0.3, 0.4])
    _assert_series(figures, [6.0, 9.0])
    _assert_series(figures, [0.02, 0.03])


def _two_iteration_metrics(
    record: type[BoxRunMetrics] | type[ComponentRunMetrics],
) -> BoxRunMetrics:
    """Build two iterations with analytically specified metric histories."""
    return record(
        phase=(OptimizationPhase.EXPLORATION, OptimizationPhase.CONSOLIDATION),
        evaluations=np.array([2, 2]),
        cumulative_evaluations=np.array([2, 4]),
        purity=np.array([0.5, 1.0]),
        measure_before_trim=np.array([1.0, 2.0]),
        measure_after_trim=np.array([0.8, 1.5]),
        normalized_measure=np.array([0.4, 0.75]),
        growth_rate=np.array([0.1, 0.05]),
        cumulative_time=np.array([0.01, 0.02]),
    )


@pytest.mark.parametrize(
    "plotter,record",
    [(plot_box_metrics, BoxRunMetrics), (plot_component_metrics, ComponentRunMetrics)],
)
@pytest.mark.parametrize("stage", ["render", "format_first", "format_later", "save"])
def test_metric_failure_closes_owned_suite_only(
    tmp_path: Path,
    plotter: Callable[..., tuple[Figure, ...]],
    record: type[BoxRunMetrics] | type[ComponentRunMetrics],
    stage: str,
) -> None:
    """Rendering, formatting and saving failures release all invocation-owned figures."""
    sentinel, axis = plt.subplots()
    before = set(plt.get_fignums())
    seen: set[Figure] = set()

    def formatter(figure: Figure) -> None:
        """Raise in the first or a later formatted view, with separately tracked figures created by
        the caller and the test.
        """
        if stage == "format_first" or (stage == "format_later" and seen):
            raise RuntimeError("controlled formatting failure")
        seen.add(figure)

    kwargs: dict[str, object] = {}
    if stage == "render":
        kwargs["line_options"] = {"linewidth": "invalid"}
    elif stage.startswith("format"):
        kwargs["figure_formatter"] = formatter
    else:
        kwargs.update(save_folder=tmp_path, save_options={"formats": "unsupported"})
    with pytest.raises((ValueError, RuntimeError)):
        plotter(_two_iteration_metrics(record), **kwargs)
    assert set(plt.get_fignums()) == before
    axis.plot([0, 1], [0, 1])
    assert plt.fignum_exists(sentinel.number)


def evolution_result() -> ComponentOptimizationResult:
    """Build retained one-dimensional geometry with only an independent label mask."""
    region = PlanarRegion(Box([0], [1])).generated([[0.2], [0.8]])
    record = ComponentIterationRecord(
        phase=OptimizationPhase.CONSOLIDATION,
        growth_rate=None,
        number_evaluated_samples=2,
        number_good_designs=1,
        number_physically_feasible_designs=2,
        number_acceptable_and_useful_designs=1,
        number_acceptable_designs=1,
        number_useful_designs=2,
        measure_before_trim=1,
        measure_after_trim=0.6,
        purity=0.5,
        evaluated_samples=np.array([[0.2], [0.8]]),
        is_acceptable=np.array([True, False]),
        candidate_regions_before_trim=(region,),
        candidate_regions_after_trim=(region,),
    )
    return ComponentOptimizationResult(
        initial_design=Box([0.2], [0.8]),
        design_space=Box([0], [1]),
        options=ComponentSsoOptions(),
        initial_rng_state={},
        iterations=(record,),
        candidate_regions=(region,),
        component_indices=(np.array([0]),),
    )


def test_component_evolution_preserves_evaluated_points() -> None:
    """Retained component samples appear at their evaluated coordinates."""

    result = optimize_components(
        BatchEvaluator(),
        np.zeros(2),
        Box(-np.ones(2), np.ones(2)),
        ComponentLayout((np.array([0]), np.array([1])), 2),
        options=ComponentSsoOptions(
            number_samples=8,
            maximum_iterations=1,
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=0,
            adaptive_growth=False,
            save_evaluated_samples=True,
            save_is_acceptable=True,
            save_candidate_regions_before_trim=True,
            save_candidate_regions_after_trim=True,
        ),
        rng=np.random.default_rng(5),
    )
    figures = plot_component_evolution(
        result,
        component_indices=(0,),
        iteration_indices=(0,),
    )
    assert figures
    expected = result.iterations[0].evaluated_samples[:, 0]
    observed = np.concatenate(
        [
            np.asarray(artist.get_offsets())[:, 0]
            for figure in figures
            for axes in figure.axes
            for artist in axes.collections
            if hasattr(artist, "get_offsets") and artist.get_offsets().size
        ]
    )
    for coordinate in expected:
        assert np.any(np.isclose(observed, coordinate, rtol=0, atol=1e-12))
    for figure in figures:
        plt.close(figure)


def test_evolution_consumes_independent_acceptable_mask() -> None:
    """Retained samples and their independent mask display both literal coordinates."""
    result = evolution_result()
    figures = plot_component_evolution(
        result, acceptable_points_color="#13579b", unacceptable_points_color="#eca864"
    )
    offsets = [
        np.asarray(artist.get_offsets())
        for figure in figures
        for axes in figure.axes
        for artist in axes.collections
        if hasattr(artist, "get_offsets")
    ]
    coordinates = np.concatenate([values[:, 0] for values in offsets if values.size])
    np.testing.assert_allclose(np.sort(coordinates), [0.2, 0.8], atol=1e-12)
    classified: dict[float, np.ndarray] = {}
    for figure in figures:
        for axes in figure.axes:
            for artist in axes.collections:
                if hasattr(artist, "get_offsets") and artist.get_offsets().size:
                    colors = artist.get_facecolors()
                    for index, point in enumerate(artist.get_offsets()):
                        classified[float(point[0])] = colors[0 if len(colors) == 1 else index]
    np.testing.assert_allclose(classified[0.2], to_rgba("#13579b"), atol=1e-12)
    np.testing.assert_allclose(classified[0.8], to_rgba("#eca864"), atol=1e-12)


def test_evolution_missing_evidence_fails_before_figures() -> None:
    """The default policy never creates partial graphics from missing requested evidence."""
    result = evolution_result()
    result = replace(result, iterations=(replace(result.iterations[0], is_acceptable=None),))
    previous = set(plt.get_fignums())
    with pytest.raises(ValueError, match="missing retained evidence"):
        plot_component_evolution(result)
    assert set(plt.get_fignums()) == previous


def test_evolution_partial_policy_reports_missing_evidence() -> None:
    """An explicit partial request warns and renders the available candidate geometry."""
    result = evolution_result()
    result = replace(result, iterations=(replace(result.iterations[0], evaluated_samples=None),))
    with pytest.warns(UserWarning, match="missing retained evidence"):
        figures = plot_component_evolution(result, missing_evidence_policy="partial")
    assert any(axes.has_data() for figure in figures for axes in figure.axes)
    intervals = [
        line.get_xdata() for figure in figures for axes in figure.axes for line in axes.lines
    ]
    assert any(
        np.shape(values) == (2,) and np.allclose(values, [0.2, 0.8], atol=1e-12)
        for values in intervals
    )


def test_evolution_exports_each_iteration_from_an_extension_free_basename(tmp_path: Path) -> None:
    """Read each requested format at its iteration path after hidden rendering.

    The export boundary adds the selected suffix once to the iteration basename.
    A caller-owned figure remains usable when exported figures are closed.
    """
    caller, caller_axes = plt.subplots()
    caller_line = caller_axes.plot([0, 1], [2, 3])[0]

    def hide_figure(figure: Figure) -> None:
        """Keep the exported figure hidden through formatting and saving."""
        figure.set_visible(False)

    figures = plot_component_evolution(
        evolution_result(),
        save_folder=tmp_path,
        save_options={"formats": ("png", "svg")},
        figure_formatter=hide_figure,
        close_after_saving=True,
    )
    image = plt.imread(tmp_path / "Component0" / "Iteration0.png")
    assert image.size > 0
    assert "<svg" in (tmp_path / "Component0" / "Iteration0.svg").read_text(encoding="utf-8")
    assert all(not figure.get_visible() for figure in figures)
    assert all(not plt.fignum_exists(figure.number) for figure in figures)
    assert plt.fignum_exists(caller.number)
    np.testing.assert_allclose(caller_line.get_ydata(), [2, 3], atol=1e-12)


def test_component_evolution_exports_into_new_nested_directory(tmp_path: Path) -> None:
    """Component/iteration output folders are created by the export boundary."""
    result = optimize_components(
        lambda x: DesignEvaluation(-np.ones((len(x), 1)), np.empty((len(x), 0))),
        Box([0.25], [0.75]),
        Box([0], [1]),
        ComponentLayout((np.array([0]),), 1),
        options=ComponentSsoOptions(
            maximum_iterations=1,
            number_samples=2,
            save_evaluated_samples=True,
            save_is_acceptable=True,
            save_candidate_regions_before_trim=True,
            save_candidate_regions_after_trim=True,
            candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                np.array([[0.4], [0.6]]), np.empty((0, 1)), count, 1
            ),
        ),
        rng=np.random.default_rng(1),
    )
    folder = tmp_path / "evolution"
    caller, caller_axes = plt.subplots()
    caller_axes.plot([0, 1], [2, 3])
    figures = plot_component_evolution(result, save_folder=folder, close_after_saving=True)
    assert figures
    assert all(not plt.fignum_exists(figure.number) for figure in figures)
    assert plt.fignum_exists(caller.number)
    np.testing.assert_allclose(caller_axes.lines[0].get_ydata(), [2, 3], atol=1e-12)
    coordinates = np.concatenate(
        [
            np.asarray(artist.get_offsets())[:, 0]
            for figure in figures
            for axes in figure.axes
            for artist in axes.collections
            if hasattr(artist, "get_offsets") and artist.get_offsets().size
        ]
    )
    np.testing.assert_allclose(np.sort(coordinates), [0.4, 0.6], atol=1e-12)
    assert any(path.stat().st_size > 0 for path in folder.rglob("*.png"))


def test_evolution_renderer_failure_closes_owned_figures_and_preserves_caller() -> None:
    """A caller-supplied formatter failure releases new resources while caller graphics remain
    usable.
    """
    caller, axes = plt.subplots()
    axes.plot([0, 1], [2, 3])
    previous = set(plt.get_fignums())

    def failed_formatter(figure: Figure) -> None:
        """Fail after rendering to exercise exception cleanup."""
        del figure
        raise RuntimeError("controlled formatter failure")

    with pytest.raises(RuntimeError, match="controlled formatter failure"):
        plot_component_evolution(evolution_result(), figure_formatter=failed_formatter)
    assert set(plt.get_fignums()) == previous
    assert plt.fignum_exists(caller.number)
    np.testing.assert_allclose(axes.lines[0].get_ydata(), [2, 3], atol=1e-12)
