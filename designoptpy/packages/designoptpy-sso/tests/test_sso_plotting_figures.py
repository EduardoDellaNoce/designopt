# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test box, interval, region, metric, and component-evolution figures.

Plot functions draw on supplied axes or own their figures; failures close only owned figures.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Never, cast
from xml.etree import ElementTree

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.backend_bases import GraphicsContextBase
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import Collection, PathCollection
from matplotlib.colors import to_rgba
from matplotlib.container import BarContainer
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure
from matplotlib.image import imread
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Patch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.transforms import Bbox, Transform
from matplotlib.typing import ColorType, MarkEveryType
from mpl_toolkits.mplot3d import Axes3D, proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull

from designoptpy.core import DesignEvaluation
from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.core.geometry import Box
from designoptpy.sso import (
    AnalyticalRegion,
    BoundingBoxRegion,
    BoxRunMetrics,
    BoxSsoOptions,
    CandidateRegion,
    ComponentLayout,
    ComponentOptimizationResult,
    ComponentRunMetrics,
    ComponentSsoOptions,
    OptimizationPhase,
    PlanarCut,
    PlanarRegion,
    RegionDefinition,
    SamplingResult,
    optimize_box,
    optimize_components,
)
from designoptpy.sso import plotting as plotting_module
from designoptpy.sso.models import ComponentIterationRecord
from designoptpy.sso.plotting import (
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

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return sum(samples**2) - 1 as the performance deficit and no physical requirement."""

        return DesignEvaluation(
            np.sum(samples**2, axis=1, keepdims=True) - 1.0,
            np.empty((samples.shape[0], 0)),
        )


def test_custom_linewidth_reaches_one_dimensional_box_artist() -> None:
    """A supplied line width overrides the one-dimensional box default."""
    _, axis = plt.subplots()
    artists = plot_box(axis, Box([0], [1]), linewidth=3)
    assert artists[0].get_linewidth() == pytest.approx(3)


def test_one_dimensional_box_line_is_opaque_unless_alpha_is_given() -> None:
    """A one-coordinate box line has no alpha by default and takes a supplied alpha."""
    _, axis = plt.subplots()
    (default_line,) = plot_box(axis, Box([0], [1]))
    (faded_line,) = plot_box(axis, Box([0], [1]), alpha=0.4)
    assert default_line.get_alpha() is None
    assert faded_line.get_alpha() == pytest.approx(0.4)


def test_one_dimensional_box_preserves_endpoints_and_supplied_height() -> None:
    """A one-dimensional box draws [2, 5] at the supplied height 3 on the supplied axes."""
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
    """A two-dimensional box keeps its four corners, its axes, and a transparent fill."""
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
    """A three-dimensional box draws every projected corner inside the axes limits."""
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
    # Perspective changes the displayed coordinates, so project the literal corners the same way.
    x, y, _ = proj3d.proj_transform(*corners.T, axes.get_proj())
    for point in np.column_stack((x, y)):
        assert np.any(np.linalg.norm(vertices - point, axis=1) < 1e-10)


def test_design_interval_plot_applies_supplied_options() -> None:
    """Interval plots apply corridor, interval, and label options at normalized positions."""

    _figure, axes = plt.subplots()
    artists = plot_intervals(
        axes,
        np.array([[2.0, 12.0], [8.0, 18.0]]),
        design_space_lower_bound=[0.0, 10.0],
        design_space_upper_bound=[10.0, 20.0],
        variable_labels=["length", "width"],
        plot_corridor=True,
        corridor_options={"color": "purple"},
        design_intervals_options={"color": "cyan"},
        text_formatting="%.1f",
    )
    assert artists
    # Both intervals span the fractions 0.2 to 0.8 of their design domains.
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
    """Intervals outside the supplied design space raise ValueError."""
    _figure, axes = plt.subplots()
    with pytest.raises(ValueError, match="inside"):
        plot_intervals(
            axes,
            np.array([[0.0, 0.0], [2.0, 2.0]]),
            design_space_lower_bound=0.5,
            design_space_upper_bound=3.0,
        )


def test_interval_plot_rejects_an_invalid_box_instead_of_drawing_nothing() -> None:
    """Reversed interval bounds raise ValueError instead of drawing nothing."""
    _figure, axes = plt.subplots()
    with pytest.raises(ValueError, match="ordered"):
        plot_intervals(axes, np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert not axes.lines


@pytest.mark.parametrize(
    "option",
    [
        {"variable_labels": ["a", "b"]},
        {"plot_corridor": True},
        {"design_space_upper_bound": 2.0},
        {"design_intervals_options": {"color": "cyan"}},
    ],
)
def test_interval_plot_rejects_single_box_options_for_several_boxes(
    option: dict[str, object],
) -> None:
    """An option of the single-box view raises for several boxes and draws nothing."""
    _figure, axes = plt.subplots()
    boxes = [np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[0.2, 0.2], [0.8, 0.8]])]
    with pytest.raises(ValueError, match=f"{next(iter(option))} apply to the single-box view"):
        plot_intervals(axes, boxes, **option)  # type: ignore[arg-type]
    assert not axes.lines


def test_interval_plot_rejects_labels_that_do_not_cover_every_variable() -> None:
    """Interval plots reject a label list that does not cover every variable."""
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
    """The ``dimensions`` order of region plots controls the axis orientation."""
    region = PlanarRegion(Box([0, 0], [1, 10])).generated([[0, 0], [1, 10]])
    _, axis = plt.subplots()
    plot_region(axis, region, dimensions=(1, 0), step_size=0.25)
    assert axis.get_xlim()[1] > 9
    assert axis.get_ylim()[1] < 2
    _, direct = plt.subplots()
    plot_candidate_space_2d(direct, region, dimensions=(1, 0), step_size=0.25)
    assert direct.get_xlim()[1] > 9
    assert direct.get_ylim()[1] < 2


def _projected_vertices(axes: Axes, artist: Poly3DCollection) -> FloatArray:
    """Draw the figure and return the displayed 2-D vertices of a 3-D collection."""
    # Matplotlib computes the projected paths of a 3-D collection only during drawing.
    axes.figure.canvas.draw()
    return np.concatenate([path.vertices for path in artist.get_paths()])


def _projected_points(axes: Axes3D, points: FloatArray) -> FloatArray:
    """Return the displayed 2-D position of each row of ``points`` for the current camera."""
    projection = cast(Axes3D, axes).get_proj()
    x, y, _ = proj3d.proj_transform(*np.asarray(points, dtype=float).T, projection)
    return np.column_stack((x, y))


def test_candidate_plots_support_step_size_and_fixed_variables() -> None:
    """Slices of the cut x - z >= 0.1 locate it within one grid step inside the envelope."""

    region = PlanarRegion(
        Box(np.zeros(3), np.ones(3)), cuts=(PlanarCut([0.1, 0, 0], [1, 0, -1], [1, 1, 1]),)
    )
    # The cut bounds the envelope to x in [0.1, 1] and z in [0, 0.9].
    envelope = region.plot_envelope
    np.testing.assert_allclose(envelope.as_array(), [[0.1, 0, 0], [1, 1, 0.9]], atol=1e-12)
    # At z = 0.5 the region is x >= 0.6; each slice locates that boundary within one grid step.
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
    dimension: int,
    plotter: Callable[..., tuple[Line2D, ...] | QuadContourSet | Poly3DCollection],
    projection: str | None,
) -> None:
    """Candidate plots draw on the supplied axes even when membership selects other axes."""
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

        def classify(self, samples: FloatArray) -> SimpleNamespace:
            """Return spherical membership after selecting the borrowed axes."""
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
    plot_dimension: int,
    plotter: Callable[..., tuple[Line2D, ...] | QuadContourSet | Poly3DCollection],
    projection: str | None,
) -> None:
    """All-inside labels with NaN scores draw the full interval, square, or cube."""
    classified_batches = []

    class Region:
        """Classify finite unit-domain rows and retain the actual requests."""

        bounds = Box(np.zeros(plot_dimension), np.ones(plot_dimension))
        plot_envelope = bounds

        def classify(self, samples: FloatArray) -> SimpleNamespace:
            """Check the requested rows and return inside labels with NaN scores."""
            assert len(samples) > 0
            assert samples.shape[1] == plot_dimension
            assert np.all(np.isfinite(samples))
            assert np.all(self.bounds.classify(samples)[0])
            classified_batches.append(samples.copy())
            # The labels decide membership; a NaN score gives no boundary location.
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
    """Affine scores place the interval ends at the score zero crossings, not at grid nodes."""
    region = AnalyticalRegion(
        Box([0.0], [1.0]),
        lambda points: np.abs(points[:, 0] - 0.45) - 0.25,
        consider_sampling_box=False,
    )
    _, axes = plt.subplots()
    (line,) = plot_candidate_space_1d(axes, region, step_size=0.25)
    # The score is affine between neighboring nodes on each side, so its linear zero crossings
    # 0.2 and 0.7 are exact. Snapping to the grid nodes would give [0.25, 0.5].
    np.testing.assert_allclose(line.get_xdata(), [0.2, 0.7], atol=1e-12)


def test_affine_scores_place_the_plane_exactly() -> None:
    """An affine score places the plane x = 0.2 exactly between 3-D grid nodes."""
    region = AnalyticalRegion(
        Box(np.zeros(3), np.ones(3)),
        lambda points: points[:, 0] - 0.2,
        consider_sampling_box=False,
    )
    figure = plt.figure()
    axes = figure.add_subplot(projection="3d")
    surface = plot_candidate_space_3d(axes, region, step_size=0.25)
    # The plane x = 0.2 lies between the grid nodes 0 and 0.25.
    corners = np.array([[x, y, z] for x in (0, 0.2) for y in (0, 1) for z in (0, 1)])
    # Two camera views separate the three coordinates of the projected vertices.
    for elevation, azimuth in ((20.0, 15.0), (40.0, 110.0)):
        axes.view_init(elev=elevation, azim=azimuth)
        vertices = _projected_vertices(axes, surface)
        expected = _projected_points(axes, corners)
        hull = ConvexHull(expected)
        assert np.all(vertices @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-8)
        for corner in expected:
            assert np.min(np.linalg.norm(vertices - corner, axis=1)) < 1e-8


def test_analytical_region_plot_envelope_ignores_evidence() -> None:
    """An analytical region plot envelope ignores evidence and follows only sampling bounds."""
    # Evidence in [0.2, 0.8] must not shrink the analytical domain [0, 1].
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
    """An evidence-backed box plots over its relaxed evidence box and interpolates its face."""
    # Inside rows span [0.2, 0.4] x [0.2, 0.4]; the outside row x = 0.9 relaxes the x face.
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
    # The grid covers [0.2, 0.9], not the unit domain: nodes 0.2, 0.375, 0.55, 0.725, and 0.9.
    # The box score is affine between 0.375 and 0.55, so the upper end is exactly 0.4.
    np.testing.assert_allclose(line.get_xdata(), [0.2, 0.4], atol=1e-9)


def test_fractional_step_size_queries_equal_segments() -> None:
    """A fractional step size gives equal segments that include both domain ends."""
    queried: list[np.ndarray] = []

    class Region:
        """Record the queried rows and accept every row."""

        bounds = Box([0.0], [1.0])
        plot_envelope = bounds

        def classify(self, samples: FloatArray) -> SimpleNamespace:
            """Record the rows and return inside labels with the score -1."""
            queried.append(samples.copy())
            return SimpleNamespace(
                is_inside=np.ones(len(samples), dtype=bool), score=-np.ones(len(samples))
            )

    _, axes = plt.subplots()
    plot_candidate_space_1d(axes, Region(), step_size=0.3)
    # ceil(1 / 0.3) = 4 equal segments, so the nodes are spaced by 0.25.
    np.testing.assert_allclose(np.vstack(queried)[:, 0], [0, 0.25, 0.5, 0.75, 1], atol=1e-12)


class _RecordingInsideRegion:
    """Accept every row of the unit domain and record the row count of each query."""

    def __init__(self, dimension: int) -> None:
        """Set the unit domain of ``dimension`` coordinates and an empty query record."""
        self.bounds = Box(np.zeros(dimension), np.ones(dimension))
        self.plot_envelope = self.bounds
        self.query_rows: list[int] = []

    def classify(self, samples: FloatArray) -> SimpleNamespace:
        """Record the row count and return inside labels with the score -1."""
        self.query_rows.append(len(samples))
        return SimpleNamespace(
            is_inside=np.ones(len(samples), dtype=bool), score=-np.ones(len(samples))
        )


# A step above one does not mean one segment, so 2.0 is also invalid.
@pytest.mark.parametrize("step_size", [0.0, -0.1, np.nan, 2.0])
def test_candidate_plot_step_size_must_lie_in_the_unit_interval(step_size: float) -> None:
    """A step size outside (0, 1] raises ValueError before any membership query."""
    region = _RecordingInsideRegion(1)
    _, axes = plt.subplots()
    with pytest.raises(ValueError, match="step_size"):
        plot_candidate_space_1d(axes, cast(CandidateRegion, region), step_size=step_size)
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
    dimension: int,
    plotter: Callable[..., tuple[Line2D, ...] | QuadContourSet | Poly3DCollection],
    projection: str | None,
) -> None:
    """The grid-point cap counts queried nodes, not cells, in every dimension."""
    # Step 0.5 queries 3 nodes per displayed coordinate: 3, 9, or 27 in total.
    nodes = 3**dimension
    region = _RecordingInsideRegion(dimension)
    axes = plt.figure().add_subplot(projection=projection)
    with pytest.raises(ValueError, match="maximum_grid_points"):
        plotter(axes, region, step_size=0.5, maximum_grid_points=nodes - 1)
    assert region.query_rows == []
    plotter(axes, region, step_size=0.5, maximum_grid_points=nodes)
    assert sum(region.query_rows) == nodes


# Step 0.25 gives 5 nodes: rows [2, 2, 1] under a cap of 2, and one query without a cap.
@pytest.mark.parametrize(("batch_size", "rows"), [(2, [2, 2, 1]), (None, [5])])
def test_membership_batch_size_splits_the_grid_queries(
    batch_size: int | None, rows: list[int]
) -> None:
    """``membership_batch_size`` splits the grid queries without changing the interval."""
    region = _RecordingInsideRegion(1)
    _, axes = plt.subplots()
    (line,) = plot_candidate_space_1d(
        axes, cast(CandidateRegion, region), step_size=0.25, membership_batch_size=batch_size
    )
    assert region.query_rows == rows
    np.testing.assert_allclose(line.get_xdata(), [0.0, 1.0], atol=1e-12)


def _assert_saved_figures(folder: Path, formats: tuple[str, ...] = ("png",)) -> None:
    """Assert that the folder holds each requested format and only readable PNG and SVG images."""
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


def _base_fields() -> dict[
    str, tuple[OptimizationPhase, ...] | FloatArray | IntArray | float | None
]:
    """Return the constructor arguments shared by every two-iteration metric record."""
    # Distinct before-trim and after-trim measures make swapped stages or missing histories visible.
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
    """Return a two-iteration box metric record with only the core series."""
    return BoxRunMetrics(**_base_fields())  # type: ignore[arg-type]


def _full_box_metrics() -> BoxRunMetrics:
    """Return a box metric record with interval, count, measure, and timing series."""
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
    """Return a two-iteration component metric record with only the core series."""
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
    """Return a component metric record with component, padding, count, and timing series."""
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
    """Assert that a figure draws ``expected`` as a line or as the heights of one bar series.

    Parameters
    ----------
    linewidth : float | None
        Required width of the matching lines, or None; a width check accepts only lines.
    """
    matches = [
        line
        for figure in figures
        for axis in figure.axes
        for line in axis.lines
        if np.shape(line.get_ydata()) == np.shape(expected)
        and np.allclose(line.get_ydata(), expected, atol=1e-12)
    ]
    bar_matches = [
        container
        for figure in figures
        for axis in figure.axes
        for container in axis.containers
        if isinstance(container, BarContainer)
        and len(container.patches) == len(expected)
        and np.allclose([patch.get_height() for patch in container.patches], expected, atol=1e-12)
    ]
    assert matches or (bar_matches and linewidth is None)
    if linewidth is not None:
        np.testing.assert_allclose(
            [line.get_linewidth() for line in matches], linewidth, atol=1e-12
        )


def test_box_metric_series_are_rendered() -> None:
    """Core box metric fields each draw data with their original values."""
    figures = plot_box_metrics(_box_metrics())
    assert figures
    _assert_series(figures, [1.2, 1.7])
    _assert_series(figures, [1.0, 1.6])
    _assert_series(figures, [0.5, 0.8])
    for figure in figures:
        assert isinstance(figure, Figure)
        assert any(axis.lines or axis.containers or axis.collections for axis in figure.axes)


def test_metric_fraction_axes_write_whole_ticks_without_decimals() -> None:
    """The sample-purity axis reads "0, 0.5, 1", not "0.0, 0.5, 1.0" (#36)."""
    figures = plot_box_metrics(_box_metrics())
    purity_axes = [
        axis for figure in figures for axis in figure.axes if axis.get_ylabel() == "sample purity"
    ]
    assert purity_axes
    for axis in purity_axes:
        axis.figure.draw_without_rendering()
        labels = [label.get_text() for label in axis.get_yticklabels()]
        expected = ["${0}$", "${0.5}$", "${1}$"]
        assert [label.replace(r"\mathdefault", "") for label in labels] == expected


def test_sample_count_view_derives_no_missing_good_sample_series() -> None:
    """The sample-count view does not derive acceptable-and-useful counts from purity."""
    figures = plot_box_metrics(_box_metrics())
    labels = {
        text.get_text() for figure in figures for legend in figure.legends for text in legend.texts
    }
    # Purity 0.5 and 0.8 of 10 samples gives 5 and 8 acceptable samples, which is not the
    # acceptable-and-useful count, so the view must not derive that count from the purity.
    assert "samples evaluated" in labels
    assert "good samples" not in labels
    assert "acceptable and useful samples" not in labels


def test_optional_box_metric_series_are_rendered(tmp_path: Path) -> None:
    """Optional box interval, count, and timing series are drawn and saved."""
    figures = plot_box_metrics(_full_box_metrics(), save_folder=tmp_path)
    _assert_saved_figures(tmp_path)
    assert figures
    _assert_series(figures, [0.4, 0.6])
    _assert_series(figures, [6.0, 9.0])
    _assert_series(figures, [0.01, 0.02])


def test_single_column_metric_views_are_one_column_wide() -> None:
    """``column="single"`` sizes every metric view for one paper column."""
    figures = plot_box_metrics(_box_metrics(), column="single")
    try:
        assert figures
        # One paper column is about 3.4 inches wide. A full-width figure printed in one column
        # shrinks its 10-point tick labels to about 5 points, so one column uses 8 points.
        for figure in figures:
            assert figure.get_figwidth() == pytest.approx(3.4, abs=1e-9)
            labels = figure.axes[0].get_yticklabels()
            assert labels[0].get_fontsize() == pytest.approx(8.0, abs=1e-9)
    finally:
        for figure in figures:
            plt.close(figure)
    with pytest.raises(ValueError, match="column"):
        plot_box_metrics(_box_metrics(), column="double")  # type: ignore[arg-type]


def test_growth_view_draws_the_target_purity_of_the_run() -> None:
    """The purity panel draws the run's target and rejects a different caller target."""
    result = optimize_box(
        BatchEvaluator(),
        np.zeros(2),
        Box(np.full(2, -2.0), np.full(2, 2.0)),
        options=BoxSsoOptions(
            number_samples=20,
            maximum_iterations=3,
            maximum_exploration_iterations=2,
            maximum_consolidation_iterations=1,
            target_accepted_fraction=0.65,
        ),
        rng=0,
    )
    figures = plot_box_metrics(result)
    try:
        targets = [
            float(np.asarray(collection.get_segments())[0][0, 1])
            for figure in figures
            for axis in figure.axes
            for collection in axis.collections
            if str(collection.get_label()).startswith("target purity")
        ]
        assert targets == [pytest.approx(0.65, abs=1e-12)]
    finally:
        for figure in figures:
            plt.close(figure)
    # The run adapted its growth rate toward 0.65, so a drawn 0.8 would misrepresent the run.
    with pytest.raises(ValueError, match="differs from the target of the run"):
        plot_box_metrics(result, target_accepted_fraction=0.8)


def test_box_bounds_view_draws_saved_boxes_as_design_space_positions() -> None:
    """Saved candidate boxes are drawn as normalized positions in the design space."""
    design_space = Box(np.full(2, -2.0), np.full(2, 2.0))
    result = optimize_box(
        BatchEvaluator(),
        np.zeros(2),
        design_space,
        options=BoxSsoOptions(
            number_samples=20,
            maximum_iterations=3,
            maximum_exploration_iterations=2,
            maximum_consolidation_iterations=1,
            save_candidate_box_before_trim=True,
            save_candidate_box_after_trim=True,
        ),
        rng=0,
    )
    figures = plot_box_metrics(result)
    for record_box in ("box_before_trim", "box_after_trim"):
        boxes = [getattr(record, record_box) for record in result.iterations]
        for variable in range(2):
            for side in ("lower", "upper"):
                positions = [(getattr(box, side)[variable] + 2.0) / 4.0 for box in boxes]
                _assert_series(figures, positions)


def test_save_options_write_each_requested_image_format(tmp_path: Path) -> None:
    """The ``formats`` save option writes readable PNG and SVG images."""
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
    """``close_after_saving`` closes only the created figures after saving readable images."""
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
    """The figure formatter is applied to every returned metric figure."""

    def formatter(figure: Figure) -> None:
        """Set an observable face color on the figure."""
        figure.set_facecolor("#13579b")

    figures = plot_box_metrics(_box_metrics(), figure_formatter=formatter)
    assert figures
    for figure in figures:
        np.testing.assert_allclose(
            figure.get_facecolor(), [19 / 255, 87 / 255, 155 / 255, 1], atol=1e-12
        )


def test_line_options_reach_the_plotted_series() -> None:
    """``line_options`` styles every plotted core metric series."""
    figures = plot_box_metrics(_box_metrics(), line_options={"linewidth": 3.0})
    _assert_series(figures, [1.2, 1.7], linewidth=3.0)
    _assert_series(figures, [1.0, 1.6], linewidth=3.0)
    _assert_series(figures, [0.5, 0.8], linewidth=3.0)


def test_total_measure_view_plots_before_and_after_trimming() -> None:
    """The measure view draws both trim stages and the start of consolidation."""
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
    shading_starts = [
        patch.get_x()
        for figure in figures
        for axis in figure.axes
        for patch in axis.patches
        if isinstance(patch, Rectangle) and patch.get_label() != "_nolegend_"
    ]
    # Consolidation shading starts at the midpoint 1.5 after the last exploration iteration.
    assert any(np.isclose(start, 1.5, atol=1e-12) for start in shading_starts)


@pytest.mark.parametrize(
    "changes",
    [
        {"measure_after_trim": np.array([1.0, np.nan])},
        {"measure_before_trim": np.array([1.0, 1.0]), "measure_after_trim": np.array([1.0, 1.0])},
        {
            "time_elapsed_grow": np.zeros(2),
            "time_elapsed_trim": np.zeros(2),
            "time_elapsed_iteration": np.zeros(2),
        },
        {"time_elapsed_grow": np.array([np.nan, np.nan])},
        {"measure_after_trim": np.array([1.0, np.inf]), "cumulative_time": np.array([0.1, np.inf])},
        {
            "cumulative_time": np.array([np.inf, 0.2]),
            "time_elapsed_grow": None,
            "time_elapsed_trim": None,
            "time_elapsed_iteration": None,
        },
    ],
    ids=[
        "unavailable-final-measure",
        "unchanged-measure",
        "zero-run-time",
        "stage-that-never-ran",
        "infinite-history",
        "infinite-cumulative-time-only",
    ],
)
def test_degenerate_metric_histories_still_draw_every_view(
    changes: dict[str, FloatArray | None],
) -> None:
    """Unavailable, constant, zero, or infinite histories draw every view without errors."""
    # Floating-point errors raise, so an infinite value must not reach any arithmetic.
    with np.errstate(all="raise"):
        figures = plot_box_metrics(replace(_full_box_metrics(), **changes))  # type: ignore[arg-type]
    assert figures
    for figure in figures:
        assert any(axis.lines or axis.containers or axis.collections for axis in figure.axes)
    # A stage that ran in no iteration (NaN in every row) is left out, not drawn as a measured
    # zero time.
    grow_times = changes.get("time_elapsed_grow")
    if grow_times is not None and np.all(np.isnan(grow_times)):
        labels = {
            text.get_text() for figure in figures for axis in figure.axes for text in axis.texts
        }
        assert not any(label.startswith("0.00 ") for label in labels)


def test_timing_view_stacks_stages_that_ran() -> None:
    """A stage that did not run in one iteration still stacks with the other stage bars."""
    # Consolidation does not grow, so its grow time is NaN and stacks as zero seconds.
    metrics = replace(_full_box_metrics(), time_elapsed_grow=np.array([0.01, np.nan]))
    figures = plot_box_metrics(metrics)
    _assert_series(figures, [0.01, 0.0])
    _assert_series(figures, [0.03, 0.04])
    # The line fallback would draw the grow time with a gap, never as 0.0, so a grow series
    # with a zero second entry is a stacked bar series.
    bars = [
        container
        for figure in figures
        for axis in figure.axes
        for container in axis.containers
        if isinstance(container, BarContainer)
        and len(container.patches) == 2
        and np.allclose([patch.get_height() for patch in container.patches], [0.01, 0.0])
    ]
    assert bars


def test_box_timing_views_draw_the_trimming_order_and_leanness_stages() -> None:
    """Box timing views draw the trimming-order and leanness stages as attributed time."""
    # The four stages fill each 0.1 s iteration. Without the trimming-order and leanness stages,
    # 0.04 s of each iteration would read as not attributed to a stage.
    metrics = replace(
        _full_box_metrics(),
        time_elapsed_grow=np.array([0.03, 0.03]),
        time_elapsed_trimming_order=np.array([0.02, 0.02]),
        time_elapsed_trim=np.array([0.03, 0.03]),
        time_elapsed_leanness=np.array([0.02, 0.02]),
    )
    figures = plot_box_metrics(metrics)
    # Stage names stand in the legends, on the bar containers, and as row tick labels.
    labels = (
        [
            text.get_text()
            for figure in figures
            for legend in [*figure.legends, *(axis.get_legend() for axis in figure.axes)]
            if legend is not None
            for text in legend.get_texts()
        ]
        + [
            str(container.get_label())
            for figure in figures
            for axis in figure.axes
            for container in axis.containers
        ]
        + [
            tick.get_text()
            for figure in figures
            for axis in figure.axes
            for tick in axis.get_yticklabels()
        ]
        + [text.get_text() for figure in figures for axis in figure.axes for text in axis.texts]
    )
    assert any(label.startswith("trimming order") for label in labels)
    assert any(label.startswith("leanness") for label in labels)
    assert not any("not attributed" in label for label in labels)


def _nine_stage_timing_metrics() -> BoxRunMetrics:
    """Return a box metric record whose timing legend holds nine stage entries."""
    # Each iteration takes 0.1 s. Six stages take 2 % or more, three take 1 % and merge into one
    # minor-stages entry, and 25 % is not attributed. With the consolidation phase, the legend
    # holds the total run time and nine entries.
    stage_times = {
        "evaluate": 0.03,
        "label": 0.01,
        "grow": 0.01,
        "adapt_growth_rate": 0.008,
        "measure": 0.008,
        "generate": 0.006,
        "count": 0.001,
        "trim": 0.001,
        "convergence": 0.001,
    }
    return replace(
        _full_box_metrics(),
        time_elapsed_iteration=np.array([0.1, 0.1]),
        **{f"time_elapsed_{stage}": np.array([time, time]) for stage, time in stage_times.items()},
    )


def test_full_width_timing_view_with_nine_stage_entries_keeps_its_y_label_and_plot_height() -> None:
    """A full-width timing view with nine stage entries keeps its y label and plot height."""
    (figure,) = [
        figure
        for figure in plot_box_metrics(_nine_stage_timing_metrics())
        if figure.axes and figure.axes[0].get_ylabel().startswith("cumulative run time")
    ]
    (key,) = [
        [text.get_text() for text in legend.get_texts() if text.get_text()]
        for legend in figure.legends
        if any(text.get_text().startswith("total run time") for text in legend.get_texts())
    ]
    assert len(key) == 10
    figure.canvas.draw()
    label = figure.axes[0].yaxis.label.get_window_extent()
    canvas = figure.bbox
    assert canvas.x0 <= label.x0 and label.x1 <= canvas.x1
    assert canvas.y0 <= label.y0 and label.y1 <= canvas.y1
    # A saved image shows the whole canvas, so the label must lie inside it. The legend must
    # leave the axes at least the plot height of 1.92 inches.
    plot_height = figure.axes[0].get_position().height * figure.get_figheight()
    assert plot_height >= 1.92 - 0.01


def _timing_legend_rows(figure: Figure) -> list[list[Bbox]]:
    """Return the drawn extents of the legend texts above the axes, grouped in rows."""
    figure.canvas.draw()
    axes_top = figure.axes[0].get_window_extent().y1
    extents = [
        text.get_window_extent()
        for legend in figure.legends
        for text in legend.get_texts()
        if text.get_window_extent().y0 > axes_top
    ]
    rows: list[list[Bbox]] = []
    for extent in sorted(extents, key=lambda box: (-box.y0, box.x0)):
        if rows and abs(rows[-1][0].y0 - extent.y0) < 0.5 * extent.height:
            rows[-1].append(extent)
        else:
            rows.append([extent])
    # Texts of one row share a baseline, but a text with a deeper descent starts lower.
    return [sorted(row, key=lambda box: box.x0) for row in rows]


def test_full_width_timing_legend_rows_start_at_one_left_edge() -> None:
    """A full-width timing legend fills rows that start at one left edge inside the canvas."""
    (figure,) = [
        figure
        for figure in plot_box_metrics(_nine_stage_timing_metrics())
        if figure.axes and figure.axes[0].get_ylabel().startswith("time per iteration")
    ]
    rows = _timing_legend_rows(figure)
    assert len(rows) >= 2
    # Every row starts with a key of one length, so the first texts start at one x position.
    starts = [row[0].x0 for row in rows]
    assert max(starts) - min(starts) < 0.5
    # Entries follow each other with one gap and one key length, not in aligned columns.
    spaces = [right.x0 - left.x1 for row in rows for left, right in pairwise(row)]
    assert spaces and max(spaces) - min(spaces) < 0.5
    assert all(figure.bbox.x0 <= row[0].x0 and row[-1].x1 <= figure.bbox.x1 for row in rows)


def test_timing_legend_without_private_legend_boxes_keeps_plain_columns_and_warns_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the private Legend boxes, the timing legend keeps plain columns and warns once."""
    packing = plotting_module._pack_legend_rows

    def pack_without_boxes(
        legend: Legend, widths: Sequence[float], available: float, gap: float
    ) -> bool:
        # A Matplotlib release that renames the private box gives a legend without it.
        del cast(Any, legend)._legend_handle_box
        return packing(legend, widths, available, gap)

    monkeypatch.setattr(plotting_module, "_pack_legend_rows", pack_without_boxes)
    # monkeypatch restores the process-wide flag after the test.
    monkeypatch.setattr(plotting_module, "_plain_legend_columns_warned", False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        figures = plot_box_metrics(_nine_stage_timing_metrics())
        # Other missing names in the same process do not warn again.
        plotting_module._warn_plain_legend_columns(("_findoffset",))
    messages = [str(item.message) for item in caught if item.category is RuntimeWarning]
    assert len(messages) == 1
    assert "_legend_handle_box" in messages[0]
    assert matplotlib.__version__ in messages[0]
    (figure,) = [
        figure
        for figure in figures
        if figure.axes and figure.axes[0].get_ylabel().startswith("time per iteration")
    ]
    rows = _timing_legend_rows(figure)
    assert sum(len(row) for row in rows) == 9
    assert all(figure.bbox.x0 <= row[0].x0 and row[-1].x1 <= figure.bbox.x1 for row in rows)


def test_full_width_item_views_of_many_items_draw_inside_the_canvas() -> None:
    """Full-width views of 36 variables or 12 components draw inside the figure canvas."""
    # Line ends close together are the worst case for direct end labels. The 36 labels do not
    # fit, so the legend names the variables. The long component-measure label grows the figure.
    widths = np.linspace(0.6, 1.0, 36)
    box = replace(
        _full_box_metrics(),
        normalized_interval_size_before_trim=np.vstack([0.5 * widths, widths]),
        normalized_interval_size_after_trim=np.vstack([0.4 * widths, 0.95 * widths]),
    )
    measures = np.linspace(0.3, 0.6, 12)
    component = replace(
        _full_component_metrics(),
        component_measure_before_trim=np.vstack([measures, 1.5 * measures]),
        component_measure_after_trim=np.vstack([0.9 * measures, 1.4 * measures]),
        normalized_component_measure_before_trim=np.vstack([0.5 * measures, measures]),
        normalized_component_measure_after_trim=np.vstack([0.4 * measures, 0.9 * measures]),
    )
    views = {"IntervalSizeNormalized", "ComponentMeasures"}
    checked = []
    for figure in [*plot_box_metrics(box), *plot_component_metrics(component)]:
        manager = figure.canvas.manager
        name = manager.get_window_title() if manager is not None else ""
        if name not in views:
            continue
        checked.append(name)
        figure.canvas.draw()
        drawn = figure.get_tightbbox()
        width, height = figure.get_size_inches()
        assert drawn is not None
        assert drawn.x0 >= -0.01 and drawn.x1 <= width + 0.01, name
        assert drawn.y0 >= -0.01 and drawn.y1 <= height + 0.01, name
    assert sorted(checked) == ["ComponentMeasures", "IntervalSizeNormalized"]


def test_fifteen_interval_widths_split_into_three_keyed_panels() -> None:
    """Fifteen interval widths split into three panels of five, each with its own key."""
    widths = np.linspace(0.6, 1.0, 15)
    box = replace(
        _full_box_metrics(),
        normalized_interval_size_before_trim=np.vstack([0.5 * widths, widths]),
        normalized_interval_size_after_trim=np.vstack([0.4 * widths, 0.95 * widths]),
    )
    (figure,) = [
        figure
        for figure in plot_box_metrics(box)
        if figure.canvas.manager is not None
        and figure.canvas.manager.get_window_title() == "IntervalSizeNormalized"
    ]
    keys = [
        [text.get_text() for text in axis.get_legend().get_texts()]
        for axis in figure.axes
        if axis.get_legend() is not None
    ]
    assert keys == [[f"$x_{{{j}}}$" for j in range(first, first + 5)] for first in (1, 6, 11)]


def test_sample_stack_counts_good_samples_not_acceptable_and_useful_ones() -> None:
    """The good and bad sample stack uses the recorded good counts."""
    # Good includes physically infeasible designs: 8 and 9 of 10 are good, but only 5 and 6
    # are also acceptable and useful. The stack must show 8 and 9 good and 2 and 1 bad.
    metrics = replace(
        _box_metrics(),
        number_good_designs=np.array([8, 9]),
        number_acceptable_and_useful_designs=np.array([5, 6]),
    )
    figures = plot_box_metrics(metrics)
    _assert_series(figures, [8.0, 9.0])
    _assert_series(figures, [2.0, 1.0])


def test_end_label_points_at_the_last_recorded_width() -> None:
    """An end label points at the last recorded width when the history ends early."""
    metrics = replace(
        _full_box_metrics(),
        normalized_interval_size_after_trim=np.array([[0.3, 0.4], [np.nan, np.nan]]),
        normalized_interval_size_before_trim=np.array([[0.4, 0.5], [np.nan, np.nan]]),
    )
    figures = plot_box_metrics(metrics)
    labels = [
        text
        for figure in figures
        for axis in figure.axes
        for text in axis.texts
        if text.get_text() in {"$x_{1}$", "$x_{2}$"} and hasattr(text, "xy")
    ]
    assert labels
    # Each label has a leader to its last recorded value, at iteration 1.
    assert all(label.arrow_patch is not None and float(label.xy[0]) == 1.0 for label in labels)


def test_metric_views_of_a_run_without_iterations_are_empty() -> None:
    """A run without iterations creates no figure."""
    empty = replace(
        _box_metrics(),
        phase=(),
        evaluations=np.array([], dtype=int),
        cumulative_evaluations=np.array([], dtype=int),
        purity=np.array([]),
        measure_before_trim=np.array([]),
        measure_after_trim=np.array([]),
        normalized_measure=np.array([]),
        growth_rate=np.array([]),
        cumulative_time=np.array([]),
    )
    assert plot_box_metrics(empty) == ()


def test_returned_measure_is_labeled_when_it_differs_from_the_last_iteration() -> None:
    """The measure view labels a returned measure that differs from the last iteration."""
    # A final leanness step can change the returned geometry after the last iteration.
    figures = plot_box_metrics(replace(_box_metrics(), final_measure=1.2))
    # The values can sit in a text on the axes or in a title row above it.
    texts = " ".join(
        [text.get_text() for figure in figures for axis in figure.axes for text in axis.texts]
        + [
            axis.get_title(loc=location)
            for figure in figures
            for axis in figure.axes
            for location in ("left", "center", "right")
        ]
    )
    assert "returned $V = 1.2$" in texts
    assert "last iteration $V = 1.6$" in texts


def test_returned_measure_caption_states_only_supported_equality() -> None:
    """Unequal measures with equal rounding keep their digits; a missing one is not stated."""
    # 1.6 is the last measure after trimming. 1.6004 rounds to 1.60 at three digits.
    titles = {}
    labels = {}
    for final_measure in (1.6004, None):
        figures = plot_box_metrics(replace(_box_metrics(), final_measure=final_measure))
        titles[final_measure] = " ".join(
            axis.get_title(loc="right") for figure in figures for axis in figure.axes
        )
        labels[final_measure] = " ".join(
            text.get_text() for figure in figures for text in figure.findobj(Text)
        )
    assert "last iteration $V = 1.6$" in titles[1.6004]
    assert "returned $V = 1.6004$" in titles[1.6004]
    assert "returned" not in titles[None]
    assert "last iteration $V = 1.6$" in titles[None]
    assert "returned $V$: not recorded" in labels[None]


def test_four_digit_values_are_written_without_e_notation() -> None:
    """Four-digit measures and run times are written as whole numbers, not in e notation."""
    # 1234.5 rounds to 1230. 74 070 s is 1234.5 min, the unit of a run of 120 s or more.
    # The ``g`` format would write both values as ``1.23e+03``.
    figures = plot_box_metrics(
        replace(_box_metrics(), final_measure=1234.5, cumulative_time=np.array([37035.0, 74070.0]))
    )
    # The values can sit in a text on the axes or in a title row above it.
    texts = " ".join(
        [text.get_text() for figure in figures for axis in figure.axes for text in axis.texts]
        + [
            axis.get_title(loc=location)
            for figure in figures
            for axis in figure.axes
            for location in ("left", "center", "right")
        ]
    )
    line_labels = {
        str(line.get_label()) for figure in figures for axis in figure.axes for line in axis.lines
    }
    assert "returned $V = 1230$" in texts
    assert "total run time, 1230 min" in line_labels


def test_enlarged_component_markers_follow_caller_marker_options() -> None:
    """Enlarged markers of coincident components follow the caller marker and opacity."""
    # Both components start at 0.6 before and 0.5 after trimming, so their markers coincide.
    figures = plot_component_metrics(
        _component_metrics(), line_options={"marker": "D", "alpha": 0.5}
    )
    lines = [
        line
        for figure in figures
        for axis in figure.axes
        if any(line.get_label() == "component 1" for line in axis.lines)
        for line in axis.lines
        if line.get_marker() not in ("None", "")
    ]
    assert any(line.get_label() == "_nolegend_" for line in lines)
    assert {(line.get_marker(), line.get_alpha()) for line in lines} == {("D", 0.5)}
    # A caller that turns the markers off, selects none, or hides the lines gets no visible
    # marker, also none enlarged.
    for options in ({"marker": "None"}, {"markevery": []}, {"visible": False}):
        hidden = plot_component_metrics(_component_metrics(), line_options=options)
        assert not [
            line
            for figure in hidden
            for axis in figure.axes
            if any(line.get_label() == "component 1" for line in axis.lines)
            for line in axis.lines
            if line.get_visible()
            and line.get_marker() not in ("None", "")
            and line.get_markevery() != []
        ], options
        for figure in hidden:
            plt.close(figure)


def _matplotlib_marker_rows(markevery: MarkEveryType, count: int) -> set[int]:
    """Return the rows where Matplotlib draws the markers of a plain line with ``markevery``."""
    figure = Figure()
    axis = figure.add_subplot()
    axis.plot(np.arange(count), np.zeros(count), marker="o", markevery=markevery)
    # Without axes, the tick marks (also drawn as markers) are not recorded.
    axis.set_axis_off()
    renderer = FigureCanvasAgg(figure).get_renderer()
    draw_markers = renderer.draw_markers
    rows: set[int] = set()

    def record(
        gc: GraphicsContextBase,
        marker_path: MplPath,
        marker_trans: Transform,
        path: MplPath,
        trans: Transform,
        rgbFace: ColorType | None = None,  # noqa: N803 (the Matplotlib parameter name)
    ) -> None:
        rows.update(round(x) for x in path.vertices[:, 0])
        draw_markers(gc, marker_path, marker_trans, path, trans, rgbFace)

    renderer.draw_markers = record  # type: ignore[method-assign]
    figure.draw(renderer)
    return rows


@pytest.mark.parametrize(
    "markevery", [(1, -1), (-1, 1), -2, [-1], slice(None, None, -1), [True, False], [], 1]
)
def test_enlarged_component_markers_keep_the_caller_marker_selection(
    markevery: MarkEveryType,
) -> None:
    """Nested markers appear exactly at the iterations whose markers the caller selects."""
    # Both components start at 0.6 before and 0.5 after trimming, so their markers coincide
    # at iteration 1.
    selected = _matplotlib_marker_rows(markevery, 2)
    figures = plot_component_metrics(_component_metrics(), line_options={"markevery": markevery})
    for figure in figures:
        for axis in figure.axes:
            for line in axis.lines:
                if line.get_label() != "component 1":
                    continue
                steps = list(np.asarray(line.get_xdata()))
                drawn = _matplotlib_marker_rows(line.get_markevery(), len(steps))
                nested = [
                    other
                    for other in axis.lines
                    if other.get_label() == "_nolegend_"
                    and other.get_marker() == line.get_marker()
                    and to_rgba(other.get_markeredgecolor()) == to_rgba(line.get_markeredgecolor())
                    and to_rgba(other.get_markerfacecolor()) == to_rgba(line.get_markerfacecolor())
                ]
                drawn.update(steps.index(x) for other in nested for x in other.get_xdata())
                assert drawn == selected
                assert bool(nested) == (0 in selected)
        plt.close(figure)


def test_enlarged_component_markers_keep_clear_of_neighbor_markers() -> None:
    """Enlarged markers do not overlap the markers of the previous or next iteration."""
    # Two equal components over 30 iterations: every marker of component 1 is hidden by
    # component 2, at the same values in each iteration.
    count = 30
    base = {
        key: np.resize(value, count) if isinstance(value, np.ndarray) else value
        for key, value in _base_fields().items()
    }
    base["phase"] = (OptimizationPhase.EXPLORATION,) * count
    metrics = ComponentRunMetrics(
        **base,  # type: ignore[arg-type]
        generated_padding=np.full(count, 2),
        used_padding=np.full(count, 1),
        padding_ratio=np.full(count, 0.2),
        shape_samples=np.full(count, 1),
        component_measure_before_trim=np.ones((count, 2)),
        component_measure_after_trim=np.full((count, 2), 0.5),
    )
    figures = plot_component_metrics(metrics)
    checked = 0
    for figure in figures:
        figure.canvas.draw()
        scale = figure.dpi / 72.0
        for axis in figure.axes:
            if not any(line.get_label() == "component 1" for line in axis.lines):
                continue
            # Each drawn marker: iteration, center in pixels, and the radius in pixels of the
            # circle around its outline and edge.
            markers = []
            for line in axis.lines:
                if line.get_marker() in ("None", "") or not line.get_visible():
                    continue
                points = line.get_xydata()
                every = line.get_markevery()
                rows = range(len(points)) if every is None else every
                style = MarkerStyle(line.get_marker())
                outline = style.get_path().transformed(style.get_transform()).vertices
                reach = float(np.hypot(*outline.T).max()) * line.get_markersize()
                radius = (reach + 0.5 * line.get_markeredgewidth()) * scale
                for row in rows:
                    center = axis.transData.transform(points[row])
                    markers.append((points[row][0], center, radius))
            for step, center, radius in markers:
                for other_step, other_center, other_radius in markers:
                    if other_step == step + 1:
                        checked += 1
                        assert np.hypot(*(other_center - center)) >= radius + other_radius
    assert checked


def test_component_metric_series_are_rendered() -> None:
    """Core component measure and padding-ratio series are drawn."""
    figures = plot_component_metrics(_component_metrics())
    assert figures
    _assert_series(figures, [0.6, 0.8])
    _assert_series(figures, [0.2, 2 / 7])
    for figure in figures:
        assert any(axis.lines or axis.containers or axis.collections for axis in figure.axes)


def test_optional_component_metric_series_are_rendered(tmp_path: Path) -> None:
    """Optional normalized component, count, and timing series are drawn and saved."""
    figures = plot_component_metrics(_full_component_metrics(), save_folder=tmp_path)
    _assert_saved_figures(tmp_path)
    assert figures
    _assert_series(figures, [0.3, 0.4])
    _assert_series(figures, [6.0, 9.0])
    _assert_series(figures, [0.02, 0.03])


def _two_iteration_metrics(
    record: type[BoxRunMetrics] | type[ComponentRunMetrics],
) -> BoxRunMetrics:
    """Return one exploration and one consolidation iteration with distinct metric series."""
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
    """A render, format, or save failure closes the owned figures and keeps the caller's."""
    sentinel, axis = plt.subplots()
    before = set(plt.get_fignums())
    seen: set[Figure] = set()

    def formatter(figure: Figure) -> None:
        """Raise in the first or a later formatted view, as ``stage`` selects."""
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
    """Return a one-dimensional component result whose only labels are an acceptable mask."""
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
        # Only the acceptable mask is stored; plotting must not require a full evaluation.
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
    """Component evolution plots draw retained samples at their evaluated coordinates."""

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


def test_evolution_series_puts_every_iteration_of_a_component_in_one_figure() -> None:
    """The series layout draws one figure per component with its iterations in order."""
    result = optimize_components(
        BatchEvaluator(),
        np.zeros(2),
        Box(-np.ones(2), np.ones(2)),
        ComponentLayout((np.array([0]), np.array([1])), 2),
        options=ComponentSsoOptions(
            number_samples=8,
            maximum_iterations=2,
            maximum_exploration_iterations=2,
            maximum_consolidation_iterations=0,
            adaptive_growth=False,
            save_evaluated_samples=True,
            save_is_acceptable=True,
            save_candidate_regions_before_trim=True,
            save_candidate_regions_after_trim=True,
        ),
        rng=np.random.default_rng(5),
    )
    figures = plot_component_evolution(result, layout="series")
    try:
        assert len(figures) == 2
        for figure in figures:
            titles = [axes.get_title(loc="left") for axes in figure.axes]
            assert titles == [
                "iteration $k = 1$, exploration",
                "iteration $k = 2$, exploration",
            ]
            assert len(figure.legends) == 1
            # The legend title names the component; a second figure title would overlap it.
            assert figure.get_suptitle() == ""
    finally:
        for figure in figures:
            plt.close(figure)


def test_evolution_slices_show_a_three_coordinate_region_in_two_dimensions() -> None:
    """A three-coordinate evolution figure adds three slice panels unless turned off."""
    result = optimize_components(
        BatchEvaluator(),
        np.zeros(3),
        Box(-np.ones(3), np.ones(3)),
        ComponentLayout((np.array([0, 1, 2]),), 3),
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
    figures = plot_component_evolution(result, step_size=0.1)
    plain = plot_component_evolution(result, step_size=0.1, slice_panels=False)
    try:
        (figure,) = figures
        slices = [axes for axes in figure.axes if axes.get_title().startswith("slice at")]
        assert len(slices) == 3
        assert all(axes.name == "rectilinear" for axes in slices)
        # Each slice passes through the center of the trimmed region, so it draws a region
        # area (a filled path that is not a sample marker collection).
        for axes in slices:
            region_vertices = [
                path.vertices
                for collection in axes.collections
                if not isinstance(collection, PathCollection)
                for path in collection.get_paths()
                if len(path.vertices)
            ]
            assert region_vertices, axes.get_title()
        # Without slices, the figure holds only the surface axes and the legend axes.
        assert len(plain[0].axes) == 2
    finally:
        for created in (*figures, *plain):
            plt.close(created)


def test_evolution_names_why_a_not_acceptable_sample_lies_inside_the_region() -> None:
    """Not acceptable samples are split by whether the trimmed regions contain them."""
    region = PlanarRegion(Box([0], [1])).generated([[0.2], [0.8]])
    # Both components keep [0.2, 0.8]. For component 1, the not acceptable (0.9, 0.5) is outside,
    # (0.5, 0.9) is excluded by component 2, and (0.3, 0.4) is inside both regions.
    samples = np.array([[0.5, 0.5], [0.9, 0.5], [0.5, 0.9], [0.3, 0.4]])
    record = ComponentIterationRecord(
        phase=OptimizationPhase.CONSOLIDATION,
        growth_rate=None,
        number_evaluated_samples=4,
        number_good_designs=1,
        number_physically_feasible_designs=4,
        number_acceptable_and_useful_designs=1,
        number_acceptable_designs=1,
        number_useful_designs=4,
        measure_before_trim=1,
        measure_after_trim=0.6,
        purity=0.25,
        evaluated_samples=samples,
        is_acceptable=np.array([True, False, False, False]),
        candidate_regions_before_trim=(region, region),
        candidate_regions_after_trim=(region, region),
    )
    result = ComponentOptimizationResult(
        initial_design=Box([0.2, 0.2], [0.8, 0.8]),
        design_space=Box([0, 0], [1, 1]),
        options=ComponentSsoOptions(),
        initial_rng_state={},
        iterations=(record,),
        candidate_regions=(region, region),
        component_indices=(np.array([0]), np.array([1])),
    )
    (figure,) = plot_component_evolution(result, component_indices=(0,))
    points = {
        str(artist.get_label()): sorted(np.asarray(artist.get_offsets())[:, 0].tolist())
        for artist in figure.axes[0].collections
        if isinstance(artist, PathCollection)
    }
    assert points == {
        "acceptable sample": [0.5],
        "not acceptable, outside the trimmed region": [0.9],
        "not acceptable, inside the trimmed region,\nexcluded by another component": [0.5],
        "not acceptable, inside every trimmed region": [0.3],
    }
    plt.close(figure)


def test_supplied_region_and_interval_styles_are_drawn() -> None:
    """Caller styles that replace a default color, colormap, or label are drawn."""
    surface = PlanarRegion(Box([0, 0, 0], [1, 1, 1])).generated([[0.2] * 3, [0.8] * 3])
    figure = plt.figure()
    try:
        collection = plot_candidate_space_3d(
            figure.add_subplot(projection="3d"), surface, step_size=0.25, facecolor="red"
        )
        assert isinstance(collection, Poly3DCollection)
    finally:
        plt.close(figure)
    region = PlanarRegion(Box([0, 0], [1, 1])).generated([[0.2, 0.2], [0.8, 0.8]])
    record = ComponentIterationRecord(
        phase=OptimizationPhase.EXPLORATION,
        growth_rate=None,
        number_evaluated_samples=0,
        number_good_designs=0,
        number_physically_feasible_designs=0,
        number_acceptable_and_useful_designs=0,
        number_acceptable_designs=0,
        number_useful_designs=0,
        measure_before_trim=0.36,
        measure_after_trim=0.36,
        purity=1.0,
        candidate_regions_before_trim=(region,),
        candidate_regions_after_trim=(region,),
    )
    result = ComponentOptimizationResult(
        initial_design=Box([0.2, 0.2], [0.8, 0.8]),
        design_space=Box([0, 0], [1, 1]),
        options=ComponentSsoOptions(),
        initial_rng_state={},
        iterations=(record,),
        candidate_regions=(region,),
        component_indices=(np.array([0, 1]),),
    )
    figures = plot_component_evolution(
        result, plot_evaluated_points=False, step_size=0.1, grown_options={"cmap": "viridis"}
    )
    assert figures
    for each in figures:
        plt.close(each)
    _figure, axes = plt.subplots()
    try:
        plot_intervals(
            axes,
            np.array([[0.2, 0.3], [0.8, 0.9]]),
            domain=np.array([[0.0, 0.0], [1.0, 1.0]]),
            design_intervals_options={"label": "optimized"},
        )
        assert "optimized" in axes.get_legend_handles_labels()[1]
    finally:
        plt.close(_figure)


def test_evolution_consumes_independent_acceptable_mask() -> None:
    """Evolution point colors follow the independently retained acceptable mask."""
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


def test_evolution_grid_controls_reach_every_drawn_region() -> None:
    """The evolution step size and grid-point cap apply to every drawn region state."""
    # The default step 0.001 queries 1,001 nodes; the step 0.25 queries five.
    with pytest.raises(ValueError, match="maximum_grid_points"):
        plot_component_evolution(evolution_result(), maximum_grid_points=10)
    figures = plot_component_evolution(
        evolution_result(), step_size=0.25, maximum_grid_points=10, plot_evaluated_points=False
    )
    intervals = [
        line.get_xdata() for figure in figures for axes in figure.axes for line in axes.lines
    ]
    assert any(
        np.shape(values) == (2,) and np.allclose(values, [0.2, 0.8], atol=1e-12)
        for values in intervals
    )


@pytest.mark.parametrize("option_name", ["initial_options", "grown_options", "trimmed_options"])
def test_evolution_rejects_grid_keys_in_state_options_of_a_planar_component(
    option_name: str,
) -> None:
    """A grid key in an evolution state option raises TypeError before any figure."""
    region = PlanarRegion(Box([0, 0], [1, 1])).generated([[0.2, 0.3], [0.7, 0.9]])
    record = ComponentIterationRecord(
        phase=OptimizationPhase.EXPLORATION,
        growth_rate=0.1,
        number_evaluated_samples=0,
        number_good_designs=0,
        number_physically_feasible_designs=0,
        number_acceptable_and_useful_designs=0,
        number_acceptable_designs=0,
        number_useful_designs=0,
        measure_before_trim=1,
        measure_after_trim=1,
        purity=None,
        candidate_regions_before_trim=(region,),
        candidate_regions_after_trim=(region,),
    )
    result = ComponentOptimizationResult(
        initial_design=Box([0.2, 0.3], [0.7, 0.9]),
        design_space=Box([0, 0], [1, 1]),
        options=ComponentSsoOptions(),
        initial_rng_state={},
        iterations=(record, record),
        candidate_regions=(region,),
        component_indices=(np.array([0, 1]),),
    )
    # Grid keys are keywords of ``plot_component_evolution``; state options hold only graphics
    # properties, and Matplotlib would raise another error type after classifying the grid.
    open_figures = plt.get_fignums()
    with pytest.raises(TypeError, match=option_name):
        plot_component_evolution(
            result,
            step_size=0.25,
            plot_evaluated_points=False,
            plot_legend=False,
            **{option_name: {"maximum_grid_points": 1}},
        )
    assert plt.get_fignums() == open_figures


@pytest.mark.parametrize("key", ["dimensions", "fixed_variables"])
@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_evolution_rejects_slice_keys_in_state_options(key: str, dimension: int) -> None:
    """A slice key in an evolution state option raises TypeError before any figure."""
    lower, upper = [0.0] * dimension, [1.0] * dimension
    inner = [[0.2] * dimension, [0.7] * dimension]
    region = PlanarRegion(Box(lower, upper)).generated(inner)
    record = ComponentIterationRecord(
        phase=OptimizationPhase.EXPLORATION,
        growth_rate=0.1,
        number_evaluated_samples=0,
        number_good_designs=0,
        number_physically_feasible_designs=0,
        number_acceptable_and_useful_designs=0,
        number_acceptable_designs=0,
        number_useful_designs=0,
        measure_before_trim=1,
        measure_after_trim=1,
        purity=None,
        candidate_regions_before_trim=(region,),
        candidate_regions_after_trim=(region,),
    )
    result = ComponentOptimizationResult(
        initial_design=Box(*inner),
        design_space=Box(lower, upper),
        options=ComponentSsoOptions(),
        initial_rng_state={},
        iterations=(record, record),
        candidate_regions=(region,),
        component_indices=(np.arange(dimension),),
    )
    # The value selects every coordinate in component order, which ``plot_region`` accepts.
    value = tuple(range(dimension)) if key == "dimensions" else [np.nan] * dimension
    open_figures = plt.get_fignums()
    with pytest.raises(TypeError, match=key):
        plot_component_evolution(
            result,
            step_size=0.25,
            plot_evaluated_points=False,
            plot_legend=False,
            grown_options={key: value},
        )
    assert plt.get_fignums() == open_figures


def test_evolution_reuses_the_trimmed_grid_as_the_next_initial_region() -> None:
    """Reusing the trimmed grid classifies one grid instead of five and draws the same paths."""

    class CountingRegion:
        """Delegate a planar region and count the classified rows."""

        def __init__(self, region: PlanarRegion) -> None:
            """Store the delegated region and start the row counter at zero."""
            self.region = region
            self.bounds = region.bounds
            self.plot_envelope = region.plot_envelope
            self.rows = 0

        def classify(self, points: FloatArray) -> object:
            """Count the rows and return the labels of the delegated region."""
            self.rows += np.asarray(points).shape[0]
            return self.region.classify(points)

    region = CountingRegion(PlanarRegion(Box([0, 0], [1, 1])).generated([[0.2, 0.3], [0.7, 0.9]]))
    records = tuple(
        ComponentIterationRecord(
            phase=OptimizationPhase.EXPLORATION,
            growth_rate=0.1,
            number_evaluated_samples=0,
            number_good_designs=0,
            number_physically_feasible_designs=0,
            number_acceptable_and_useful_designs=0,
            number_acceptable_designs=0,
            number_useful_designs=0,
            measure_before_trim=1,
            measure_after_trim=1,
            purity=None,
            candidate_regions_before_trim=(region,),
            candidate_regions_after_trim=(region,),
        )
        for _ in range(2)
    )
    result = ComponentOptimizationResult(
        initial_design=Box([0.2, 0.3], [0.7, 0.9]),
        design_space=Box([0, 0], [1, 1]),
        options=ComponentSsoOptions(),
        initial_rng_state={},
        iterations=records,
        candidate_regions=(cast(PlanarRegion, region),),
        component_indices=(np.array([0, 1]),),
    )
    drawn = {}
    for reuse in (False, True):
        region.rows = 0
        figures = plot_component_evolution(
            result,
            step_size=0.1,
            plot_evaluated_points=False,
            plot_legend=False,
            reuse_trimmed_grid=reuse,
        )
        drawn[reuse] = [
            np.asarray(path.vertices)
            for figure in figures
            for axes in figure.axes
            for artist in axes.collections
            for path in artist.get_paths()
        ]
        # Step 0.1 gives 121 nodes. Without reuse, the two iterations classify two and three
        # grids. With reuse, every state after the first draws the previous grid.
        assert region.rows == (1 if reuse else 5) * 121
        for figure in figures:
            plt.close(figure)
    assert len(drawn[True]) == len(drawn[False])
    for reused, fresh in zip(drawn[True], drawn[False], strict=True):
        np.testing.assert_array_equal(reused, fresh)


def test_coarse_to_fine_slice_draws_the_full_grid_region_with_fewer_rows() -> None:
    """A coarse-to-fine slice of a convex region draws the full-grid fill from fewer rows."""

    class CountingRegion:
        """Delegate a planar region and count the classified rows."""

        def __init__(self, region: PlanarRegion) -> None:
            """Store the delegated region and start the row counter at zero."""
            self.region = region
            self.bounds = region.bounds
            self.plot_envelope = region.plot_envelope
            self.rows = 0

        def classify(self, points: FloatArray) -> object:
            """Count the rows and return the labels of the delegated region."""
            self.rows += np.asarray(points).shape[0]
            return self.region.classify(points)

    # The two cuts make a convex region. A coarse cell with four inside corners then lies inside,
    # so the coarse grid with factor 4 finds every label change. Boundary nodes are classified
    # as on the full grid, so both fills have the same paths.
    region = CountingRegion(
        PlanarRegion(
            Box([0, 0], [1, 1]),
            cuts=(
                PlanarCut([0.2, 0.0], [1.0, -1.0], [1.0, 1.0]),
                PlanarCut([0.5, 0.5], [-1.0, -0.3], [1.0, 1.0]),
            ),
        )
    )
    paths = {}
    rows = {}
    for factor in (None, 4):
        region.rows = 0
        figure, axes = plt.subplots()
        contour = plot_candidate_space_2d(
            axes, cast(PlanarRegion, region), step_size=0.01, coarse_factor=factor
        )
        rows[factor] = region.rows
        paths[factor] = [np.asarray(path.vertices) for path in cast(Any, contour).get_paths()]
        plt.close(figure)
    assert rows[None] == 101 * 101
    assert rows[4] < rows[None] / 2
    assert len(paths[4]) == len(paths[None])
    for coarse, full in zip(paths[4], paths[None], strict=True):
        np.testing.assert_array_equal(coarse, full)


def test_evolution_missing_evidence_fails_before_figures() -> None:
    """Missing requested evolution evidence raises before any figure is created."""
    result = evolution_result()
    result = replace(result, iterations=(replace(result.iterations[0], is_acceptable=None),))
    previous = set(plt.get_fignums())
    with pytest.raises(ValueError, match="missing retained evidence"):
        plot_component_evolution(result)
    assert set(plt.get_fignums()) == previous


def test_evolution_partial_policy_reports_missing_evidence() -> None:
    """The partial policy warns about missing evidence and draws the available geometry."""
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
    """Evolution export adds each format suffix once per iteration and keeps caller figures."""
    caller, caller_axes = plt.subplots()
    caller_line = caller_axes.plot([0, 1], [2, 3])[0]

    def hide_figure(figure: Figure) -> None:
        """Hide the figure through formatting and saving."""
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
    """Evolution export creates nested output folders and keeps the evaluated points."""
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
    """A formatter failure closes the owned evolution figures and keeps the caller's."""
    caller, axes = plt.subplots()
    axes.plot([0, 1], [2, 3])
    previous = set(plt.get_fignums())

    def failed_formatter(figure: Figure) -> Never:
        """Raise RuntimeError after rendering to exercise the cleanup."""
        del figure
        raise RuntimeError("controlled formatter failure")

    with pytest.raises(RuntimeError, match="controlled formatter failure"):
        plot_component_evolution(evolution_result(), figure_formatter=failed_formatter)
    assert set(plt.get_fignums()) == previous
    assert plt.fignum_exists(caller.number)
    np.testing.assert_allclose(axes.lines[0].get_ydata(), [2, 3], atol=1e-12)


def test_crowded_size_purity_path_keeps_repeated_steps_in_iteration_order() -> None:
    """The detail panels keep consecutive visits that share a marker in the overview."""
    purity = np.array([0.3, 0.79, 0.8, 0.98, 1.0, 1.0])
    measure = np.array([0.7, 0.31, 0.3, 0.12, 0.11, 0.11])
    metrics = BoxRunMetrics(
        phase=(OptimizationPhase.EXPLORATION,) * 3 + (OptimizationPhase.CONSOLIDATION,) * 3,
        evaluations=np.full(6, 100),
        cumulative_evaluations=np.arange(1, 7) * 100,
        purity=purity,
        measure_before_trim=measure,
        measure_after_trim=measure,
        normalized_measure=measure,
        growth_rate=np.full(6, 0.1),
        cumulative_time=np.arange(1.0, 7.0),
    )
    figures = plot_box_metrics(metrics)
    try:
        path = next(f for f in figures if f.axes[0].get_xlabel() == "sample purity")
        for offset, start in ((1, 0), (3, 3)):
            for strip, values in zip(
                path.axes[offset : offset + 2], (purity, measure), strict=True
            ):
                np.testing.assert_array_equal(
                    strip.lines[0].get_xdata(), np.arange(start + 1, start + 4)
                )
                np.testing.assert_array_equal(strip.lines[0].get_ydata(), values[start : start + 3])
    finally:
        for figure in figures:
            plt.close(figure)


def test_size_purity_callouts_keep_text_off_the_path_and_leaders_off_markers() -> None:
    """Callout text avoids the size-purity path and leaders avoid markers in a crowded corner."""
    from matplotlib.patches import ConnectionPatch
    from matplotlib.text import Annotation, Text

    from designoptpy.sso.plotting import _label_iterations

    # Purity and normalized measure per iteration, in iteration order.
    purity = np.array(
        [
            1.0, 0.93, 0.31, 0.38, 0.46, 0.52, 0.59, 0.6, 0.76, 0.74,
            0.67, 0.73, 0.71, 0.7, 0.9, 0.93, 0.94, 0.95, 0.98, 0.98,
        ]
    )  # fmt: skip
    measure = np.array(
        [
            0.0016, 0.0256, 0.229, 0.2, 0.151, 0.123, 0.103, 0.0884, 0.0726, 0.0742,
            0.0873, 0.0726, 0.0701, 0.0808, 0.0484, 0.0387, 0.0313, 0.0254, 0.0226, 0.0209,
        ]
    )  # fmt: skip
    # The last point lies between the consolidation squares, the first path segment, and the
    # right axes edge, so every callout position touches something.
    figure = plt.figure(figsize=(6.4, 4.26))
    try:
        axis = figure.add_axes((0.127, 0.136, 0.854, 0.751))
        axis.set_yscale("log")
        axis.set_xlim(0.2548, 1.0552)
        axis.set_ylim(0.00125, 0.293)
        axis.plot(purity, measure)
        _label_iterations(
            axis,
            purity,
            measure,
            [],
            callouts=[
                (0, "first, $k = 1$"),
                (2, "largest, $k = 3$"),
                (13, "end of exploration, $k = 14$"),
                (19, "last, $k = 20$"),
            ],
            ring_radius=5.24,
        )
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()  # type: ignore[attr-defined]
        path = axis.transData.transform(np.column_stack((purity, measure)))
        # Dense points along every segment, in display coordinates.
        steps = np.linspace(0.0, 1.0, 400)[:, None]
        dense = np.concatenate([start + steps * (end - start) for start, end in pairwise(path)])
        callouts = [text for text in axis.texts if isinstance(text, Annotation)]
        leaders = [patch for patch in axis.patches if isinstance(patch, ConnectionPatch)]
        assert len(callouts) == 4
        assert len(leaders) == 4
        callout_indices = {
            "first, $k = 1$": 0,
            "largest, $k = 3$": 2,
            "end of exploration, $k = 14$": 13,
            "last, $k = 20$": 19,
        }
        for callout, leader in zip(callouts, leaders, strict=True):
            box = Text.get_window_extent(callout, renderer)
            inside = (
                (dense[:, 0] > box.x0)
                & (dense[:, 0] < box.x1)
                & (dense[:, 1] > box.y0)
                & (dense[:, 1] < box.y1)
            )
            assert not inside.any(), callout.get_text()
            # The leader in display coordinates, and the markers it must not cross.
            ends = leader.get_transform().transform_path(leader.get_path()).vertices
            start, end = ends[0], ends[-1]
            point = path[callout_indices[callout.get_text()]]
            to_pixels = figure.dpi / 72.0
            # A leader through a marker erases it with its white edge. Markers whose disk
            # overlaps the ring of the labeled point lie under the ring and are exempt.
            exempt = np.hypot(*(path - point).T) <= (5.24 + 3.5) * to_pixels
            along = end - start
            fraction = np.clip((path - start) @ along / (along @ along), 0.0, 1.0)
            gaps = np.hypot(*(path - (start + fraction[:, None] * along)).T)
            assert np.all(gaps[~exempt] >= 3.5 * to_pixels), callout.get_text()
    finally:
        plt.close(figure)


def test_wrapped_note_breaks_after_a_clause() -> None:
    """A note that needs two lines breaks after its comma, not inside a clause."""
    note = "iteration $V$: weighted by the sampled useful fraction, so trimming can raise it"
    assert plotting_module._wrapped(note, 61).split("\n") == [
        "iteration $V$: weighted by the sampled useful fraction,",
        "so trimming can raise it",
    ]
